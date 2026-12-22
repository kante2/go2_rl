"""Whole-recording inference. Changes in subwindow levels always refer to measured sound."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wasserstein_distance
from scipy.optimize import linear_sum_assignment
from extract import OUT, RID, ID, DIAG, D1, D2, P, CONTROL, BANDS, KEYS, WINDOWS, db

N = P["bootstrap"]
SEED = P["seed"]
Y = "residual_db"
audio = ["L0_10", "L10_25", "L25_50", "L50_80", "L0_25", "L25_80", "part25_50", "peak25_35"]


def names(d):
    return d.columns[d.columns.get_loc("front_mass") :].tolist()


def scopes(d):
    return {
        "Train": d[d.split == "Train"],
        "RL": d[d.split == "RL"],
        "Controller": d[d.split == "Controller"],
        "Focus": d[(d.split == "Controller") & d.cmd.isin(P["focus_controller_commands"])],
    }


def commands(d):
    return {**scopes(d), **{f"C{x:.1f}": g for x, g in d[d.split == "Controller"].groupby("cmd")}}


def delta(g, keys):
    a = g.groupby([RID, DIAG])[keys].mean().unstack()
    return a.xs(D1, level=1, axis=1) - a.xs(D2, level=1, axis=1)


def intervals(rows, label, x):
    rng = np.random.default_rng(SEED)
    for key in x:
        a = x[key].dropna().to_numpy()
        if not len(a):
            continue
        lo, hi = np.percentile(rng.choice(a, size=(N, len(a))).mean(1), [2.5, 97.5])
        rows.append(
            dict(
                scope=label,
                metric=key,
                recordings=len(a),
                positive=(a > 0).sum(),
                mean=a.mean(),
                lo=lo,
                hi=hi,
            )
        )


def spectral(d, out):
    # Energy difference closure: group means in linear units, followed by recording mean.
    rows = []
    freq = []
    summary = []
    energy = []
    keys = ["measured_dba", "predicted_dba", Y, *audio, "centroid_hz", "peak_hz"]
    for label, g in commands(d).items():
        intervals(rows, label, delta(g, keys))
        for diag, v in g.groupby(DIAG):
            summary.append(
                dict(
                    scope=label,
                    diagonal=diag,
                    n=len(v),
                    recordings=v[RID].nunique(),
                    peak25_35_n=v.peak25_35.sum(),
                    under5=(v[Y] > 5).sum(),
                    mae=v.absolute_error_db.mean(),
                    **v[keys].mean().to_dict(),
                )
            )
        z = g[[RID, DIAG]].copy()
        for l, r in WINDOWS[:4]:
            z[f"E{l}_{r}"] = 10 ** ((g[f"L{l}_{r}"] - 60) / 10) * (r - l) / 80
        z["observed"] = 10 ** ((g.measured_dba - 60) / 10)
        z["predicted"] = 10 ** ((g.predicted_dba - 60) / 10)
        diff = delta(z, list(z.columns[2:])).dropna()
        assert np.allclose(diff.iloc[:, :4].sum(axis=1), diff.observed)
        weights = np.random.default_rng(SEED).multinomial(
            len(diff), np.ones(len(diff)) / len(diff), size=N
        )
        for l, r in WINDOWS[:4]:
            k = f"E{l}_{r}"
            den = weights @ diff.observed.values
            frac = (weights @ diff[k].values) / np.where(den > 0, den, np.nan)
            reliable = np.isfinite(frac).mean() > 0.975 and diff.observed.mean() > 0
            energy.append(
                dict(
                    scope=label,
                    window=k,
                    delta_linear=diff[k].mean(),
                    total_delta=diff.observed.mean(),
                    predicted_delta=diff.predicted.mean(),
                    fraction=diff[k].mean() / diff.observed.mean() if reliable else np.nan,
                    lo=np.nanpercentile(frac, 2.5) if reliable else np.nan,
                    hi=np.nanpercentile(frac, 97.5) if reliable else np.nan,
                )
            )
        for l, r in [(0, 80), (0, 25), (25, 50), (50, 80)]:
            band = [f"band_{l}_{r}_{k}" for k in BANDS[:-1]]
            dif = delta(g, band)
            powdf = g[[RID, DIAG]].copy()
            powdf[band] = 10 ** ((g[band] - 60) / 10)
            pw = delta(powdf, band).mean()
            exp = 10 ** ((g["measured_dba" if (l, r) == (0, 80) else f"L{l}_{r}"] - 60) / 10)
            assert np.allclose(powdf[band].sum(axis=1), exp, rtol=1e-6)
            for j, k in enumerate(band):
                stat = []
                intervals(stat, label, dif[[k]])
                freq.append(
                    dict(
                        **stat[0],
                        start_ms=l,
                        end_ms=r,
                        low_hz=BANDS[j],
                        high_hz=BANDS[j + 1],
                        power_contrast=pw[k],
                        fraction=(
                            pw[k] / pw.sum() if label.startswith(("C", "F")) and pw.sum() > 0 else np.nan
                        ),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "diagonal_contrasts.csv", index=False)
    pd.DataFrame(freq).to_csv(out / "band_contrasts.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "acoustic_summary.csv", index=False)
    pd.DataFrame(energy).to_csv(out / "energy_decomposition.csv", index=False)
    df = d.copy()
    channels = ["audio_" + str(i) + "ms" for i in range(0, 80, 5)]
    df.groupby([RID, "cmd", "split", DIAG])[channels + keys].mean().to_csv(
        out / "recording_acoustics.csv"
    )
    trace = pd.read_csv(out / "sensor_traces.csv.gz").merge(d[KEYS], on=ID, validate="many_to_one")
    trace.groupby([RID, "cmd", "split", DIAG, "ms"]).mean(numeric_only=True).to_csv(
        out / "recording_traces.csv"
    )


def robustness(d, out):
    # Non-reused opposite-diagonal pairs nearest in time in the same recording.
    c = d[d.split == "Controller"]
    paired = []
    for rid, g in c.groupby(RID):
        a, b = [g[g[DIAG] == k] for k in [D1, D2]]
        dist = abs(a.time_s.values[:, None] - b.time_s.values)
        i, j = linear_sum_assignment(np.where(dist <= 0.4, dist, 1e6))
        ok = dist[i, j] <= 0.4
        u, v = a.iloc[i[ok]], b.iloc[j[ok]]
        tab = pd.DataFrame(
            {
                RID: rid,
                "cmd": g.cmd.iloc[0],
                "fr_id": u[ID].values,
                "fl_id": v[ID].values,
                "gap_s": dist[i[ok], j[ok]],
            }
        )
        for key in ["L0_10", "L25_50", "measured_dba", "predicted_dba", Y, *CONTROL]:
            tab[key] = u[key].values - v[key].values
        paired.append(tab)
    pairs = pd.concat(paired)
    pairs.to_csv(out / "neighbor_pairs.csv", index=False)
    rows = []
    anchors = pd.read_csv(out / "front_contact_audit.csv")
    for cmd in sorted(c.cmd.unique()):
        x = c[c.cmd == cmd]
        for label, sub in [
            ("primary", x),
            ("clean", x[x.sensor_clean]),
            ("raw_matched", x[x.raw_match]),
        ]:
            gap = delta(sub, ["measured_dba", "L25_50", Y])
            rows.append(dict(cmd=cmd, check=label, n=len(sub), n_rec=len(gap), **gap.mean().to_dict()))
        p = pairs[pairs.cmd == cmd]
        vals = p.groupby(RID)[["measured_dba", "L25_50", Y]].mean()
        rows.append(
            dict(cmd=cmd, check="neighbor_pairs", n=len(p), n_rec=len(vals), **vals.mean().to_dict())
        )
        a = anchors[anchors.cmd == cmd]
        for label, sub in [
            ("front_all", a),
            ("front_accepted", a[a.accepted]),
            ("front_single", a[~a.accepted]),
        ]:
            if sub.empty or sub[DIAG].nunique() < 2:
                continue
            gaps = delta(sub, ["front_L0_80", "front_L25_50"]).dropna()
            rows.append(
                dict(
                    cmd=cmd,
                    check=label,
                    n=len(sub),
                    n_rec=len(gaps),
                    measured_dba=gaps.front_L0_80.mean(),
                    L25_50=gaps.front_L25_50.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)


def normalize(x):
    centered = x - x.mean(0)
    norm = np.sqrt((centered**2).sum(0))
    return centered / np.where(norm > 1e-11, norm, np.nan)


def rankcorr(g, features, groupby=None, raw=False):
    a = g[features + [Y]]
    if groupby:
        s = g.groupby(groupby)[features + [Y]].rank(pct=True)
        s = s - s.groupby([g[k] for k in groupby]).transform("mean")
        vals = s.to_numpy()
    else:
        vals = a.values if raw else rankdata(a.values, axis=0)
    x = normalize(vals)
    return (x[:, :-1] * x[:, -1, None]).sum(0)


def partial(g, features):
    # Stratified percentile ranks, centered in recording x diagonal.
    # Recompute the projection for every cluster bootstrap using sufficient statistics.
    keys = CONTROL + [Y] + features
    strata = [RID, DIAG]
    ranked = g.groupby(strata)[keys].rank(pct=True)
    v = ranked - ranked.groupby([g[k] for k in strata]).transform("mean")
    chunks = np.stack([u.to_numpy().T @ u.to_numpy() for _, u in v.groupby(g[RID])])
    w = np.random.default_rng(SEED).multinomial(len(chunks), np.ones(len(chunks)) / len(chunks), size=N)
    w = np.vstack([np.ones(len(chunks)), w])

    def ww(a):
        return (w @ a.reshape(len(chunks), -1)).reshape((len(w),) + a.shape[1:])

    k = len(CONTROL)
    xx = ww(chunks[:, :k, :k])
    xy = ww(chunks[:, :k, k:])
    proj = np.linalg.pinv(xx, hermitian=True) @ xy
    var = ww(np.diagonal(chunks[:, k:, k:], axis1=1, axis2=2)) - (xy * proj).sum(1)
    cov = ww(chunks[:, k, k + 1 :]) - (xy[:, :, :1] * proj[:, :, 1:]).sum(1)
    scale = np.sqrt(np.maximum(0, var[:, 0:1] * var[:, 1:]))
    v = cov / np.where(scale > 1e-9, scale, np.nan)
    return v[0], v[1:]


def stats(d, out):
    features = names(d)
    blocks = []
    recordings = []
    for tag, g in scopes(d).items():
        assert np.isfinite(g[features + CONTROL + [Y]]).all().all()
        pt, draw = partial(g, features)
        data = {
            "feature": features,
            "scope": tag,
            "pearson": rankcorr(g, features, raw=True),
            "rho": rankcorr(g, features),
            "within_rec": rankcorr(g, features, [RID]),
            "within_diagonal": rankcorr(g, features, [DIAG]),
            "within_both": rankcorr(g, features, [RID, DIAG]),
            "partial_rho": pt,
            "valid": np.isfinite(draw).sum(0),
        }
        for q, name in [(2.5, "lo"), (97.5, "hi")]:
            data[name] = [np.nanpercentile(x, q) if np.isfinite(x).any() else np.nan for x in draw.T]
        for diag, u in g.groupby(DIAG):
            data[diag] = rankcorr(u, features, [RID])
        clean = g[g.sensor_clean]
        data["partial_clean"] = partial(clean, features)[0]
        blocks.append(pd.DataFrame(data))
        for rid, u in g.groupby(RID):
            recordings.append(
                pd.DataFrame(
                    {
                        RID: rid,
                        "scope": tag,
                        "feature": features,
                        "rho": rankcorr(u, features),
                        "within_diagonal": rankcorr(u, features, [DIAG]),
                    }
                )
            )
    p = pd.concat(blocks)
    p.to_csv(out / "residual_associations.csv", index=False)
    pd.concat(recordings).to_csv(out / "recording_associations.csv", index=False)
    w = p.pivot(index="feature", columns="scope", values="partial_rho")
    w["consistent_sign"] = (w > 0).all(1) | (w < 0).all(1)
    w["min_abs"] = w[["Train", "RL", "Controller", "Focus"]].abs().min(1)
    a = p.assign(nonzero=(p.lo > 0) | (p.hi < 0)).groupby("feature").nonzero.sum()
    w["nonzero_ci_count"] = a
    w.sort_values(["consistent_sign", "min_abs"], ascending=False).to_csv(
        out / "candidate_consistency.csv"
    )
    # Sim and real use 5 ms vs 2 ms grid. Compare recording-level medians, no assumed event pairing.
    s = pd.read_csv(out / "simulation_features.csv")
    u = d[d.split != "Controller"]
    a = u.groupby(RID)[features].median()
    b = s.groupby(RID)[features].median().reindex(a.index)
    assert b.notna().all().all()
    r = pd.DataFrame(
        dict(
            real_median=a.median(),
            sim_median=b.median(),
            median_gap=(b - a).median(),
            rho=a.corrwith(b, method="spearman"),
            mae=(b - a).abs().mean(),
            n_rec=len(a),
        )
    )
    r.to_csv(out / "sim_real_parity.csv")
    pd.concat([a.add_prefix("real_"), b.add_prefix("sim_")], axis=1).to_csv(
        out / "sim_real_recordings.csv"
    )
    # Diagnostic associations with time bins; part-whole correlations are not independent evidence.
    relation = []
    for label, g in scopes(d).items():
        for diag, h in g.groupby(DIAG):
            cols = audio + ["pre_dba"]
            relation.append(
                pd.DataFrame(
                    dict(
                        scope=label,
                        diagonal=diag,
                        variable=cols,
                        rho=rankcorr(h, cols),
                        within=rankcorr(h, cols, [RID]),
                    )
                )
            )
    pd.concat(relation).to_csv(out / "timing_residual_descriptive.csv", index=False)


def analyze(out):
    d = pd.read_csv(out / "events.csv")
    spectral(d, out)
    robustness(d, out)
    stats(d, out)


if __name__ == "__main__":
    analyze(OUT)
