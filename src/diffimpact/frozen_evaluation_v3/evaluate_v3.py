"""Paired comparisons at fixed recording splits."""

from ablation import ID, RID, DIAG, D1, D2, MODELS, Y, P, V2, OUT, metrics, impact_gain
import numpy as np
import pandas as pd
import json


def scopes(d):
    gs = metrics.groups(d)
    c = gs["Controller"]
    return dict(**gs, Focus=c[c.cmd.isin([0.6, 0.8])])


def summarize(g, m):
    r = metrics.score(g, z=m)
    err = g[m] - g[Y]
    ae = abs(err).groupby(g[RID]).mean()
    ref = abs(g.M0 - g[Y]).groupby(g[RID]).mean()
    ratio = 10 * np.log10(np.sum(10 ** (g[m] / 10)) / np.sum(10 ** (g[Y] / 10)))
    return dict(
        model=m,
        **r,
        macro_mae=ae.mean(),
        improved=int((ae < ref - 1e-9).sum()),
        energy_error_db=ratio,
        measured_mean=g[Y].mean(),
        predicted_mean=g[m].mean(),
        under3_n=(err < -3).sum(),
        under5_n=(err < -5).sum(),
    )


def draws(g, w, m):
    result = metrics.bootstrap(g, w, z=m)
    err = g[m] - g[Y]
    result["macro_mae"] = w @ abs(err).groupby(g[RID]).mean().values / w.sum(1)
    result["under5"] = (w @ (err < -5).groupby(g[RID]).sum().values) / (w @ g.groupby(RID).size().values)
    return result


def compare(d, out):
    rng = np.random.default_rng(P["seed"])
    summary = []
    ci = []
    delta = []
    gaps = []
    all_draws = {}
    for scope, g in scopes(d).items():
        print("Bootstrap", scope, flush=True)
        n = g[RID].nunique()
        w = rng.multinomial(n, np.ones(n) / n, size=P["boot"])
        for m in MODELS:
            pt = summarize(g, m)
            summary.append(dict(scope=scope, **pt))
            b = draws(g, w, m)
            all_draws[scope, m] = (pt, b)
            ref, rb = all_draws[scope, "M0"]
            for k, v in b.items():
                ci.append(dict(scope=scope, model=m, metric=k, value=pt[k], **metrics.interval(v)))
                if m != "M0":
                    delta.append(
                        dict(
                            scope=scope,
                            model=m,
                            metric=k,
                            delta=pt[k] - ref[k],
                            **metrics.interval(v - rb[k]),
                        )
                    )
    for base in ["RL", "Forward"]:
        for m in MODELS:
            c, cb = all_draws["Controller", m]
            r, rb = all_draws[base, m]
            for k in cb:
                gaps.append(
                    dict(
                        reference=base,
                        model=m,
                        metric=k,
                        gap=c[k] - r[k],
                        **metrics.interval(cb[k] - rb[k]),
                    )
                )
    for name, rows in [
        ("summary", summary),
        ("intervals", ci),
        ("paired_deltas", delta),
        ("generalization_gap", gaps),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def diagnostics(d, out):
    gs = scopes(d)
    recs = []
    sub = []
    rank = []
    sens = []
    diags = []
    timing = []
    contrasts = []
    for (split, rid), g in d[d.split != "Train"].groupby(["split", RID]):
        for m in MODELS:
            recs.append(
                dict(
                    split=split,
                    recording_id=rid,
                    cmd=g.cmd.iloc[0],
                    motion=g.motion.iloc[0],
                    **summarize(g, m),
                )
            )
    for scope, g in gs.items():
        for m in MODELS:
            for t in [0, 1, 2, 3]:
                rank.append(dict(scope=scope, model=m, min_db=t, **metrics.ranking(g, z=m, t=t)))
            for name, h, z in [
                ("native", g, m + "_native"),
                ("sensor_clean", g[g.sensor_clean], m),
                ("raw_match", g[g.raw_match], m),
            ]:
                sens.append(dict(scope=scope, model=m, scenario=name, **metrics.score(h, z=z)))
            tm = g[m + "_ready_ms"]
            timing.append(
                dict(
                    scope=scope,
                    model=m,
                    median=tm.median(),
                    p95=tm.quantile(0.95),
                    max_ms=tm.max(),
                    later_than_20=(tm > 20 + 1e-6).mean(),
                    outside=g[m + "_outside"].mean() if m != "M0" else np.nan,
                )
            )
        for key in [DIAG, "region", "M4_outside"] + (
            ["cmd"] if scope == "Controller" else ["motion"] if scope == "RL" else []
        ):
            for value, h in g.groupby(key):
                for m in MODELS:
                    sub.append(dict(scope=scope, variable=key, group=value, **summarize(h, m)))
    gs.update({f"C{cmd:.1f}": g for cmd, g in gs["Controller"].groupby("cmd")})
    rng = np.random.default_rng(P["seed"])
    for scope, g in gs.items():
        a = g.groupby([RID, DIAG])[[Y, *MODELS]].mean().unstack()
        diff = (a.xs(D1, axis=1, level=1) - a.xs(D2, axis=1, level=1)).dropna()
        nr = len(diff)
        wt = rng.multinomial(nr, np.ones(nr) / nr, size=P["boot"]) / nr
        for m in [Y, *MODELS]:
            contrasts.append(
                dict(
                    scope=scope,
                    model=m,
                    n_rec=nr,
                    missing=len(a) - nr,
                    contrast=diff[m].mean(),
                    gap_to_measured=(diff[m] - diff[Y]).mean(),
                    **metrics.interval(wt @ diff[m].values),
                )
            )
        for side, h in g.groupby(DIAG):
            for m in MODELS:
                diags.append(dict(scope=scope, side=side, **summarize(h, m)))
    for name, rows in [
        ("recording_metrics", recs),
        ("subgroups", sub),
        ("ranking", rank),
        ("sensitivity", sens),
        ("diagonal_metrics", diags),
        ("diagonal_contrasts", contrasts),
        ("availability", timing),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def transfer(d, out):
    sim = pd.read_csv(V2 / "simulation_features.csv")
    real = d[d.split != "Controller"]
    assert set(sim[RID]) == set(real[RID])
    rows = []
    summary = []
    for m, model in json.loads((out / "models.json").read_text())["models"].items():
        if m == "M0":
            continue
        s = sim.assign(gain=impact_gain(sim, model)).groupby(RID).gain.median()
        r = real.groupby(RID)[m + "_gain_db"].median().loc[s.index]
        assert np.isfinite(s).all()
        rows.extend(
            dict(recording_id=k, model=m, real=r[k], sim=s[k], delta=s[k] - r[k]) for k in r.index
        )
        summary.append(
            dict(
                model=m,
                n_sim=len(sim),
                n_real=len(real),
                recordings=len(s),
                real=r.median(),
                sim=s.median(),
                median_delta=(s - r).median(),
                median_abs=(s - r).abs().median(),
                rho=metrics.corr(r.values, s.values, True),
            )
        )
    pd.DataFrame(rows).to_csv(out / "sim_real_gains.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "transfer.csv", index=False)


def evaluate(out):
    d = pd.read_csv(out / "event_predictions.csv")
    transfer(d, out)
    compare(d, out)
    diagnostics(d, out)


if __name__ == "__main__":
    evaluate(OUT)
