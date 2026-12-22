"""Recording-aware estimates. Bootstrap correlations use frequency-weighted midranks."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wasserstein_distance
from inputs import P, RID, M, F, R, T, V, X, common, reference, REF, OLD

Y = "measured_dba"
Z = "predicted_dba"
C = "cost_equivalent_total_dba"
GROUPS = ["RL", "Forward", "Controller"]


def groups(d):
    return {
        k: (d[(d.split == "RL") & (d.motion == "Forward")] if k == "Forward" else d[d.split == k])
        for k in GROUPS
    }


def corr(x, y, rank=False):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(rankdata(x) if rank else x, rankdata(y) if rank else y)[0, 1]


def counts(g, y=Y, z=Z, t=0):
    a, b = g[y].values, g[z].values
    i, j = np.triu_indices(len(g), 1)
    v = a[i] - a[j]
    w = b[i] - b[j]
    keep = (v != 0) & (np.abs(v) >= t)
    return np.array([keep.sum(), ((v * w > 0) & keep).sum(), ((w == 0) & keep).sum()])


def ranking(g, y=Y, z=Z, t=0):
    n, w, h = np.array([counts(u, y, z, t) for _, u in g.groupby(RID)]).T
    return dict(
        comparisons=n.sum(),
        rank_recordings=(n > 0).sum(),
        accuracy=w.sum() / n.sum() if n.sum() else np.nan,
        tie_rate=h.sum() / n.sum() if n.sum() else np.nan,
        inversion_rate=(n - w - h).sum() / n.sum() if n.sum() else np.nan,
        macro_accuracy=np.mean(w[n > 0] / n[n > 0]) if n.any() else np.nan,
    )


def score(g, y=Y, z=Z):
    valid = g[[y, z]].notna().all(axis=1)
    g = g[valid]
    a, b = g[y].values, g[z].values
    e = b - a
    ae = abs(e)
    un = np.maximum(-e, 0)
    r = {RID: g[RID].nunique(), "n": len(g), "invalid": (~valid).sum()}
    r["recordings"] = r.pop(RID)
    if not len(g):
        return r
    centered = g[[y, z]] - g.groupby(RID)[[y, z]].transform("mean")
    rho = corr(a, b, True)
    r.update(
        mae=ae.mean(),
        mse=np.mean(e**2),
        rmse=np.sqrt(np.mean(e**2)),
        bias=e.mean(),
        r2=1 - np.mean(e**2) / np.var(a) if np.ptp(a) > 0 else np.nan,
        pearson=corr(a, b),
        rho=rho,
        centered_rho=corr(*centered.values.T, rank=True),
        error_variance=np.var(e),
        median_abs=np.median(ae),
        abs_p90=np.percentile(ae, 90),
        abs_p95=np.percentile(ae, 95),
        abs_p99=np.percentile(ae, 99),
        under=(e < 0).mean(),
        shortfall=un.mean(),
        under_magnitude=un[un > 0].mean() if (un > 0).any() else np.nan,
        under_p95=np.percentile(un, 95),
        under_p99=np.percentile(un, 99),
        max_under=un.max(),
        reason="" if np.isfinite(rho) else "constant or n<2",
    )
    for j in [1, 2, 3, 5]:
        r[f"under{j}"] = (e < -j).mean()
        if j < 5:
            r[f"within{j}"] = (ae <= j).mean()
    if r["recordings"] == 1:
        r["macro_rho"] = rho
        r["valid_rho"] = int(np.isfinite(rho))
    else:
        vals = [corr(u[y].values, u[z].values, True) for _, u in g.groupby(RID)]
        r["valid_rho"] = np.isfinite(vals).sum()
        r["macro_rho"] = np.nanmean(vals) if r["valid_rho"] else np.nan
    r.update(ranking(g, y, z))
    return r


def weighted_ranks(values, w):
    # Integer weight k is exactly k replicated observations, including ties.
    _, inv = np.unique(values, return_inverse=True)
    order = inv.argsort()
    start = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    mass = np.add.reduceat(w[:, order], start, axis=1)
    return (mass.cumsum(1) - 0.5 * mass)[:, inv]


def weighted_rho(x, y, w):
    a = weighted_ranks(x, w) - w.sum(1)[:, None] / 2
    b = weighted_ranks(y, w) - w.sum(1)[:, None] / 2
    return (w * a * b).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1))


def bootstrap(g, weights, y=Y, z=Z, full=True):
    index, keys = pd.factorize(g[RID], sort=True)
    a, b = g[y].values, g[z].values
    e = b - a
    cluster = [u for _, u in g.groupby(RID)]
    n, w, _ = np.array([counts(u, y, z) for u in cluster]).T
    nr = weights @ n
    res = {"accuracy": weights @ w / nr}
    center = g[[y, z]] - g.groupby(RID)[[y, z]].transform("mean")
    macro = np.array([corr(u[y].values, u[z].values, True) for u in cluster])
    res["macro_rho"] = weights @ np.nan_to_num(macro) / (weights @ np.isfinite(macro))
    N = weights @ np.bincount(index)

    def mean(v):
        return weights @ np.bincount(index, weights=v) / N

    res.update(
        mae=mean(abs(e)),
        rmse=np.sqrt(mean(e**2)),
        bias=mean(e),
        under3=mean(e < -3),
        r2=1 - mean(e**2) / (mean(a * a) - mean(a) ** 2),
    )
    if full:
        order = np.argsort(abs(e))
        chunks = np.array_split(weights, 50)
        res["abs_p95"] = []
        res["rho"] = []
        res["centered_rho"] = []
        for chunk in chunks:
            ww = chunk[:, index].astype(float)
            res["rho"].extend(weighted_rho(a, b, ww))
            res["centered_rho"].extend(weighted_rho(*center.values.T, ww))
            cum = ww[:, order].cumsum(1)
            q = 0.95 * (cum[:, -1] - 1)
            val = lambda k: abs(e)[order[(cum <= k[:, None]).sum(1)]]
            res["abs_p95"].extend(val(np.floor(q)) * (1 - q % 1) + val(np.ceil(q)) * (q % 1))
    return {k: np.array(v) for k, v in res.items()}


def interval(v):
    v = v[np.isfinite(v)]
    return dict(
        lo=np.percentile(v, 2.5) if len(v) else np.nan,
        hi=np.percentile(v, 97.5) if len(v) else np.nan,
        valid=len(v),
    )


def intervals(d, out):
    rng = np.random.default_rng(P["seed"])
    rows = []
    gap = []
    B = {}
    S = {}
    paired = []
    for name, g in groups(d).items():
        n = g[RID].nunique()
        weights = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"])
        B[name] = bootstrap(g, weights)
        S[name] = score(g)
        for k, v in B[name].items():
            rows.append(dict(scope=name, metric=k, value=S[name][k], **interval(v)))
        for z in [C, "mean_db_prediction", "floor_only_dba", "penalty_only_dba"]:
            bs = bootstrap(g, weights, z=z, full=False)
            pt = score(g, z=z)
            for k, v in bs.items():
                paired.append(
                    dict(
                        scope=name,
                        variant=z,
                        metric=k,
                        delta=pt[k] - S[name][k],
                        **interval(v - B[name][k]),
                    )
                )
    for name in ["RL", "Forward"]:
        for k, v in B[name].items():
            gap.append(
                dict(
                    reference=name,
                    metric=k,
                    delta=S["Controller"][k] - S[name][k],
                    **interval(B["Controller"][k] - v),
                )
            )
    for fname, data in [
        ("bootstrap_confidence_intervals", rows),
        ("generalization_gap", gap),
        ("paired_variants", paired),
    ]:
        pd.DataFrame(data).to_csv(out / (fname + ".csv"), index=False)


def shift(d, out):
    data = []
    stats = []
    for k in [
        F,
        R,
        M,
        "maximum_speed_mps",
        T,
        V,
        "front_body_vz_pre",
        "rear_body_vz_pre",
        "front_impulse20",
        "rear_impulse20",
        Y,
        Z,
        "error_db",
        "distance",
        "pre_dba",
        "foot_identity",
        "lead",
    ]:
        cat = k in ("foot_identity", "lead")
        edges = None if cat else np.histogram_bin_edges(d[k].dropna(), bins=30)
        for name, g in {**groups(d), "Train": d[d.split == "Train"]}.items():
            a = g[k].dropna()
            if cat:
                for key, val in a.value_counts().items():
                    stats.append(
                        dict(scope=name, feature=k, category=key, n=val, frequency=val / len(a))
                    )
            else:
                stats.append(
                    dict(
                        scope=name,
                        feature=k,
                        n=len(a),
                        mean=a.mean(),
                        sd=a.std(),
                        min=a.min(),
                        max=a.max(),
                        **{"p" + str(p): np.percentile(a, p) for p in [1, 5, 25, 50, 75, 95, 99]},
                    )
                )
            for ref in ["Train", "RL"]:
                if name == ref or name == "Train":
                    continue
                b = d[d.split == ref][k].dropna()
                if cat:
                    overlap = (
                        pd.concat(
                            [a.value_counts(normalize=True), b.value_counts(normalize=True)], axis=1
                        )
                        .fillna(0)
                        .min(axis=1)
                        .sum()
                    )
                    wd = ood = np.nan
                else:
                    overlap = np.minimum(
                        np.histogram(a, edges)[0] / len(a), np.histogram(b, edges)[0] / len(b)
                    ).sum()
                    wd = wasserstein_distance(a, b)
                    ood = (~a.between(b.min(), b.max())).mean()
                data.append(
                    dict(scope=name, ref=ref, feature=k, wasserstein=wd, overlap=overlap, outside=ood)
                )
    pd.DataFrame(data).to_csv(out / "distribution_shift.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "distribution_statistics.csv", index=False)


def tables(d, out):
    rng = np.random.default_rng(P["seed"])

    def write(name, rows):
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)

    rec = pd.DataFrame(
        [
            dict(recording_id=key, split=g.split.iloc[0], motion=g.motion.iloc[0], **score(g))
            for key, g in d.groupby(RID)
        ]
    )
    write("recording_metrics", rec)
    reps = {}
    allrows = []
    ranks = []
    cost = []
    support = []
    loo = []
    bins = []
    impact = []
    repro = []
    errors = []
    diag = []
    for name, g in {**groups(d), "Train": d[d.split == "Train"]}.items():
        sub = rec[rec[RID].isin(g[RID])]
        macro = sub.select_dtypes("number").mean().to_dict()
        macro.update(n=len(g), recordings=len(sub), valid_rho=sub.rho.count())
        allrows.extend(
            [
                dict(scope=name, aggregation="pooled", **score(g)),
                dict(scope=name, aggregation="macro", **macro),
            ]
        )
        med = sub.mae.median()
        rid = sub.assign(distance=abs(sub.mae - med)).sort_values(["distance", RID]).iloc[0][RID]
        reps[name] = dict(recording_id=rid, median_mae=med)
        if name == "Train":
            continue
        if name == "RL":
            for key in sub[RID]:
                loo.append(dict(omitted=key, **score(g[g[RID] != key])))
        for var in ["region", "sparsity", *["support_" + k for k in [M, "maximum_speed_mps", *X]]]:
            for level, u in g.groupby(var):
                support.append(dict(scope=name, axis=var, level=level, **score(u)))
        for key in ["impact_class", "loud", "confirmed_recontact"]:
            for val, u in g.groupby(key):
                impact.append(dict(scope=name, condition=key, level=val, **score(u)))
        for feat, step in [
            (M, P["speed_bin_mps"]),
            (F, 0.1),
            (R, 0.1),
            ("maximum_speed_mps", 0.1),
            (V, 0.1),
            (Z, 2),
            ("ensemble_std_db", 0.25),
        ]:
            ids = np.floor(g[feat] / step)
            for j in range(int(ids.min()), int(ids.max()) + 1):
                u = g[ids == j]
                row = dict(scope=name, axis=feat, left=j * step, right=(j + 1) * step, **score(u))
                if len(u):
                    z = u.groupby(RID).agg(
                        n=("error_db", "size"),
                        bias=("error_db", "sum"),
                        mae=("absolute_error_db", "sum"),
                        under3=("error_db", lambda x: (x < -3).sum()),
                    )
                    w = rng.multinomial(len(z), np.ones(len(z)) / len(z), size=P["bootstrap"])
                    for col in ["mae", "bias", "under3"]:
                        row[col + "_lo"], row[col + "_hi"] = np.percentile(
                            (w @ z[col].values) / (w @ z.n.values), [2.5, 97.5]
                        )
                bins.append(row)
        for tag, h in [("all", g), *list(g.groupby("region"))]:
            for z in [Z, C, "quietpaw", "pair_cost_contribution"]:
                for threshold in [0, 1, 2, 3]:
                    ranks.append(
                        dict(
                            scope=name,
                            region=tag,
                            score=z,
                            min_db=threshold,
                            **ranking(h, z=z, t=threshold),
                        )
                    )
            for z in [Z, C]:
                fq = h.false_quiet if z == Z else h.cost_false_quiet
                errors.append(
                    dict(
                        scope=name,
                        region=tag,
                        variant=z,
                        false_quiet=fq.mean(),
                        conditional=fq[h.loud].mean(),
                        n_loud=int(h.loud.sum()),
                        n_false=int(fq.sum()),
                        uncertainty_abs_rho=corr(
                            h.ensemble_std_db.values, abs(h[z] - h[Y]).values, True
                        ),
                        **score(h, z=z),
                    )
                )
        for z in [Z, C, "floor_only_dba", "penalty_only_dba", "mean_db_prediction"]:
            cost.append(dict(scope=name, variant=z, **score(g, z=z)))
        for z in ["quietpaw", "pair_cost_contribution", "impact_prediction_dba"]:
            cent = g[[Y, z]] - g.groupby(RID)[[Y, z]].transform("mean")
            diag.append(
                dict(
                    scope=name,
                    variant=z,
                    rho=corr(g[Y].values, g[z].values, True),
                    centered_rho=corr(*cent.values.T, True),
                    **ranking(g, z=z),
                )
            )
        for y, z in [
            (Y, Z),
            (Y, "mean_db_prediction"),
            ("impact_measured_dba", "impact_prediction_dba"),
        ]:
            repro.append(dict(scope=name, target=y, variant=z, **score(g, y, z)))
    old = pd.read_csv(REF)
    a = old[old.scope.str.startswith("val:")]
    mean = lambda col: np.average(a[col], weights=a.n)
    repro.append(
        dict(
            scope="historical_csv",
            target=Y,
            variant="reaggregated_rounding",
            n=a.n.sum(),
            mae=mean("mae"),
            bias=mean("bias"),
            rmse=np.sqrt(mean("mse")),
        )
    )
    repro.append(
        dict(scope="historical_csv", target=Y, variant="reported", **old.iloc[0].drop("scope").to_dict())
    )
    recent = pd.read_csv(OLD / "section1_rl_to_rl/event_predictions.csv")
    repro.append(dict(scope="recent_csv", target=Y, variant="separate_fit", **score(recent)))
    overlap = d.merge(recent, on=[RID, "pair_index"], suffixes=("", "_recent"))
    assert np.allclose(overlap.measured_dba, overlap.measured_dba_recent)
    write(
        "recent_overlap",
        [
            dict(
                recording_id=k,
                original=g.split.iloc[0],
                n=len(g),
                recent_mae=g.absolute_error_db_recent.mean(),
                frozen_mae_diagnostic=g.absolute_error_db.mean(),
            )
            for k, g in overlap.groupby(RID)
        ],
    )
    write(
        "motion_metrics",
        [dict(split=k, motion=m, **score(g)) for (k, m), g in d.groupby(["split", "motion"])],
    )
    for name, data in [
        ("overall_metrics", allrows),
        ("ranking_metrics", ranks),
        ("noise_cost_metrics", cost),
        ("training_support_metrics", support),
        ("leave_one_out", loo),
        ("velocity_bin_metrics", bins),
        ("high_impact_metrics", impact),
        ("reproduction_metrics", repro),
        ("underprediction_metrics", errors),
        ("ranking_baselines", diag),
    ]:
        write(name, data)
    write("forward_only_metrics", [r for r in allrows if r["scope"] in ["Forward", "Controller"]])
    common.write_json(out / "representative_recordings.json", reps)
    d[d.split != "Train"].sort_values("error_db").groupby("split").head(10).to_csv(
        out / "worst_underpredictions.csv", index=False
    )
    shift(d, out)
    intervals(d, out)
