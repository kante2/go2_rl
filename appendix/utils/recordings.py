from utils.stats import *
from utils.source import recording, primary
from itertools import combinations


def first():
    v = recording().query("split=='val'").reset_index(drop=True)
    save(1, "recordings", v)
    pairs = []
    res = []
    for label, key in [("Real", "pred_real_median"), ("MuJoCo", "pred_sim_median")]:
        for i, j in combinations(v.index, 2):
            x = v.gt_median[i] - v.gt_median[j]
            y = v[key][i] - v[key][j]
            pairs.append(
                dict(
                    source=label,
                    i=i,
                    j=j,
                    a=v.label[i],
                    b=v.label[j],
                    delta_gt=x,
                    delta_pred=y,
                    same=v.motion[i] == v.motion[j],
                    forward=v.motion[i] == v.motion[j] == "Forward",
                    outcome="Tie" if x * y == 0 else "Correct" if x * y > 0 else "Incorrect",
                )
            )
        p = pd.DataFrame(pairs).query("source==@label")
        delta = p.delta_gt.abs()
        for kind, groups in [
            (
                "condition",
                {
                    "All": p,
                    "Same": p[p.same],
                    "Different": p[~p.same],
                    "Forward": p[p.forward],
                    "Cross-policy": p.iloc[:0],
                },
            ),
            (
                "gap",
                {
                    s: p[(delta >= l) & (delta < h)]
                    for s, l, h in zip(
                        ["0–0.5", "0.5–1", "1–2", "≥2"], [0, 0.5, 1, 2], [0.5, 1, 2, np.inf]
                    )
                },
            ),
        ]:
            for name, g in groups.items():
                u = v.loc[sorted(set(g.i) | set(g.j))]
                n = g.delta_gt.ne(0).sum()
                c = (g.outcome == "Correct").sum()
                res.append(
                    dict(
                        source=label,
                        kind=kind,
                        condition=name,
                        correct=c,
                        total=n,
                        accuracy_pct=100 * c / n if n else np.nan,
                        recordings=len(u),
                        **coeff(u.gt_median, u[key])
                    )
                )
    save(1, "pairs", pairs)
    save(1, "ranking", res)
    assert len(pairs) == 30


def second():
    d = primary()
    c = []
    records = []
    summary = []
    reps = []
    for (model, policy), g in d.groupby(["model", "policy"]):
        ctx = dict(model=model, policy=policy)
        g = g.sort_values(["recording_id", "time_s"]).copy()
        g[["x", "y"]] = centered(g)
        g["index_td"] = g.groupby("recording_id").cumcount() + 1
        c.append(g)
        rec = []
        for rid, t in g.groupby("recording_id"):
            rec.append(
                dict(
                    **ctx,
                    recording_id=rid,
                    motion=t.motion.iloc[0],
                    **scores(t.measured_dba, t.predicted_dba, True)
                )
            )
        r = pd.DataFrame(rec)
        r["label"] = r.motion.str[0] + (r.groupby("motion").cumcount() + 1).astype(str)
        records.extend(r.to_dict("records"))
        rep = (
            r.assign(distance=(r.mae - r.mae.median()).abs())
            .sort_values(["distance", "recording_id"])
            .iloc[0]
        )
        reps.append(g[g.recording_id == rep.recording_id])
        for motion, t in [("All", g), *g.groupby("motion")]:
            m = r if motion == "All" else r[r.motion == motion]
            row = dict(**ctx, motion=motion, recordings=len(m), n=len(t))
            macro = (
                m[["mae", "rmse", "bias", "pearson", "spearman", "kendall", "accuracy_pct"]]
                .mean()
                .to_dict()
            )
            summary.extend(
                [
                    dict(row, aggregation="Pooled", **sample(t), **interval(t)),
                    dict(row, aggregation="Centered", **coeff(t.x, t.y)),
                    dict(row, aggregation="Macro", **macro),
                ]
            )
    save(2, "events", pd.concat(c))
    save(2, "representatives", pd.concat(reps))
    save(2, "recordings", records)
    save(2, "performance", summary)


def third():
    d = recording()
    tr = d[d.split == "train"]
    v = d[d.split == "val"]
    diff = tr.pred_sim_median - tr.gt_median
    params = {
        "Original": (1, 0),
        "Mean": (1, -diff.mean()),
        "Median": (1, -diff.median()),
        "Linear": np.polyfit(tr.pred_sim_median, tr.gt_median, 1),
    }
    rows = []
    data = []
    assert len(tr) == 24 and not set(tr.recording) & set(v.recording)
    for method, (a, b) in params.items():
        est = a * v.pred_sim_median + b
        err = est - v.gt_median
        delta = err.abs() - (v.pred_sim_median - v.gt_median).abs()
        frame = v.assign(
            method=method,
            predicted=est,
            error=err,
            delta_abs=delta,
            recording_id=v.recording,
            absolute_error_db=err.abs(),
        )
        data.append(frame)
        rows.append(
            dict(
                method=method,
                a=a,
                b=b,
                increased=(delta > 0).sum(),
                **scores(v.gt_median, est, True),
                **interval(frame)
            )
        )
    assert len(set(z["correct"] for z in rows[:3])) == 1
    save(3, "train", tr)
    save(3, "calibration", rows)
    save(3, "residuals", pd.concat(data))
