"""After selection, evaluate fixed predictions on all original held-out pairs."""

from train8 import *
from evaluate7 import draws, group_results
from cohort7 import D1, D2


def locked(out):
    for p, h in json.loads((out / "manifest.json").read_text()).items():
        assert digest(out / p) == h
    for name, h in P["source_sha256"].items():
        assert digest(V7 / name) == h
    sel = json.loads((out / "selection.json").read_text())
    for k, p in [
        ("protocol", "protocol.json"),
        ("splits", "splits.csv"),
        ("cv_scores", "cv_scores.csv"),
    ]:
        assert digest(out / p) == sel[k]
    assert digest(HERE / "protocol.json") == sel["protocol"]
    weights = pd.read_csv(out / "weights.csv")
    for row in weights.itertuples():
        assert digest(out / row.path) == row.sha256
    return sel


def infer(out):
    sel = locked(out)
    source = pd.read_csv(V7 / "inputs.csv")
    g = source[source.split.isin(["RL", "Controller"])].copy()
    assert set(g[RID]).isdisjoint(train_data()[RID]) and g[ID].is_unique
    assert g.groupby("split").size().to_dict() == {"Controller": 2107, "RL": 155}
    ref = pd.read_csv(V7 / "rl_only_events.csv").set_index(ID).loc[g[ID]]
    np.testing.assert_allclose(g[[Y, "M0"]], ref[[Y, "M0"]], atol=1e-9, rtol=0)
    root = out / "checkpoints" / "final"
    s = json.loads((root / "normalization.json").read_text())
    seeds = []
    summary = []
    for m, config in sel["models"].items():
        ps = []
        for seed in P["seeds"]:
            levels = predict(root, g, m, config, s, seed)
            ps.append(levels)
            seeds.append(pd.DataFrame(dict(event_id=g[ID], model=m, seed=seed, predicted_dba=levels)))
            for split, h in g.assign(**{m: levels}).groupby("split"):
                summary.append(dict(scope=split, seed=seed, **group_results(h, m)))
        g[m] = ensemble(ps)
        if m in BASE:
            np.testing.assert_allclose(g[m], ref[m], atol=1e-6, rtol=0)
    for m in ALL:
        g[m + "_error"] = g[m] - g[Y]
    save(out, "seed_metrics", summary)
    save(
        out,
        "event_predictions",
        g[
            [
                ID,
                RID,
                "policy",
                "split",
                "cmd",
                "motion",
                "time_s",
                "touchdown_timestamp_s",
                DIAG,
                SPEED,
                "actual_speed_mps",
                "command_speed",
                "relative_timing_ms",
                "sample_age_ms",
                "region",
                Y,
                *ALL,
                *[m + "_error" for m in ALL],
            ]
        ],
    )
    pd.concat(seeds).to_csv(
        out / "seed_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print("Frozen references match Ver.7", flush=True)


def pair_accuracy(g, m, t, w):
    a = np.array([metrics.counts(h, z=m, t=t)[:2] for _, h in g.groupby(RID)])
    n, good = (w @ a).T
    return (
        int(a[:, 0].sum()),
        int(a[:, 1].sum()),
        np.divide(good, n, out=np.full(len(w), np.nan), where=n > 0),
    )


def evaluate(out):
    sel = locked(out)
    d = pd.read_csv(out / "event_predictions.csv")
    c = d[d.split == "Controller"]
    rl = d[d.split == "RL"]
    focus = c.cmd.isin([0.6, 0.8])
    groups = {
        "RL": rl,
        "Controller": c,
        "Forward": rl[rl.motion == "Forward"],
        "Focus": c[focus],
        "Other": c[~focus],
    }
    rng = np.random.default_rng(P["seed"])
    rows = {
        k: []
        for k in [
            "summary",
            "recording_metrics",
            "paired_deltas",
            "intervals",
            "ranking",
            "subgroups",
            "goals",
            "diagonals",
            "comparison_table",
        ]
    }
    pts = {}
    boot = {}
    for scope, g in groups.items():
        n = g[RID].nunique()
        w = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"])
        for m in ALL:
            h = group_results(g, m)
            ref_mae = abs(g.M9 - g[Y]).groupby(g[RID]).mean()
            ae = abs(g[m] - g[Y]).groupby(g[RID]).mean()
            h["better_than_M9"] = int((ae < ref_mae - 1e-9).sum())
            h["improved_vs_M0"] = h.pop("improved")
            b = draws(g, m, w)
            if scope in ["RL", "Controller"]:
                for t in [0, 2, 3]:
                    total, correct, sample = pair_accuracy(g, m, t, w)
                    k = f"acc_{t}db"
                    h[k] = correct / total
                    b[k] = sample
                    rows["ranking"].append(
                        dict(
                            scope=scope,
                            model=m,
                            min_diff_db=t,
                            comparisons=total,
                            correct=correct,
                            accuracy=h[k],
                            **metrics.interval(sample),
                        )
                    )
            pts[scope, m] = h
            boot[scope, m] = b
            rows["summary"].append(dict(scope=scope, **h))
            for k, v in b.items():
                rows["intervals"].append(
                    dict(scope=scope, model=m, metric=k, value=h[k], **metrics.interval(v))
                )
        for m in ALL:
            for ref in ["M0", "M9", "MLP", "M7"]:
                if m == ref:
                    continue
                for k, v in boot[scope, m].items():
                    rows["paired_deltas"].append(
                        dict(
                            scope=scope,
                            model=m,
                            reference=ref,
                            metric=k,
                            delta=pts[scope, m][k] - pts[scope, ref][k],
                            **metrics.interval(v - boot[scope, ref][k]),
                        )
                    )
        for m in [Y, *ALL]:
            z = g.groupby([RID, DIAG])[m].mean().unstack().dropna()
            rows["diagonals"].append(
                dict(scope=scope, model=m, recordings=len(z), delta=(z[D1] - z[D2]).mean())
            )

    def gap(m):
        return (
            pts["Controller", m]["mae"] - pts["RL", m]["mae"],
            boot["Controller", m]["mae"] - boot["RL", m]["mae"],
        )

    for m in ALL:
        r = pts["RL", m]
        q = pts["Controller", m]
        gp, dist = gap(m)
        vals = dict(
            RL_mae=r["mae"],
            Controller_mae=q["mae"],
            gap=gp,
            **{k: q[k] for k in ["rmse", "r2", "rho", "centered_rho", "under5"]},
        )
        flags = {
            k: vals[k] >= limit if k in ["r2", "rho", "centered_rho"] else vals[k] <= limit
            for k, limit in P["goals"].items()
        }
        rows["goals"].append(dict(model=m, **flags, passed=sum(flags.values())))
        rows["comparison_table"].append(
            dict(
                model=m,
                **vals,
                passed=sum(flags.values()),
                bias=q["bias"],
                over5=q["over5"],
                accuracy=q["accuracy"],
                acc_3db=q["acc_3db"],
                under5_n=q["under5_n"],
                better_than_M9=q["better_than_M9"],
                gap_reduction_pct=100 * (1 - gp / gap("M0")[0]),
            )
        )
        for ref in ["M0", "M9"]:
            if m != ref:
                rows["paired_deltas"].append(
                    dict(
                        scope="Controller-RL",
                        model=m,
                        reference=ref,
                        metric="gap",
                        delta=gp - gap(ref)[0],
                        **metrics.interval(dist - gap(ref)[1]),
                    )
                )
    for (split, rid), g in d.groupby(["split", RID]):
        for m in ALL:
            rows["recording_metrics"].append(
                dict(split=split, recording_id=rid, cmd=g.cmd.iloc[0], **group_results(g, m))
            )
    smax = train_data()[SPEED].max()
    for scope, g in [("Controller", c), ("RL", rl)]:
        for col in [DIAG, "region", "cmd" if scope == "Controller" else "motion"]:
            for key, h in g.groupby(col):
                for m in ALL:
                    rows["subgroups"].append(
                        dict(scope=scope, variable=col, group=key, **group_results(h, m))
                    )
    for key, g in [
        ("above_train_max", c[c[SPEED] > smax]),
        ("measured_ge70", c[c[Y] >= 70]),
        ("sample_age_le10", c[c.sample_age_ms <= 10]),
    ]:
        for m in ALL:
            rows["subgroups"].append(
                dict(scope="Controller", variable="diagnostic", group=key, **group_results(g, m))
            )
    for k, v in rows.items():
        save(out, k, v)
    primary = sel["primary"]
    test = next(
        r
        for r in rows["paired_deltas"]
        if r["scope"] == "Controller"
        and r["model"] == primary
        and r["reference"] == "M9"
        and r["metric"] == "mae"
    )
    write_json(
        out / "decision.json",
        dict(
            **test,
            RL_mae=pts["RL", primary]["mae"],
            improved=bool(test["hi"] < 0 and pts["RL", primary]["mae"] <= 1),
        ),
    )
    print(pd.DataFrame(rows["comparison_table"]).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    infer(OUT)
    evaluate(OUT)
