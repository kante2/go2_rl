"""Event-weighted scores and paired recording-cluster intervals on identical events."""

from cohort7 import *
from evaluate_v3 import summarize

DESIGNS = ["rl_only", "mixed_fixed", "mixed_loco"]


def tables(out):
    for key in DESIGNS:
        yield key, pd.read_csv(out / (key + "_events.csv")), BASE + ([] if key == "rl_only" else MULTI)


def scopes(d):
    c = d[d.split == "Controller"]
    g = {"Controller": c, "Focus": c[c.cmd.isin([0.6, 0.8])]}
    if "RL" in d.split.unique():
        g["RL"] = d[d.split == "RL"]
        g["Forward"] = g["RL"][g["RL"].motion == "Forward"]
    return g


def draws(g, m, w):
    b = metrics.bootstrap(g, w, z=m, full=False)
    e = g[m] - g[Y]
    b["under5"] = (w @ (e < -5).groupby(g[RID]).sum().values) / (w @ g.groupby(RID).size().values)
    b["macro_mae"] = w @ abs(e).groupby(g[RID]).mean().values / w.sum(1)
    return b


def group_results(g, m):
    r = summarize(g, m)
    err = g[m] - g[Y]
    r.update(
        over3=(err > 3).mean(),
        over5=(err > 5).mean(),
        worst_recording_mae=abs(err).groupby(g[RID]).mean().max(),
    )
    return r


def evaluate(out):
    rng = np.random.default_rng(P["seed"])
    summary = []
    interval = []
    paired = []
    gaps = []
    rec = []
    sub = []
    seeds = []
    goals = []
    diag = []
    seed = pd.read_csv(out / "seed_predictions.csv.gz")
    for design, d, models in tables(out):
        print("Scoring", design, flush=True)
        point = {}
        draw = {}
        pairs = [(m, "M0") for m in models if m != "M0"] + [
            (m, "M3") for m in models if m not in ["M0", "M3"]
        ]
        pairs += [
            ("M9", "M7"),
            ("M9", "M8"),
            ("M8", "M8_ERM"),
            ("M7", "MLP"),
            ("M9", "MLP_DRO"),
            ("MLP_DRO", "MLP"),
        ]
        if design != "rl_only":
            pairs += [("M10", "M7"), ("M10", "M9"), ("M10", "MD_MLP"), ("MD_MLP", "MLP")]
        gr = scopes(d)
        for scope, g in gr.items():
            n = g[RID].nunique()
            w = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"])
            for m in models:
                r = group_results(g, m)
                b = draws(g, m, w)
                point[scope, m] = r
                draw[scope, m] = b
                summary.append(dict(design=design, scope=scope, **r))
                for k, v in b.items():
                    interval.append(
                        dict(
                            design=design,
                            scope=scope,
                            model=m,
                            metric=k,
                            value=r[k],
                            **metrics.interval(v)
                        )
                    )
            for m, ref in pairs:
                for k, t in draw[scope, m].items():
                    paired.append(
                        dict(
                            design=design,
                            scope=scope,
                            model=m,
                            reference=ref,
                            metric=k,
                            delta=point[scope, m][k] - point[scope, ref][k],
                            **metrics.interval(t - draw[scope, ref][k])
                        )
                    )
            if scope in ["Focus", "Controller", "RL"]:
                z = g.groupby([RID, DIAG])[[Y, *models]].mean().unstack()
                diff = (z.xs(D1, level=1, axis=1) - z.xs(D2, level=1, axis=1)).dropna()
                for m in [Y, *models]:
                    diag.append(
                        dict(
                            design=design,
                            scope=scope,
                            model=m,
                            recordings=len(diff),
                            delta=diff[m].mean(),
                            gap_to_measurement=(diff[m] - diff[Y]).mean(),
                        )
                    )
        if "RL" in gr:
            for ref in ["RL", "Forward"]:
                for m in models:
                    gap = point["Controller", m]["mae"] - point[ref, m]["mae"]
                    sample = draw["Controller", m]["mae"] - draw[ref, m]["mae"]
                    if m == "M0":
                        b0 = gap
                        raw = sample
                    gaps.append(
                        dict(
                            design=design,
                            reference=ref,
                            model=m,
                            gap=gap,
                            reduction=b0 - gap,
                            reduction_pct=100 * (b0 - gap) / b0,
                            **metrics.interval(raw - sample)
                        )
                    )
                    if ref == "RL":
                        r = point["Controller", m]
                        vals = dict(
                            RL_mae_max=point["RL", m]["mae"],
                            Controller_mae_max=r["mae"],
                            Controller_r2_min=r["r2"],
                            Controller_rho_min=r["rho"],
                            Controller_under5_max=r["under5"],
                            gap_max=gap,
                        )
                        flags = {
                            k: (vals[k] >= limit if k.endswith("min") else vals[k] <= limit)
                            for k, limit in P["goals"].items()
                        }
                        goals.append(dict(design=design, model=m, **flags, passed=sum(flags.values())))
        for (split, rid), g in d.groupby(["split", RID]):
            for m in models:
                rec.append(
                    dict(
                        design=design,
                        split=split,
                        recording_id=rid,
                        cmd=g.cmd.iloc[0],
                        **group_results(g, m)
                    )
                )
        for scope in ["RL", "Controller", "Focus"]:
            if scope not in gr:
                continue
            g = gr[scope]
            for col in [DIAG, "region"] + (
                ["cmd"] if scope == "Controller" else ["motion"] if scope == "RL" else []
            ):
                for label, h in g.groupby(col):
                    for m in models:
                        sub.append(
                            dict(
                                design=design,
                                scope=scope,
                                variable=col,
                                group=label,
                                **group_results(h, m)
                            )
                        )
            for m in models:
                h = g[g.sample_age_ms <= 10]
                sub.append(
                    dict(
                        design=design,
                        scope=scope,
                        variable="sample_age_ms",
                        group="<=10",
                        **group_results(h, m)
                    )
                )
        sel = seed[seed.fold.isin(d.fold.unique())]
        for (model, s), u in sel.groupby(["model", "seed"]):
            h = (
                d[[ID, RID, "split", Y, "M0"]]
                .merge(u[[ID, "predicted_dba"]], on=ID, validate="1:1")
                .rename(columns={"predicted_dba": model})
            )
            assert len(h) == len(d)
            for scope, g in h.groupby("split"):
                seeds.append(dict(design=design, seed=s, scope=scope, **group_results(g, model)))
    for k, rows in [
        ("summary", summary),
        ("intervals", interval),
        ("paired_deltas", paired),
        ("generalization_gap", gaps),
        ("recording_metrics", rec),
        ("subgroups", sub),
        ("seed_metrics", seeds),
        ("goal_checks", goals),
        ("diagonal_contrasts", diag),
    ]:
        pd.DataFrame(rows).to_csv(out / (k + ".csv"), index=False)


if __name__ == "__main__":
    evaluate(OUT)
