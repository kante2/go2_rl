"""Full-cohort evaluation with paired cluster resampling and simulation diagnostics."""

from study import *


def transfer(out, d, spec):
    s = pd.read_csv(out / "simulation_inputs.csv")
    real = d[d.split != "Controller"].copy()
    ready = []
    for f in [real, s]:
        x = transform(f)
        for m in P["models"]:
            q = 10 ** (gains(x, spec, m) / 10) * np.array(spec["share"])
            f[m + "_gain_db"] = 10 * np.log10(q.sum(1))
        ready.append(f.groupby(RID)[[*S, *[m + "_gain_db" for m in P["models"]]]].median())
    a, b = ready
    assert a.index.equals(b.index) and len(a) == 30
    a.add_prefix("real_").join(b.add_prefix("sim_")).to_csv(out / "transfer_recordings.csv")
    rows = []
    for k in a:
        rows.append(
            dict(
                metric=k,
                real=a[k].median(),
                sim=b[k].median(),
                median_delta=(b[k] - a[k]).median(),
                median_abs=(b[k] - a[k]).abs().median(),
                rho=metrics.corr(a[k].values, b[k].values, True),
            )
        )
    pd.DataFrame(rows).to_csv(out / "transfer.csv", index=False)


def evaluate(out):
    d = pd.read_csv(out / "event_predictions.csv")
    spec = json.loads((out / "models.json").read_text())
    transfer(out, d, spec)
    rng = np.random.default_rng(P["seed"])
    scores = []
    intervals = []
    paired = []
    sides = []
    rec = []
    win = []
    components = []
    support = []
    tr = d[d.split == "Train"]
    for rid, g in d[d.split != "Train"].groupby(RID):
        for m in MODELS:
            rec.append(
                dict(recording_id=rid, split=g.split.iloc[0], cmd=g.cmd.iloc[0], **summarize(g, m))
            )
    for scope, g in scopes(d).items():
        n = g[RID].nunique()
        weights = rng.multinomial(n, np.ones(n) / n, size=P["boot"])
        pts = {}
        bs = {}
        for side, h in g.groupby(DIAG):
            for m in MODELS:
                sides.append(dict(scope=scope, side=side, **summarize(h, m)))
        for k in S:
            support.append(
                dict(
                    scope=scope,
                    feature=k,
                    train_min=tr[k].min(),
                    train_max=tr[k].max(),
                    outside=(~g[k].between(tr[k].min(), tr[k].max())).mean(),
                )
            )
        for m in MODELS:
            v = summarize(g, m)
            scores.append(dict(scope=scope, **v))
            e = g[m] - g[Y]
            mu = e.groupby(g[RID]).transform("mean")
            comp = dict(
                scope=scope,
                model=m,
                total=(e**2).mean(),
                offset=(mu**2).mean(),
                within=((e - mu) ** 2).mean(),
            )
            components.append(comp)
            b = metrics.bootstrap(g, weights, z=m, full=False)
            b["under5"] = (
                weights
                @ (e < -5).groupby(g[RID]).sum().values
                / (weights @ g.groupby(RID).size().values)
            )
            b["macro_mae"] = weights @ abs(e).groupby(g[RID]).mean().values / n
            pts[m] = v
            bs[m] = b
            for k, t in b.items():
                intervals.append(dict(scope=scope, model=m, metric=k, value=v[k], **metrics.interval(t)))
            if m in P["models"]:
                for w in W:
                    rr = metrics.score(g, y=w, z=m + "_" + w)
                    win.append(dict(scope=scope, model=m, window=w, **rr))
        for m, ref in [
            ("M5", "M4"),
            ("M6R", "M5"),
            ("M6V", "M5"),
            ("M6", "M5"),
            ("M6", "M4"),
            ("M6", "M3"),
            ("M6", "M6V"),
            ("M6", "M0"),
        ]:
            for k, t in bs[m].items():
                paired.append(
                    dict(
                        scope=scope,
                        model=m,
                        reference=ref,
                        metric=k,
                        delta=pts[m][k] - pts[ref][k],
                        **metrics.interval(t - bs[ref][k])
                    )
                )
    for name, rows in [
        ("summary", scores),
        ("intervals", intervals),
        ("paired_deltas", paired),
        ("diagonal_metrics", sides),
        ("recording_metrics", rec),
        ("window_metrics", win),
        ("mse_components", components),
        ("support", support),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    evaluate(OUT)
