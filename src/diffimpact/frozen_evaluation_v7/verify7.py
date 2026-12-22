"""Independent float64 replay of every head and audit of exported scores."""

import re
from PIL import Image
from scipy.special import expit
from scipy.stats import spearmanr
from cohort7 import *
from evaluate7 import tables, scopes


def check(a, b, atol=1e-8):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def replay(f, g, s, model):
    with np.load(f, allow_pickle=False) as w:
        assert sum(w[k].size for k in w) == 1441
        x = (g[s["features"]].values - s["mu"]) / s["sd"]
        for i in (0, 2, 4):
            x = x @ w[f"{i}.weight"].T + w[f"{i}.bias"]
            if i < 4:
                x *= expit(x)
        v = x.ravel()
    kind = P["models"][model][0]
    if kind == "direct":
        return s["y_mean"] + s["y_sd"] * v
    impact = g.impact_energy.values.copy()
    if kind == "gain":
        impact *= 10 ** (v * s["y_sd"] / 10)
    elif kind == "add":
        impact += s["impact_mean"] * np.logaddexp(0, v - 2)
    else:
        raise ValueError(kind)
    return 118 + 10 * np.log10(g.background_energy.values + impact)


def verify(out):
    assert __debug__
    meta = json.loads((out / "provenance.json").read_text())
    assert (
        meta["protocol_sha256"]
        == sha((out / "protocol.json").read_bytes())
        == sha((HERE / "protocol.json").read_bytes())
    )
    assert sha(DEFAULT_TABLE.read_bytes()) == meta["base_sha256"] == base.P["base_sha256"]
    assert meta["source_hashes"] == {v7_source_id(f): sha(f.read_bytes()) for f in FILES}

    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    d = read("inputs")
    assert d[ID].is_unique and len(d) == 2901 and d[RID].nunique() == 59
    audit = read("sensor_audit")
    assert audit.sha256.nunique() == len(audit) == 59
    for r in audit.itertuples():
        assert sha(data.rawbytes(r.source)) == r.sha256
    splits = read("splits")
    weights = read("weights")
    seeds = pd.read_csv(out / "seed_predictions.csv.gz")
    assert not seeds.duplicated(["fold", "model", "seed", ID]).any()
    assert len(weights) == 54
    pred = {k: t.set_index(ID) for k, t, _ in tables(out)}
    assert set(pred["mixed_loco"].index) == set(d.loc[d.split == "Controller", ID])
    total = 0
    diffs = []
    for fold, fit_mask, test_mask, candidates in folds(d):
        fit = d[fit_mask]
        g = d[test_mask]
        assert not set(fit[RID]) & set(g[RID])
        assert not fit[RID].str.startswith("1104_test").any() and not (fit.split == "RL").any()
        if fold.startswith("loco"):
            assert not set(fit[fit.split == "Controller"].cmd) & set(g.cmd) and g.cmd.nunique() == 1
        for role, q in [("fit", fit), ("evaluation", g)]:
            rr = splits[(splits.fold == fold) & (splits.role == role)]
            assert rr.set_index(RID).n.to_dict() == q.groupby(RID).size().to_dict()
        s = json.loads((out / "checkpoints" / fold / "normalization.json").read_text())
        assert s["features"] == meta["features"]

        def mean(t):
            return t.groupby([fit.split, fit[RID]]).mean().groupby(level=0).mean().mean().values

        a = fit[s["features"] + [Y, "impact_energy"]]
        mu = mean(a)
        check(mu, s["mu"] + [s["y_mean"], s["impact_mean"]])
        check(np.sqrt(mean((a - mu) ** 2))[:-1], s["sd"] + [s["y_sd"]])
        q = pred["mixed_loco" if fold.startswith("loco") else fold].loc[g[ID]]
        assert (q.fold == fold).all()
        check(q[[Y, "M0", "M3"]], g[[Y, "M0", "M3"]])
        check(q[SINGLE], pred["rl_only"].loc[g[ID], SINGLE])
        for model in candidates:
            levels = []
            for seed in P["seeds"]:
                row = weights[(weights.fold == fold) & (weights.model == model) & (weights.seed == seed)]
                assert len(row) == 1
                f = out / row.path.item()
                assert sha(f.read_bytes()) == row.sha256.item()
                pp = seeds[(seeds.fold == fold) & (seeds.model == model) & (seeds.seed == seed)]
                p = pp.set_index(ID).loc[g[ID]].predicted_dba.values
                total += len(p)
                v = replay(f, g, s, model)
                diffs.append(float(np.max(abs(v - p))))
                check(v, p, 1e-4)
                levels.append(p)
            check(10 * np.log10(np.mean(10 ** (np.asarray(levels) / 10), axis=0)), q[model])
            if P["models"][model][0] == "add":
                assert (q[model] >= q.M0 - 1e-5).all()
    assert total == len(seeds)
    summary = read("summary").set_index(["design", "scope", "model"])
    for design, t, models in tables(out):
        assert t[ID].is_unique and np.isfinite(t[models]).all().all()
        for scope, g in scopes(t).items():
            for m in models:
                r = summary.loc[design, scope, m]
                e = g[m] - g[Y]
                check(e, g[m + "_error"])
                centered = g[[Y, m]] - g.groupby(RID)[[Y, m]].transform("mean")
                check(
                    [r.n, r.recordings, r.mae, r.rmse, r.bias, r.r2, r.under5, r.rho, r.centered_rho],
                    [
                        len(g),
                        g[RID].nunique(),
                        abs(e).mean(),
                        np.sqrt((e**2).mean()),
                        e.mean(),
                        1 - (e**2).sum() / ((g[Y] - g[Y].mean()) ** 2).sum(),
                        (e < -5).mean(),
                        spearmanr(g[Y], g[m]).statistic,
                        spearmanr(centered).statistic,
                    ],
                )
    for row in read("goal_checks").itertuples():
        rl = summary.loc[row.design, "RL", row.model]
        c = summary.loc[row.design, "Controller", row.model]
        flags = [
            rl.mae <= 1,
            c.mae <= 2,
            c.r2 >= 0.3,
            c.rho >= 0.6,
            c.mae - rl.mae <= 1,
            c.under5 <= 0.05,
        ]
        assert list(row[3:-1]) == flags and sum(flags) == row.passed
    figs = list(out.rglob("*.png"))
    assert len(figs) == 14
    for path in figs:
        with Image.open(path) as im:
            check(im.info["dpi"], [300, 300], 0.1)
            im.verify()
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        assert "<svg" in path.with_suffix(".svg").read_text()
    report = (out / "evaluation_report_ko.md").read_text()
    for url in re.findall(r"\]\(([^)]+)\)", report):
        assert (out / url).exists(), url
    result = dict(
        status="passed",
        recordings=59,
        events=2901,
        checkpoints=len(weights),
        seed_predictions=total,
        max_float64_replay_error_db=max(diffs),
        summary_rows=len(summary),
        figure_sets=len(figs),
        bootstrap_draws=P["bootstrap"],
    )
    print(result)
    write_json(out / "verification.json", result)
