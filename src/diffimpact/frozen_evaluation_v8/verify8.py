"""Check split membership, validation-only choices and all networks by independent float64 replay."""

from evaluate8 import locked
from train8 import *
from scipy.special import expit
from scipy.stats import spearmanr
from PIL import Image
import re, subprocess


def check(a, b, tol=1e-8):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def replay(g, s, path, kind):
    x = (g[F].to_numpy() - s["mu"]) / s["sd"]
    with np.load(path, allow_pickle=False) as ck:
        assert sum(ck[k].size for k in ck) == 1441
        for j in [0, 2, 4]:
            x = x @ ck[f"{j}.weight"].T + ck[f"{j}.bias"]
            if j < 4:
                x = x * expit(x)
    v = x.ravel()
    if kind == "direct":
        return s["y_mean"] + v * s["y_sd"]
    e = g.impact_energy.values.copy()
    if kind == "signed":
        e *= 10 ** (0.6 * np.tanh(v))
    else:
        add = s["impact_mean"] * np.logaddexp(v - 2, 0)
        if kind == "kinetic":
            add *= 0.5 * g.mean_mass.values * g.touchdown_speed_mps.values**2 / s["kinetic_mean"]
        e += add
    return 118 + 10 * np.log10(g.background_energy.values + e)


def verify(out):
    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    sel = locked(out)
    d = pd.read_csv(V7 / "inputs.csv")
    tr = d[d.split == "Train"]
    splits = read("splits").set_index(RID)
    assert len(splits) == 24 and splits.n.to_dict() == tr.groupby(RID).size().to_dict()
    cv = read("cv_events").set_index(ID)
    test = read("event_predictions").set_index(ID)
    assert cv.index.is_unique and test.index.is_unique and d[ID].is_unique
    assert set(cv.index) == set(tr[ID]) and set(test.index) == set(d.loc[d.split != "Train", ID])
    assert set(test[RID]).isdisjoint(tr[RID]) and test[RID].nunique() == 35
    assert cv.fold.equals(cv[RID].map(splits.validation_fold))
    for table in [cv, test]:
        ref = d.set_index(ID).loc[table.index]
        assert table[RID].equals(ref[RID])
        check(table[[Y, "M0"]], ref[[Y, "M0"]])
    scores = read("cv_scores").set_index("model")
    for m in scores.index:
        check(scores.loc[m, "score"], cv_score(cv, m)["score"])
    assert sel["rank"] == scores.loc[["M11a", "M11b"], "score"].idxmin()
    assert sel["robust"] == scores.loc[scores.index.str.startswith("M13"), "score"].idxmin()
    assert sel["head"] == scores.loc[["M9", "M12", "M14"], "score"].idxmin()
    choices = {"M11": sel["rank"], "M13": sel["robust"]}
    assert sel["primary"] == min(NEW, key=lambda m: (scores.loc[choices.get(m, m), "score"], m))
    seeds = pd.read_csv(out / "seed_predictions.csv.gz")
    weights = read("weights")
    assert len(weights) == 168 and len(seeds) == 54288
    assert not seeds.duplicated([ID, "model", "seed"]).any()
    errors = []
    for fold, models in [("final", sel["models"])] + [
        (f, dict(P["candidates"], M15=sel["models"]["M15"])) for f in sorted(cv.fold.unique())
    ]:
        final = fold == "final"
        t = tr if final else tr[tr[RID].map(splits.validation_fold) != fold]
        table = test if final else cv[cv.fold == fold]
        g = d.set_index(ID).loc[table.index]
        assert set(t[RID]).isdisjoint(g[RID]) and t.split.eq("Train").all()
        root = out / "checkpoints" / fold
        s = json.loads((root / "normalization.json").read_text())
        assert s["features"] == F
        a = t[F + [Y, "impact_energy"]].assign(kin=0.5 * t.mean_mass * t.touchdown_speed_mps**2)
        means = a.groupby(t[RID]).mean().mean()
        check(means, s["mu"] + [s["y_mean"], s["impact_mean"], s["kinetic_mean"]])
        sd = np.sqrt(((a - means) ** 2).groupby(t[RID]).mean().mean())
        check(sd.values[:-2], s["sd"] + [s["y_sd"]])
        for m, config in models.items():
            levels = []
            for seed in P["seeds"]:
                v = replay(g, s, root / f"{m}_{seed}.npz", config[0])
                if final:
                    h = seeds[(seeds.model == m) & (seeds.seed == seed)].set_index(ID)
                    p = h.loc[g.index].predicted_dba.values
                    errors.append(float(abs(v - p).max()))
                    check(v, p, 1e-4)
                levels.append(v)
            p = 10 * np.log10(np.mean(10 ** (np.array(levels) / 10), axis=0))
            errors.append(float(abs(p - table[m].to_numpy()).max()))
            check(p, table[m], 1e-4)
    base = pd.read_csv(V7 / "rl_only_events.csv").set_index(ID).loc[test.index]
    check(test[BASE], base[BASE], 1e-6)
    summary = read("summary").set_index(["scope", "model"])
    for scope, g in test.groupby("split"):
        for m in ALL:
            r = summary.loc[scope, m]
            e = g[m] - g[Y]
            check(g[m + "_error"], e)
            center = g[[Y, m]] - g.groupby(RID)[[Y, m]].transform("mean")
            check(
                [
                    r.n,
                    r.recordings,
                    r.mae,
                    r.rmse,
                    r.r2,
                    r.bias,
                    r.rho,
                    r.centered_rho,
                    r.under5,
                    r.over5,
                ],
                [
                    len(g),
                    g[RID].nunique(),
                    abs(e).mean(),
                    np.sqrt((e * e).mean()),
                    1 - (e * e).sum() / ((g[Y] - g[Y].mean()) ** 2).sum(),
                    e.mean(),
                    spearmanr(g[Y], g[m]).statistic,
                    spearmanr(center).statistic,
                    (e < -5).mean(),
                    (e > 5).mean(),
                ],
            )
    rows = read("comparison_table").set_index("model")
    primary = sel["primary"]
    decision = json.loads((out / "decision.json").read_text())
    check(decision["delta"], rows.loc[primary, "Controller_mae"] - rows.loc["M9", "Controller_mae"])
    assert decision["improved"] == bool(decision["hi"] < 0 and rows.loc[primary, "RL_mae"] <= 1)
    panel = read("comparison/measured_vs_predicted").set_index(ID)
    check(panel.loc[test.index, "predicted_dba"], test[primary])
    figs = list(out.rglob("*.png"))
    assert len(figs) == 17
    for p in figs:
        with Image.open(p) as im:
            check(im.info["dpi"], [300, 300], 0.1)
            im.verify()
        assert p.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        assert "<svg" in p.with_suffix(".svg").read_text()
    info = subprocess.check_output(["pdfinfo", out / "presentation.pdf"], text=True)
    assert re.search(r"Pages:\s+10\b", info)
    text = (out / "evaluation_report_ko.md").read_text()
    for url in re.findall(r"\]\(([^)]+)\)", text):
        assert (out / url).exists(), url
    result = dict(
        status="passed",
        checkpoints=len(weights),
        cv_pairs=len(cv),
        evaluation_pairs=len(test),
        final_seed_predictions=len(seeds),
        max_replay_error_db=max(errors),
        figure_sets=len(figs),
        primary=primary,
        improved=decision["improved"],
    )
    write_json(out / "verification.json", result)
    print(result)


if __name__ == "__main__":
    verify(OUT)
