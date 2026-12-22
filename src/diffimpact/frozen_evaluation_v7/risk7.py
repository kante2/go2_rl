"""Post-hoc diagnostics only. No reward term, operating threshold or learned calibration."""

from cohort7 import *
from scipy.stats import spearmanr, rankdata
from evaluate7 import tables


def auc(y, s):
    n = int(y.sum())
    m = len(y) - n
    if n * m == 0:
        return np.nan
    return (rankdata(s)[y].sum() - n * (n + 1) / 2) / (n * m)


def risk(out):
    inp = pd.read_csv(out / "inputs.csv").set_index(ID)
    preds = pd.read_csv(out / "seed_predictions.csv.gz")
    rows = []
    events = []
    for design, d, models in tables(out):
        model = "M9" if design == "rl_only" else "M10"
        for fold, g in d.groupby("fold"):
            s = json.loads((out / "checkpoints" / fold / "normalization.json").read_text())
            scores = (
                preds[(preds.fold == fold) & (preds.model == model)]
                .pivot(index=ID, columns="seed", values="predicted_dba")
                .loc[g[ID]]
            )
            assert np.isfinite(scores).all().all()
            z = (inp.loc[g[ID], s["features"]].values - s["mu"]) / s["sd"]
            events.append(
                g[[ID, RID, "split", "cmd", "fold"]].assign(
                    design=design,
                    model=model,
                    seed_sd=scores.std(axis=1).values,
                    z_rms=np.sqrt((z * z).mean(1)),
                    z_max=abs(z).max(1),
                    error_db=g[model] - g[Y],
                )
            )
    data = pd.concat(events, ignore_index=True)
    for (design, split), g in data.groupby(["design", "split"]):
        for k in ["seed_sd", "z_rms", "z_max"]:
            y = g.error_db.values
            s = g[k].values
            rows.append(
                dict(
                    design=design,
                    split=split,
                    score=k,
                    n=len(y),
                    under5=int((y < -5).sum()),
                    rho_abs_error=spearmanr(s, abs(y)).statistic,
                    auc_under5=auc(y < -5, s),
                    auc_abs5=auc(abs(y) > 5, s),
                )
            )
    data.to_csv(out / "risk_events.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "risk_summary.csv", index=False)


def extremes(out):
    """Descriptive slices only. Do not use in any fit, stopping or model selection."""
    from evaluate7 import group_results

    d = pd.read_csv(out / "inputs.csv")
    top = d[d.split == "Train"].touchdown_speed_mps.max()
    limit = {k: d.loc[train, "touchdown_speed_mps"].max() for k, train, _, _ in folds(d)}
    rows = []
    for design, t, models in tables(out):
        g = t[t.split == "Controller"]
        for model in models:
            bound = g.fold.map(limit) if model in MULTI else pd.Series(top, index=g.index)
            for key, mask in [
                ("above_rl_max", g.touchdown_speed_mps > top),
                ("above_fit_max", g.touchdown_speed_mps > bound),
                ("measured_70_or_more", g[Y] >= 70),
            ]:
                if not mask.any():
                    continue
                rows.append(dict(design=design, criterion=key, **group_results(g[mask], model)))
    pd.DataFrame(rows).to_csv(out / "extremes.csv", index=False)
