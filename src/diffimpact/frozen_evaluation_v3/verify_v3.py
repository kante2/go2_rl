"""Independent checks on pairing, training, predicted levels and published estimates."""

import json, sys, platform, re
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from PIL import Image
from ablation import HERE, OUT, P, MODELS, ID, RID, Y, V1, V2, DEFAULT_TABLE, sha, write_json, data
from evaluate_v3 import scopes


def verify(out, report=True):
    if not __debug__:
        raise RuntimeError("Assertions required")
    provenance = json.loads((out / "provenance.json").read_text())
    assert json.loads((out / "protocol.json").read_text()) == P
    assert sha(DEFAULT_TABLE.read_bytes()) == P["base_sha256"] == provenance["table_sha256"]
    for key, h in provenance["input_sha256"].items():
        assert sha((data.ROOT / key).read_bytes()) == h
    assert sha((V2 / "manifest.csv").read_bytes()) == provenance["raw_manifest_sha256"]
    d = pd.read_csv(out / "event_predictions.csv").set_index(ID, verify_integrity=True)
    ref = pd.read_csv(V1 / "event_predictions.csv").set_index(ID, verify_integrity=True)
    assert len(d) == len(ref) == 2901
    ref = ref.loc[d.index]
    assert (
        (d[[RID, "split", "region", "foot_identity"]] == ref[[RID, "split", "region", "foot_identity"]])
        .all()
        .all()
    )
    for k in [Y, "impact_energy", "background_energy", "time_s", "touchdown_timestamp_s"]:
        np.testing.assert_allclose(d[k], ref[k], atol=1e-14, rtol=1e-10)
    np.testing.assert_allclose(d.M0, ref.predicted_dba, atol=1e-7, rtol=0)
    assert d.groupby(RID).split.nunique().max() == 1
    t = d[d.split == "Train"]
    oof = pd.read_csv(out / "oof_train.csv").set_index(ID, verify_integrity=True)
    assert set(oof.index) == set(t.index)
    locked = json.loads((out / "models.json").read_text())
    assert set(locked["fit_recordings"]) == set(t[RID]) and len(locked["fit_recordings"]) == 24
    co = pd.read_csv(out / "coefficients.csv")
    for name, cols in MODELS.items():
        spec = locked["models"][name]
        assert spec["features"] == cols
        for held in [None, *sorted(t[RID].unique())]:
            train = t[t[RID] != held]
            test = d if held is None else t[t[RID] == held]
            if cols:
                b = (
                    co[(co.model == name) & (co.excluded == (held or "none"))]
                    .set_index("feature")
                    .loc[cols]
                )
                x = np.log(train[cols])
                mean = x.groupby(train[RID]).mean().mean()
                sd = np.sqrt(((x - mean) ** 2).groupby(train[RID]).mean().mean())
                np.testing.assert_allclose(b["mean"], mean)
                np.testing.assert_allclose(b.sd, sd)
                if held is None:
                    np.testing.assert_allclose(spec["beta_db"], b.beta)
                    np.testing.assert_allclose(spec["log_mean"], mean)
                    np.testing.assert_allclose(spec["log_sd"], sd)
                z = (x - mean) / sd
                ei = train.impact_energy * 10 ** ((z @ b.beta) / 10)
                tot = ei + train.background_energy
                residual = 118 + 10 * np.log10(tot) - train[Y]
                grad = (
                    z.mul(residual * ei / tot, axis=0).groupby(train[RID]).mean().mean()
                    + P["ridge"] * b.beta
                )
                assert grad.abs().max() < 1e-5
                gain = ((np.log(test[cols]) - mean) / sd) @ b.beta
            else:
                gain = 0
            energy = test.impact_energy * 10 ** (gain / 10)
            pred = 118 + 10 * np.log10(energy + test.background_energy)
            np.testing.assert_allclose(
                pred, test[name] if held is None else oof.loc[test.index, name], atol=1e-7, rtol=0
            )
    s = pd.read_csv(out / "summary.csv").set_index(["scope", "model"])
    c = pd.read_csv(out / "mse_components.csv")
    np.testing.assert_allclose(c.total, c.within + c.offset)
    for scope, g in scopes(d).items():
        for name in MODELS:
            r = s.loc[scope, name]
            assert r.n == len(g) and r.recordings == g[RID].nunique() and r.invalid == 0
            e = g[name] - g[Y]
            center = g[[Y, name]] - g.groupby(RID)[[Y, name]].transform("mean")
            np.testing.assert_allclose(
                [r.mae, r.rmse, r.bias, r.r2, r.under3, r.under5, r.rho, r.centered_rho],
                [
                    e.abs().mean(),
                    np.sqrt((e**2).mean()),
                    e.mean(),
                    1 - (e**2).sum() / ((g[Y] - g[Y].mean()) ** 2).sum(),
                    (e < -3).mean(),
                    (e < -5).mean(),
                    spearmanr(g[name], g[Y]).statistic,
                    spearmanr(center).statistic,
                ],
                atol=1e-10,
            )
    deltas = pd.read_csv(out / "paired_deltas.csv")
    assert (deltas.valid == P["boot"]).all() and (deltas.lo <= deltas.hi).all()
    for r in deltas.itertuples():
        assert (
            abs(r.delta - (s.loc[(r.scope, r.model), r.metric] - s.loc[(r.scope, "M0"), r.metric]))
            < 1e-10
        )
    rec = pd.read_csv(out / "recording_metrics.csv")
    assert len(rec) == 175 and not rec.duplicated([RID, "model"]).any()
    figs = list((out / "figures").glob("*.png"))
    assert len(figs) == 5
    for p in figs:
        with Image.open(p) as img:
            assert min(img.info["dpi"]) > 299 and img.width > 2500
            img.verify()
        assert p.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    if report:
        doc = (out / "evaluation_report_ko.md").read_text()
        for link in re.findall(r"\]\(([^)]+)\)", doc):
            assert link == "verification.json" or (out / link).exists(), link
    checks = dict(
        status="passed",
        events=len(d),
        recordings=d[RID].nunique(),
        same_as_v1=True,
        train_only_fit_stationarity=True,
        checked_addon_fits=100,
        summary_rows=len(s),
        paired_estimates=len(deltas),
        bootstrap_draws=P["boot"],
        png_pdf_pairs=len(figs),
        report_links_checked=report,
        python=platform.python_version(),
        packages={k: version(k) for k in ["torch", "numpy", "scipy", "pandas", "Pillow", "matplotlib"]},
        code_sha256={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
    )
    write_json(out / "verification.json", checks)
    print("Passed", len(d), "event checks and", len(deltas), "paired comparisons", flush=True)


if __name__ == "__main__":
    verify(OUT)
