"""Recheck provenance, every audio label and statistics against independent operations."""

import io
import json
import platform
import re
import sys
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
import scipy
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
import torch
from inputs import P, ROOT, HERE, DEFAULT_TABLE, POLICY, REF, OLD, common, git, sha, RID, F, R, T, V
from estimates import weighted_rho, groups, Y, Z
from inference import db, energy


def load_bytes(rel):
    return git("show", rel) if rel.startswith("e26423f:") else (ROOT / rel).read_bytes()


def verify(out):
    read = lambda name: pd.read_csv(out / (name + ".csv"))
    cfg = json.loads((out / "checkpoint_manifest.json").read_text())
    assert sha(DEFAULT_TABLE) == cfg["model_sha256"] == P["table_sha256"]
    assert sha(POLICY) == cfg["policy_sha256"] and sha(REF) == cfg["reference_sha256"]
    assert P == json.loads((out / "evaluation_config.json").read_text())
    for rev, rel in [
        ("84da6b3", cfg["model"]),
        ("8d4270d", "src/locomotion_rl/go2_noise_aware/noise_model/diffimpact_ensemble.pt"),
    ]:
        assert common.digest(git("show", rev + ":" + rel)) == cfg["model_sha256"]
    d = read("event_predictions")
    assert d.event_id.is_unique and d.groupby(RID).split.nunique().max() == 1
    manifest = read("dataset_manifest")
    for k in [RID, "raw_sha256", "audio_sha256", "sensor_sha256"]:
        assert manifest[k].is_unique
    assert d.groupby("split").size().to_dict() == {"Train": 639, "RL": 155, "Controller": 2107}
    assert d.groupby("split")[RID].nunique().to_dict() == {"Train": 24, "RL": 6, "Controller": 29}
    assert d.groupby(RID).size().equals(manifest.set_index(RID).n_pairs.sort_index())
    assert ((d.front_id == 0) & (d.rear_id == 3) | (d.front_id == 1) & (d.rear_id == 2)).all()
    assert (d[T].abs() <= 80.0001).all() and np.isclose(
        d[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].min(1), 0
    ).all()
    assert set(cfg["features"]) == set(common.FEATURES)
    for key, side in [(F, "front"), (R, "rear")]:
        np.testing.assert_allclose(
            d[key], np.maximum(0.001, -d[side + "_foot_vz_pre"] - d[side + "_body_vz_pre"]), atol=2e-7
        )
    feat = read("feature_check").set_index("feature").loc[["foot_vz_pre", "body_vz_pre"]]
    np.testing.assert_allclose(feat.recovered_mu, feat.table_mu, atol=1e-6)
    np.testing.assert_allclose(feat.recovered_sd + 1e-6, feat.table_sd, atol=1e-6)
    # Full complex FFT, independent window indices and PCM lookup from original clocks.
    f2 = np.maximum(1, abs(np.fft.fftfreq(4800, 1 / 48000))) ** 2
    wt = (
        12194**2
        * f2**2
        / ((f2 + 20.6**2) * (f2 + 12194**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)))
    ) / 0.79434639
    assert abs(wt[100] - 1) < 0.001
    worst = 0
    for row in manifest.itertuples():
        raw = load_bytes(row.source)
        assert common.digest(raw) == row.raw_sha256
        sub = d[d[RID] == row.recording_id]
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            start = np.rint(
                (sub.touchdown_timestamp_s.values - 0.02 - float(z["audio_t0"]))
                / float(z["audio_slope"])
            ).astype(int)
            pcm = z["audio"][start[:, None] + np.arange(4800)] / 32768.0
        filtered = np.fft.ifft(np.fft.fft(pcm - pcm.mean(1)[:, None]) * wt).real
        for sl, key in [(slice(960, 4800), Y), (slice(0, 720), "pre_dba")]:
            delta = abs(db(np.mean(filtered[:, sl] ** 2, 1)) - sub[key].values)
            worst = max(worst, float(delta.max()))
    assert worst < 1e-6, worst
    bg = json.loads((out / "preprocessing_config.json").read_text())
    for name, src in bg["sources"].items():
        path = (
            "e26423f:src/sim_to_real_data/real_sim/" + name
            if name.startswith("NORMAL")
            else "src/sim_to_real_data/real_sim_1126/" + name
        )
        assert common.digest(load_bytes(path)) == src["sha256"]
    for src in json.loads((out / "provenance.json").read_text())["command_companions"].values():
        assert common.digest(load_bytes(src["source"])) == src["sha256"]
    seed = d[[f"seed{s}_impact_dba" for s in range(3)]]
    np.testing.assert_allclose(
        db(energy(seed).mean(1) + bg["background_energy"]), d[Z], atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(db(d.front_energy + d.rear_energy), d.impact_prediction_dba, atol=1e-5)
    np.testing.assert_allclose(d.error_db, d[Z] - d[Y], atol=1e-10)
    assert ((d[Y] > d.pre_dba) == d.impact_measured_dba.notna()).all()
    assert (
        np.isfinite(d[[Y, Z, "impact_prediction_dba", "absolute_error_db", "pair_cost_contribution"]])
        .all()
        .all()
    )
    assert not np.isinf(d.select_dtypes("number")).any().any()
    assert not d.actual_online_step_cost.notna().any()
    summary = read("overall_metrics").query("aggregation=='pooled'").set_index("scope")
    pairs = read("matched_event_pairs")
    tol = json.loads((out / "matching_limits.json").read_text())
    for kind, p in pairs.groupby("match"):
        assert p.rl_event_id.is_unique and p.controller_event_id.is_unique
        assert (p.rl_foot_identity == p.controller_foot_identity).all()
        for k in [V] if kind == "speed" else [F, R, T, V]:
            assert (abs(p["delta_" + k]) <= tol[k] + 1e-8).all()
        np.testing.assert_allclose(p.delta_residual, p.delta_predicted - p.delta_measured, atol=1e-8)
    for name, g in groups(d).items():
        r = summary.loc[name]
        a, b = g[Y], g[Z]
        np.testing.assert_allclose(
            [r.mae, r.rmse, r.r2, r.rho, r.bias],
            [
                mean_absolute_error(a, b),
                np.sqrt(mean_squared_error(a, b)),
                r2_score(a, b),
                stats.spearmanr(a, b).statistic,
                np.mean(b - a),
            ],
        )
        w = np.arange(len(g)) % 3
        np.testing.assert_allclose(
            weighted_rho(a.values, b.values, w[None, :])[0],
            stats.spearmanr(np.repeat(a.values, w), np.repeat(b.values, w)).statistic,
        )
        wins = 0
        total = 0
        for _, u in g.groupby(RID):
            x = u[Y].values
            y = u[Z].values
            wins += ((x[:, None] > x) & (y[:, None] > y)).sum()
            total += (x[:, None] > x).sum()
        np.testing.assert_allclose(wins / total, r.accuracy)
        assert total == r.comparisons
    assert (read("bootstrap_confidence_intervals").valid == P["bootstrap"]).all()
    assert read("recording_metrics").n.sum() == len(d)
    report = (out / "evaluation_report_ko.md").read_text()
    for ref in re.findall(r"\]\(([^)]+)\)", report):
        if ref != "verification.json":  # emitted after all checks have passed
            assert (out / ref).exists(), ref
    for name in ["RL", "Forward", "Controller"]:
        for k in ["mae", "rmse", "r2", "bias", "rho"]:
            assert f"{summary.loc[name,k]:.3f}" in report
    figures = list((out / "figures").rglob("*.png"))
    assert len(figures) == len(manifest) + 13
    for fig in figures:
        with Image.open(fig) as im:
            assert min(im.info["dpi"]) >= 299.9
            im.verify()
        assert fig.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    result = dict(
        passed=True,
        events=len(d),
        raw_recordings_verified=len(manifest),
        max_pcm_difference_db=worst,
        figures_each_format=len(figures),
        table_sha256=sha(DEFAULT_TABLE),
        features_checked=["foot_vz_pre", "body_vz_pre"],
        python=sys.version,
        platform=platform.platform(),
        packages={m.__name__: m.__version__ for m in (np, pd, scipy, sklearn, torch, matplotlib)},
        code={p.name: sha(p) for p in HERE.glob("*.py")},
        protocol_sha256=sha(HERE / "protocol.json"),
        prior_csv=sha(OLD / "section1_rl_to_rl/event_predictions.csv"),
        bootstrap=P["bootstrap"],
    )
    common.write_json(out / "verification.json", result)
    print(
        "PASS",
        len(d),
        "events,",
        len(figures),
        "PNG/PDF pairs. Maximum independent PCM difference",
        worst,
    )
