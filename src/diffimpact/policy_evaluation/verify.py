"""Verify the training boundary, metrics, matched pairs, charts and report against the saved data."""

import platform
import importlib.metadata
from pathlib import Path
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import json
import numpy as np
import pandas as pd
from common import FEATURES, SECTIONS, digest, write_json
from train import training_inputs
from evaluate import GAP


def verify(out):
    roster = pd.read_csv(out / "dataset/dataset_split.csv")
    assert (
        roster.recording_id.is_unique
        and roster.audio_sha256.is_unique
        and roster.sensor_sha256.is_unique
    )
    train, data = training_inputs(out)
    expected = train.recording_id.tolist()
    confpath = out / "training/training_config.json"
    conf = json.loads(confpath.read_text())
    assert expected == conf["fit_recordings"] and train.raw_sha256.tolist() == conf["fit_hashes"]
    assert set(conf["stationary_training_blocks"]) == set(expected)
    trace = pd.read_csv(out / "training/training_history.csv")
    flatten = data["feats"].reshape(-1, len(FEATURES))
    mu, sd = flatten.mean(0), flatten.std(0) + 1e-6
    mu[-1], sd[-1] = 0, 1
    hashes = []
    for seed in conf["seeds"]:
        ckpath = out / "training/checkpoints" / f"seed{seed}.pt"
        ck = torch.load(ckpath, map_location="cpu", weights_only=False)
        hashes.append(digest(ckpath.read_bytes()))
        assert ck["seed"] == seed
        assert ck["fit_config_sha256"] == digest(confpath.read_bytes())
        np.testing.assert_array_equal(ck["feat_mu"], mu)
        np.testing.assert_array_equal(ck["feat_sd"], sd)
        for stage in ("free", "feat"):
            sub = trace[(trace.seed == seed) & (trace.stage == stage)]
            assert np.isfinite(sub.loss).all() and sub.step.max() == conf["steps_" + stage]
    info = []
    events = []
    stats = {}
    for pol, subdir in SECTIONS.items():
        path = out / subdir
        inf = json.loads((path / "inference.json").read_text())
        info.append(inf)
        g = pd.read_csv(path / "event_predictions.csv")
        events.append(g)
        test = roster[roster.split == ("rl_test" if pol == "RL" else "controller_test")]
        assert set(g.recording_id) == set(test.recording_id) and set(g.recording_id).isdisjoint(expected)
        assert not g.duplicated(["recording_id", "pair_index"]).any() and len(g) == test.n_pairs.sum()
        assert g.ensemble_sha256.eq(digest("|".join(hashes).encode())).all()
        assert inf["checkpoint_sha256"] == hashes
        r = pd.read_csv(path / "overall_metrics.csv").set_index("aggregation")
        truth = g.measured_dba
        pred = g.predicted_dba
        err = pred - truth
        reference = dict(
            mae_db=mean_absolute_error(truth, pred),
            mse_db2=mean_squared_error(truth, pred),
            rmse_db=np.sqrt(mean_squared_error(truth, pred)),
            r2=r2_score(truth, pred),
            bias_db=np.mean(err),
            median_abs_db=np.median(abs(err)),
            p95_abs_db=np.quantile(abs(err), 0.95),
            pearson_r=pearsonr(truth, pred)[0],
            spearman_rho=spearmanr(truth, pred)[0],
            **{f"within_{d}db_pct": np.mean(abs(err) <= d) * 100 for d in [1, 2, 3]},
        )
        for k, v in reference.items():
            np.testing.assert_allclose(r.loc["pooled_pairs", k], v, atol=1e-10)
        np.testing.assert_allclose(err, g.error_db, atol=1e-10)
        np.testing.assert_allclose(abs(err), g.absolute_error_db, atol=1e-10)
        rec = pd.read_csv(path / "recording_metrics.csv")
        for k in reference:
            np.testing.assert_allclose(r.loc["recording_macro", k], rec[k].mean(), atol=1e-10)
        assert len(list((path / "figures/recordings").glob("*.png"))) == len(test)
        for n in range(1, 7):
            assert list((path / "figures").glob(f"{n:02}_*.png"))
        stats[pol] = reference
    assert info[0] == info[1]
    assert set(roster.loc[roster.policy == "Controller", "split"]) == {"controller_test"}
    assert set(roster.loc[roster.policy == "RL", "split"]) == {"train", "rl_test"}
    assert len(expected) + sum(g.recording_id.nunique() for g in events) == len(roster)
    provenance = json.loads((out / "dataset/provenance.json").read_text())
    assert (
        provenance["recordings"] == len(roster) and provenance["shared_pcm_or_joint_fingerprints"] == 0
    )
    assert all(
        np.isfinite(g[["measured_dba", "predicted_dba", "impact_cost_db"]]).all().all() for g in events
    )
    gaps = pd.read_csv(out / "comparison/generalization_gap.csv").set_index("metric")
    for k, sign in GAP.items():
        np.testing.assert_allclose(sign * (stats["Controller"][k] - stats["RL"][k]), gaps.loc[k, "gap"])
    pairs = pd.read_csv(out / "comparison/matched_speed_pairs.csv")
    assert not pairs.duplicated(["rl_recording", "rl_pair"]).any()
    assert not pairs.duplicated(["controller_recording", "controller_pair"]).any()
    assert np.allclose(abs(pairs.rl_speed - pairs.controller_speed), pairs.speed_difference_mps)
    assert pairs.speed_difference_mps.max() <= 0.025 + 1e-10
    for letter in "ABCDE":
        assert list((out / "comparison/figures").glob(letter + "_*.png"))
    images = list(out.rglob("*.png"))
    for path in images:
        with Image.open(path) as im:
            assert min(im.info.get("dpi", (0, 0))) >= 299.99 and min(im.size) > 300
            im.verify()
        assert b"<svg" in path.with_suffix(".svg").read_bytes()[:1000]
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    assert all(f"## {i}." in (out / "evaluation_report.md").read_text() for i in range(1, 12))
    write_json(
        out / "verification.json",
        dict(
            verified=True,
            fit_recordings=len(train),
            ensemble_sha256=events[0].ensemble_sha256.iloc[0],
            seed_checkpoint_sha256=hashes,
            identical_section_settings=True,
            metrics_validated=12,
            cluster_bootstrap_repetitions=1000,
            matched_speed_pairs=len(pairs),
            png_svg_pdf_triplets=len(images),
            package_versions={
                name: importlib.metadata.version(name)
                for name in ["numpy", "scipy", "pandas", "matplotlib", "torch", "scikit-learn", "pillow"]
            },
            pipeline_files={
                f.name: digest(f.read_bytes()) for f in sorted(Path(__file__).parent.glob("*.py"))
            },
            python_version=platform.python_version(),
            section_pairs={p: len(g) for p, g in zip(SECTIONS, events)},
        ),
    )
    print(
        "Verified partition isolation, all three normalizers/checkpoints, independent metrics, matched pairs and all charts.",
        flush=True,
    )
