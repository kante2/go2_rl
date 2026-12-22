"""Read-only adapters to the Final deployment and the local frozen evaluation."""

from config import *
import json, hashlib
from functools import lru_cache
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def meta(path):
    return json.loads(path.read_text())


def recording():
    d = pd.read_csv(R / "sim_real_pred_v1126/per_recording.csv")
    v = pd.read_csv(V7 / "inputs.csv")
    r = (
        v[v.policy == "RL"]
        .groupby("recording_id")
        .agg(
            motion=("motion", "first"),
            n=("event_id", "size"),
            gt=("measured_dba", "median"),
            split_v=("split", "first"),
        )
    )
    d = d.join(r, on="recording", validate="1:1")
    assert (d.n_real == d.n).all() and d.split.eq("val").equals(d.split_v.eq("RL"))
    assert (d["gt"] - d.gt_median).abs().max() < 0.011
    d["label"] = d.motion.str[0] + (d.groupby(["split", "motion"]).cumcount() + 1).astype(str)
    return d


@lru_cache(None)
def policy():
    rows = []
    roster = pd.read_csv(E / "dataset/dataset_split.csv")
    assert all(
        roster[k].is_unique for k in ["recording_id", "raw_sha256", "audio_sha256", "sensor_sha256"]
    )
    # The frozen inference manifests hash the original path strings.
    provenance = (E / "dataset/provenance.json").read_bytes()
    original = provenance.replace(
        b"plots/prediction/05_archive/original_evaluation/",
        b"plots/prediction/results/noise_prediction_evaluation/",
    )
    for folder in sorted(E.glob("section*")):
        h = meta(folder / "inference.json")
        d = pd.read_csv(folder / "event_predictions.csv")
        assert not set(d.recording_id) & set(roster.query("split=='train'").recording_id)
        assert all(
            sha(E / f"training/checkpoints/seed{i}.pt") == s
            for i, s in enumerate(h["checkpoint_sha256"])
        )
        assert sha(E / "training/training_config.json") == h["training_config_sha256"]
        assert h["preprocessing_sha256"] in {hashlib.sha256(blob).hexdigest() for blob in (provenance, original)}
        assert h["spl_offset"] == 118
        r = pd.read_csv(folder / "recording_metrics.csv").set_index("recording_id")
        np.testing.assert_allclose(
            d.groupby("recording_id").absolute_error_db.mean().sort_index(), r.mae_db.sort_index()
        )
        stats = pd.read_csv(folder / "overall_metrics.csv").iloc[0]
        np.testing.assert_allclose(
            [d.absolute_error_db.mean(), d.error_db.mean(), len(d)],
            [stats.mae_db, stats.bias_db, stats.n_pairs],
        )
        d["model"] = "PE"
        d["event_id"] = d.recording_id + "#" + d.pair_index.astype(str)
        rows.append(d)
    f = pd.concat(rows, ignore_index=True)
    assert f.ensemble_sha256.nunique() == 1 and f.event_id.is_unique
    return f


def tensors(d, model):
    import torch

    x = np.stack([d[[s + "_" + f for f in model.features]].values for s in ("front", "rear")], 1)
    legs = d[["front_id", "rear_id"]].to_numpy(int).ravel()
    offsets = d[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].to_numpy().ravel() / 1000
    assert np.isfinite(x).all() and offsets.min() >= 0 and offsets.max() < 0.08001
    return (
        torch.FloatTensor(x.reshape(len(legs), -1)),
        torch.LongTensor(legs),
        torch.FloatTensor(offsets),
    )


def predict(d, model):
    from inference import members, db

    x, l, t = tensors(d, model)
    y = model.foot_energy(x, l, t)
    e = members(model, l.numpy(), y["contact_speed"].numpy().astype(float), t.numpy())
    np.testing.assert_allclose(db(e.mean(1)), db(y["energy"].numpy()), atol=0.0001, rtol=0)
    np.testing.assert_allclose(db(e).std(1, ddof=1), y["db_std"], atol=0.0001, rtol=0)
    d = d.copy()
    for i, side in enumerate(["front", "rear"]):
        d[side + "_std_db"] = y["db_std"].numpy()[i::2]
        d[side + "_energy"] = y["energy"].numpy()[i::2].astype(float)
    d["ood_score"] = y["ood"].numpy().reshape(-1, 2).sum(1)
    d["ood"] = d.ood_score > 0
    d["impact_energy"] = d.front_energy + d.rear_energy
    pair = e.reshape(-1, 2, 3).sum(1)
    for i in range(3):
        d[f"seed{i}_impact_fs2"] = pair[:, i]
    d["impact_sigma_db"] = db(pair).std(1, ddof=1)
    return d, db(pair + d.background_energy.values[:, None])


def ensemble(d, model, levels, seeds):
    g = d.copy()
    g["model"] = model
    for i, s in enumerate(seeds):
        g[f"seed{s}_dba"] = levels[:, i]
    g["mean_energy_fs2"] = (10 ** ((levels - 118) / 10)).mean(1)
    g["predicted_dba"] = 118 + 10 * np.log10(g.mean_energy_fs2)
    g["sigma_db"] = levels.std(1, ddof=1)
    g["error_db"] = g.predicted_dba - g.measured_dba
    g["absolute_error_db"] = g.error_db.abs()
    g["under_db"] = (-g.error_db).clip(lower=0)
    return g


def m12(d):
    from verify8 import replay, F

    root = V8 / "checkpoints/final"
    norm = meta(root / "normalization.json")
    assert norm["features"] == F and np.isfinite(d[F]).all().all()
    weights = (
        pd.read_csv(V8 / "weights.csv").query("fold=='final' and model=='M12'").sort_values("seed")
    )
    assert list(weights.seed) == [1026, 1027, 1028]
    levels = []
    for w in weights.itertuples():
        assert sha(V8 / w.path) == w.sha256
        levels.append(replay(d, norm, V8 / w.path, "kinetic"))
    return ensemble(d, "M12", np.stack(levels, 1), weights.seed)


@lru_cache(None)
def frozen():
    from inputs import DiffImpactNoiseModel, DEFAULT_TABLE

    assert sha(DEFAULT_TABLE) == meta(V1 / "checkpoint_manifest.json")["model_sha256"]
    model = DiffImpactNoiseModel()
    man = pd.read_csv(V2 / "manifest.csv")
    assert man.sha256.is_unique and man.recording_id.is_unique
    v = pd.read_csv(V7 / "inputs.csv", float_precision="round_trip")
    train = v.query("split=='Train'")
    assert (
        train.groupby("recording_id").size().to_dict()
        == pd.read_csv(V8 / "splits.csv").set_index("recording_id").n.to_dict()
    )
    ref = pd.read_csv(V8 / "event_predictions.csv").set_index("event_id")
    assert not set(train.recording_id) & set(ref.recording_id)
    assert set(v.loc[v.split != "Train", "event_id"]) == set(ref.index)
    g = v.set_index("event_id").loc[ref.index].reset_index()
    d = (
        pd.read_csv(V2 / "events.csv", float_precision="round_trip")
        .set_index("event_id")
        .loc[ref.index]
        .reset_index()
    )
    assert d.recording_id.equals(g.recording_id)
    np.testing.assert_allclose(d.measured_dba, ref.measured_dba, rtol=0, atol=1e-8)
    np.testing.assert_allclose(g.measured_dba, d.measured_dba)
    a, levels = predict(d, model)
    m = ensemble(a, "M0", levels, range(3))
    for i in range(3):
        np.testing.assert_allclose(levels[:, i], d[f"seed{i}_total_dba"], rtol=0, atol=1e-4)
    b = m12(g)
    b["ood"] = a.ood
    b["ood_score"] = a.ood_score
    seeds = (
        pd.read_csv(V8 / "seed_predictions.csv.gz")
        .query("model=='M12'")
        .pivot(index="event_id", columns="seed", values="predicted_dba")
        .loc[ref.index]
    )
    np.testing.assert_allclose(b[[f"seed{i}_dba" for i in seeds]], seeds, atol=0.0001, rtol=0)
    for h, name in [(b, "M12"), (m, "M0")]:
        h["reference_delta_db"] = h.predicted_dba - ref[name].values
        assert h.reference_delta_db.abs().max() < 0.0001
    return m, b, model


KEYS = "model policy motion recording_id event_id time_s touchdown_timestamp_s foot_identity actual_speed_mps command_speed touchdown_speed_mps measured_dba predicted_dba error_db absolute_error_db".split()


def primary():
    return pd.concat([x[KEYS] for x in [*frozen()[:2], policy()]], ignore_index=True)


@lru_cache(None)
def pe_models():
    from inputs import ds, dm
    import torch

    config = meta(E / "section1_rl_to_rl/inference.json")
    policy()  # verify checkpoint and training manifest digests before loading
    models = []
    for s in config["seeds"]:
        ck = torch.load(E / f"training/checkpoints/seed{s}.pt", map_location="cpu", weights_only=False)
        assert ck["fit_config_sha256"] == config["training_config_sha256"]
        net = dm.DiffImpact(**ck["config"])
        ds.T.load_state(net, ck["state"])
        models.append((ck, net.eval()))
    return models


def pe_estimates(raw):
    import torch
    from inputs import ds

    output = []
    with torch.no_grad():
        for ck, net in pe_models():
            norm = ((raw["feats"] - ck["feat_mu"]) / ck["feat_sd"]).astype(np.float32)
            draws = ds.T.evaluate(net, dict(raw, feats=norm), "cpu", use_feats=True, draws=8)["samples"]
            output.append(ds.T.predicted_level(net, draws, weighting="A") + 118)
    return np.stack(output, 1)


def pe_replay():
    """Rebuild the exact three inference tensors without storing the raw waveform cache."""
    from inputs import common, ds

    rows = []
    sides = ("front", "rear")
    for _, g in policy().groupby("recording_id"):
        g = g.sort_values("pair_index")
        features = [
            g[[side + "_" + f for f in common.FEATURES]].to_numpy(np.float32) for side in sides
        ]
        legs = [g[side + "_foot"].map(ds.P.LEGS.index) for side in sides]
        offsets = g[[side + "_touchdown_offset_ms" for side in sides]].to_numpy(np.float32)
        estimates = pe_estimates(dict(feats=np.stack(features, 1), legs=np.stack(legs, 1), td=offsets / 1000))
        h = ensemble(g[KEYS], "PE", estimates, range(3))
        h["reference_delta_db"] = h.predicted_dba - g.predicted_dba
        assert h.reference_delta_db.abs().max() < 1e-4
        rows.append(h)
    return pd.concat(rows, ignore_index=True)
