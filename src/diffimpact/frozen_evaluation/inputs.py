"""Re-extract from real PCM/LowState. All intermediate archives are temporary."""

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q = ROOT / "src/locomotion_rl/go2_qpace/step_02_learning"
sys.path[:0] = [str(HERE.parent / "policy_evaluation"), str(HERE.parent), str(Q)]
import common
import dataset as ds
import audit
import sync_audio
import diffimpact_model as dm
from noise_model import DiffImpactNoiseModel, DiffImpactStepNoise, DEFAULT_TABLE

P = json.loads((HERE / "protocol.json").read_text())
OLD = common.OUT
REF = HERE.parent / "runs/compare/figures/pred_vs_real_v1126/pred_vs_real_metrics.csv"
POLICY = ROOT / "src/go2_autonomous_driving/model_pt/model_qpace_7500.pt"
RID = "recording_id"
F, R, T, V, M = [
    "front_touchdown_speed_mps",
    "rear_touchdown_speed_mps",
    "relative_timing_ms",
    "actual_speed_mps",
    "touchdown_speed_mps",
]
X = [F, R, T]
LOC = SimpleNamespace(fs=48000, pre=0.02)
sha = lambda p: common.digest(p.read_bytes())


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def reference():
    ref = pd.read_csv(REF).iloc[3:].copy()
    ref[["original", RID]] = ref.scope.str.split(":", n=1, expand=True)
    return ref.set_index(RID)


def checkpoint(out):
    cfg = torch.load(POLICY, map_location="cpu", weights_only=True)["infos"]["go2_qpace"]
    model = DiffImpactNoiseModel(DEFAULT_TABLE, "cpu")
    assert list(common.FEATURES) == model.features and model.n_models == 3
    assert (
        sha(DEFAULT_TABLE)
        == P["table_sha256"]
        == sha(ROOT / "src/locomotion_rl/go2_noise_aware/noise_model/diffimpact_ensemble.pt")
    )
    assert list(model.meta["window_s"]) == [0, 0.08] and model.meta["weighting"] == "A"
    data = dict(
        git=git("rev-parse", "HEAD").decode().strip(),
        policy=str(POLICY.relative_to(ROOT)),
        policy_sha256=sha(POLICY),
        policy_settings=cfg,
        model=str(DEFAULT_TABLE.relative_to(ROOT)),
        model_sha256=sha(DEFAULT_TABLE),
        features=model.features,
        meta=model.meta,
        db_ref=model.db_ref,
        reference_sha256=sha(REF),
        seed_waveform_checkpoints="not located",
        model_parameters={
            k: getattr(model, k).tolist()
            for k in ["log_m", "tau_raw", "logA0", "alpha", "beta", "mu", "sd", "lo", "hi"]
        },
    )
    common.write_json(out / "checkpoint_manifest.json", data)
    shutil.copyfile(HERE / "protocol.json", out / "evaluation_config.json")
    return model, cfg


def background(tmp, waves, out):
    # Reconstruct the documented stationary references. No evaluation audio.
    base = ROOT / "src/sim_to_real_data/real_sim_1126"
    paths = [
        next((tmp / "cache/raw_1118").glob("NORMAL_07_*[0-9].npz")),
        next(base.glob("STOP_*[0-9].npz")),
        next(base.glob("OFF_*[0-9].npz")),
    ]
    chunks = []
    sources = {}
    for path in paths:
        if path.name.startswith("OFF_"):
            # Powered-off recording has no LowState. Use its fixed motor-off label.
            with np.load(path) as z:
                a = z["audio"]
                fs = int(z["fs"])
            trim = int(ds.motor.TRIM * fs)
            n = int(ds.motor.CHUNK * fs)
            clips = a[trim : len(a) - trim]
            clips = clips[: len(clips) // n * n].reshape(-1, n)
            levels = np.array([ds.motor.dbfs(c) for c in clips])
            blocks = clips[levels <= np.median(levels) + ds.motor.OUTLIER_DB]
        else:
            blocks = ds.calibration_chunks(ds.E.load(path, "real"))
        assert len(blocks), path
        sources[path.name] = dict(n=len(blocks), sha256=sha(path))
        chunks.extend(blocks)
    np.savez(tmp / "motor.npz", audio=np.stack(chunks), outlier=np.zeros(len(chunks), bool))
    logpsd, info = ds.T.measured_noise(np.concatenate(waves), 0.02, 48000, tmp / "motor.npz")
    # Exactly the background_energy interpolation and weights without initializing a model.
    b = 2401
    power = np.exp(np.interp(np.linspace(0, len(logpsd) - 1, b), np.arange(len(logpsd)), logpsd))
    a = dm.a_weight_power(np.linspace(0, 24000, b))
    e = float(np.mean(power * a))
    pd.DataFrame(dict(hz=np.linspace(0, 24000, b), power=power, a_weight=a)).to_csv(
        out / "reconstructed_background_psd.csv", index=False
    )
    common.write_json(
        out / "preprocessing_config.json",
        dict(
            sources=sources,
            info=info,
            reconstruction="documented sources, per-record stationary segmentation; original merged chunks unavailable",
            background_energy=e,
            background_dba=118 + 10 * np.log10(e),
            fs=48000,
            clip_s=[-0.02, 0.08],
            measurement_s=[0, 0.08],
            pre_s=[-0.02, -0.005],
            offset_db=118,
            lag_ms=0,
        ),
    )
    return e


def quality(row, ev, kin):
    path = ROOT / row.source
    raw = ds.E.load(path, "real")
    state = ds.E.downsample_hold(raw, 200)
    tab, air, *_ = ds.E.detect(state, "real", kin)
    tab = ds.E.group(tab)
    exc = []
    for key, g in tab.groupby("group"):
        reason = None
        if len(g) != 2:
            reason = "size" + str(len(g))
        elif not ds.P.diagonal_of(list(g.leg)):
            reason = "non_diagonal"
        elif np.min(abs(ev.touchdown_timestamp_s - g.t_abs.min())) > 1e-6:
            reason = "incomplete_window"
        if reason:
            exc.append(
                dict(
                    recording_id=row.recording_id,
                    group=key,
                    legs="+".join(g.leg),
                    timestamp_s=g.t_abs.min(),
                    reason=reason,
                    n_contacts=len(g),
                )
            )
    assert len(tab) == 2 * len(ev) + sum(r["n_contacts"] for r in exc)
    t, env = sync_audio.trial_envelopes(path, ev.touchdown_timestamp_s.to_numpy())
    lag, _, rise = sync_audio.onset(t, env)
    dt = np.diff(raw["t"])
    meta = json.loads(str(raw["meta"]))
    stats = dict(
        recording_id=row.recording_id,
        n_detected=len(tab),
        groups=tab.group.nunique(),
        rejected_groups=len(exc),
        fs=int(raw["fs"]),
        state_hz=len(dt) / dt.sum(),
        max_gap_ms=dt.max() * 1000,
        reversed_or_equal=int((dt <= 0).sum()),
        missing_values=sum(
            int((~np.isfinite(raw[k])).sum()) for k in ("ls_q", "ls_dq", "ls_ff", "ls_gyro")
        ),
        pcm_saturated=int((abs(raw["audio"].astype(float)) >= 32767).sum()),
        onset_ms=lag * 1000,
        rise_db=rise,
        audio_slope_ppm=(float(raw["audio_slope"]) * 48000 - 1) * 1e6,
        lag_applied_ms=0,
        metadata=json.dumps(
            {
                k: v
                for k, v in meta.items()
                if any(s in k.lower() for s in ("gain", "mic", "device", "date"))
            },
            ensure_ascii=False,
        ),
    )
    return stats, exc


def prepare(out):
    checkpoint(out)
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Use only acquisition / feature extraction code from the prior pipeline.
        # Its provisional split labels never enter our selection or background estimate.
        ds.prepare(tmp)
        audit.audit(tmp)
        d = tmp / "dataset"
        (out / "provenance.json").write_text(
            (d / "provenance.json")
            .read_text()
            .replace(str(tmp / "cache/raw_1118") + "/", "e26423f:src/sim_to_real_data/real_sim/")
        )
        m = pd.read_csv(d / "dataset_split.csv")
        m["recent_split"] = m.pop("split")
        mask = m.recording_id.str.startswith("real_sim_1127/")
        excl = pd.concat(
            [
                pd.read_csv(d / "excluded_recordings.csv"),
                m[mask].assign(reason="outside original cohort (11/27)"),
            ]
        )
        excl.source = excl.source.str.replace(
            str(tmp / "cache/raw_1118") + "/", "e26423f:src/sim_to_real_data/real_sim/", regex=False
        )
        excl.to_csv(out / "excluded_recordings.csv", index=False)
        m = m[~mask].copy()
        m[RID] = m[RID].str.replace("raw_1118/", "real_sim_1118/", regex=False)
        ref = reference()
        assert set(m[m.policy == "RL"][RID]) == set(ref.index)
        m = m.join(ref[["original", "n"]], on=RID)
        m["split"] = m.original.map({"val": "RL", "train": "Train"}).fillna("Controller")
        assert (m.n.isna() | (m.n == m.n_pairs)).all()
        ev = pd.read_csv(tmp / "cache/events.csv").drop(columns="split")
        ev[RID] = ev[RID].str.replace("raw_1118/", "real_sim_1118/", regex=False)
        ev = ev.merge(m[[RID, "split"]], on=RID, validate="many_to_one")
        frames = []
        waves = []
        diagnostics = []
        exc = []
        kin = ds.E.Go2Kinematics()
        for row in m.itertuples():
            g = ev.loc[ev[RID] == row.recording_id].copy()
            raw = ds.T.load_pairs(tmp / "cache" / row.pair_cache, features=common.FEATURES)
            if row.split == "Train":
                waves.append(raw["audio"])
            g["quietpaw"] = raw["qp"]
            g["pre_dba"] = 118 + ds.T.level_window(raw["audio"], LOC, window=(-0.02, -0.005))
            g["clipped_samples"] = (abs(raw["audio"] * 32768) >= 32767).sum(axis=1)
            assert np.allclose(g.measured_dba, 118 + ds.T.level_window(raw["audio"], LOC))
            for i, side in enumerate(("front", "rear")):
                g[side + "_id"] = raw["legs"][:, i]
                assert np.allclose(g[side + "_touchdown_offset_ms"] / 1000, raw["td"][:, i])
            stats, bad = quality(row, g, kin)
            diagnostics.append(stats)
            exc.extend(bad)
            frames.append(g)
        e = background(tmp, waves, out)
        m.source = m.source.str.replace(
            str(tmp / "cache/raw_1118") + "/", "e26423f:src/sim_to_real_data/real_sim/", regex=False
        )
        m.to_csv(out / "dataset_manifest.csv", index=False)
        common.write_json(out / "dataset_split.json", m.groupby("split")[RID].agg(list).to_dict())
        pd.DataFrame(exc, columns=[RID, "group", "legs", "timestamp_s", "reason", "n_contacts"]).to_csv(
            out / "excluded_events.csv", index=False
        )
        quality_df = pd.DataFrame(diagnostics)
        quality_df.to_csv(out / "synchronization_diagnostics.csv", index=False)
        ev = pd.concat(frames).merge(
            quality_df[[RID, "onset_ms", "max_gap_ms", "missing_values"]], on=RID
        )
        ev["event_id"] = ev[RID] + "#" + ev.pair_index.astype(str)
        ev["background_energy"] = e
        ev.to_csv(out / "event_inputs.csv", index=False)
        print(m.groupby("split").n_pairs.agg(["sum", "size"]), e, flush=True)
