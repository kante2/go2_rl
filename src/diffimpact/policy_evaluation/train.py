"""Fit DiffImpact on the RL training partition only. No test or validation input in the optimizer."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
import torch
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import FEATURES, MODEL, OFFSET, OUT, ROOT, SEED, digest, write_json
import train_diffimpact as T
from diffimpact_model import DiffImpact
from dataset import calibration_chunks, restore_1118


def training_inputs(out):
    roster = pd.read_csv(out / "dataset/dataset_split.csv")
    roster = roster[roster.split == "train"]
    assert (roster.policy == "RL").all()
    datasets = [T.load_pairs(out / "cache" / f, features=list(FEATURES)) for f in roster.pair_cache]
    train = {
        k: (np.concatenate([d[k] for d in datasets]) if isinstance(v, np.ndarray) else v)
        for k, v in datasets[0].items()
    }
    return roster, train


def make_background(out, roster):
    restore_1118(out)
    clips = []
    sources = {}
    for r in roster.itertuples():
        with np.load(ROOT / r.source) as z:
            d = {
                k: z[k]
                for k in ["fs", "ls_t", "lc_t", "ls_tau", "ls_dq", "audio_t0", "audio_slope", "audio"]
            }
        accepted = calibration_chunks(d)
        clips.extend(accepted)
        sources[r.recording_id] = len(accepted)
    if not clips:
        raise ValueError("No stationary PCM blocks within RL training recordings")
    np.savez_compressed(
        out / "training" / "background.npz", audio=np.stack(clips), outlier=np.zeros(len(clips), bool)
    )
    return sources


def fit(out, seed, config):
    roster, data = training_inputs(out)
    assert roster.recording_id.tolist() == config["fit_recordings"]
    torch.manual_seed(seed)
    dev = config["device"]
    x = data["feats"]
    mu = x.reshape(-1, len(FEATURES)).mean(0)
    sd = x.reshape(-1, len(FEATURES)).std(0) + 1e-6
    mu[-1] = 0.0
    sd[-1] = 1.0
    data["feats"] = ((x - mu) / sd).astype(np.float32)
    assert np.isfinite(data["feats"]).all()
    ids = [FEATURES.index(f) for f in ("foot_vz_pre", "body_vz_pre")]
    cfg = dict(
        fs=data["fs"],
        n_samples=data["audio"].shape[1],
        pre=data["pre"],
        n_modes=64,
        n_free=len(x),
        n_feat=len(FEATURES),
        fft_sizes=(128, 256, 512, 1024),
        amp_mode="phys",
        phys_idx=ids,
        phys_mu=tuple(map(float, mu[ids])),
        phys_sd=tuple(map(float, sd[ids])),
        phys_fix=(1.0, 0.2),
    )
    net = DiffImpact(seed=seed, **cfg).to(dev)
    psd, _ = T.measured_noise(data["audio"], data["pre"], data["fs"], out / "training/background.npz")
    T.init_noise(net, data["audio"], dev, psd)
    batch = T.to_dev(data, dev)
    n = min(len(x), 64)
    T.calibrate(net, {k: batch[k][:n] for k in ("td", "legs", "audio")}, idx=torch.arange(n, device=dev))
    hist = T.run_stage(net, data, dev, "free", config["steps_free"], 48, 0.01, log_every=50)
    with torch.no_grad():
        lv = torch.log(net.contact_speed(batch["feats"]) / net.v_ref)
        for i in range(4):
            mask = batch["legs"] == i
            net.feat_b[i] = net.free_log_amp[mask].mean(0) - lv[mask].mean()
            net.phys_logA0[i] = net.feat_b[i, 0] - 1.5
    hist += T.run_stage(net, data, dev, "feat", config["steps_feat"], 48, 0.003, log_every=50)
    calibration = T.calibrate_level(net, data, dev)
    dest = out / "training/checkpoints" / f"seed{seed}.pt"
    tmp = dest.with_suffix(".tmp")
    torch.save(
        dict(
            config=cfg,
            state=net.state_dict(),
            features=list(FEATURES),
            feat_mu=mu,
            feat_sd=sd,
            level_calibration=calibration,
            seed=seed,
            fit_config_sha256=digest((out / "training/training_config.json").read_bytes()),
        ),
        tmp,
    )
    pd.DataFrame(hist).assign(seed=seed).to_csv(dest.with_suffix(".csv"), index=False)
    tmp.replace(dest)


def train_all(out, steps_free=3000, steps_feat=2000, jobs=1):
    folder = out / "training"
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    roster, _ = training_inputs(out)
    config_file = folder / "training_config.json"
    config = dict(
        seeds=[0, 1, 2],
        steps_free=steps_free,
        steps_feat=steps_feat,
        batch_size=48,
        device="cuda" if torch.cuda.is_available() else "cpu",
        lr_free=0.01,
        lr_feature=0.003,
        optimizer="Adam / OneCycleLR; fixed endpoint, no hyperparameter search",
        fit_recordings=roster.recording_id.tolist(),
        fit_hashes=roster.raw_sha256.tolist(),
        model_code_sha256=digest((MODEL / "diffimpact_model.py").read_bytes()),
        trainer_sha256=digest((MODEL / "train_diffimpact.py").read_bytes()),
        normalization="RL train only; per-feature population SD + 1e-6; is_second identity",
        ensemble="Mean linear acoustic power across 3 calibrated seeds; background included",
        split_seed=SEED,
        offset_db=OFFSET,
    )
    if config_file.exists():
        prev = json.loads(config_file.read_text())
        if any(prev[k] != v for k, v in config.items()):
            raise ValueError("Existing fit differs. Use a fresh --out directory.")
    else:
        config["stationary_training_blocks"] = make_background(out, roster)
        write_json(config_file, config)

    def launch(seed):
        path = folder / "checkpoints" / f"seed{seed}.pt"
        if path.exists():
            c = torch.load(path, map_location="cpu", weights_only=False)
            if c["fit_config_sha256"] != digest(config_file.read_bytes()):
                raise ValueError(f"Stale {path}")
            return
        with (folder / f"seed{seed}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-u", __file__, "--out", str(out), "--seed", str(seed)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(launch, config["seeds"]))
    calibration = []
    for seed in config["seeds"]:
        checkpoint = torch.load(
            folder / "checkpoints" / f"seed{seed}.pt", map_location="cpu", weights_only=False
        )
        calibration.append(dict(seed=seed, **checkpoint["level_calibration"]))
    pd.DataFrame(calibration).to_csv(folder / "seed_calibration.csv", index=False)
    pd.concat([pd.read_csv(folder / "checkpoints" / f"seed{s}.csv") for s in config["seeds"]]).to_csv(
        folder / "training_history.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.seed is None:
        train_all(a.out, jobs=a.jobs)
    else:
        fit(a.out, a.seed, json.loads((a.out / "training/training_config.json").read_text()))
