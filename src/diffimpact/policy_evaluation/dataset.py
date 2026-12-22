"""Build recording-level splits and materialize identical real-state pair extraction for both policies."""

import subprocess
from types import SimpleNamespace

import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import FEATURES, OFFSET, ROOT, SEED, digest, motion, write_json
import extract_touchdowns as E
import make_pairs as P
import train_diffimpact as T
import extract_motor_noise as motor
from db_preprocessing.scripts.leg_odometry import estimate_leg_odometry


def restore_1118(out):
    """Materialize the six Git-backed recordings for stages that require raw traces."""
    restored = out / "cache/raw_1118"
    restored.mkdir(parents=True, exist_ok=True)
    rev = "e26423f"
    names = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "ls-tree",
                "-r",
                "--name-only",
                rev,
                "--",
                "src/sim_to_real_data/real_sim",
            ]
        )
        .decode()
        .splitlines()
    )
    for name in names:
        if name.endswith(".npz"):
            target = restored / Path(name).name
            if not target.exists():
                target.write_bytes(
                    subprocess.check_output(["git", "-C", str(ROOT), "show", rev + ":" + name])
                )
    return restored


def source_files(out):
    root = ROOT / "src/sim_to_real_data"
    restored = restore_1118(out)
    for folder in [restored, *sorted(p for p in root.iterdir() if p.is_dir())]:
        sims = {E.trial_key(p): p for p in folder.glob("*_sim.npz")}
        for path in sorted(folder.glob("*.npz")):
            if not path.stem.endswith("_sim"):
                yield "RL", folder.name, path, sims.get(E.trial_key(path))
    base = ROOT / "src/db_preprocessing/dataset/1104"
    for split in ("train", "test"):
        for path in sorted((base / split).glob("*.npz")):
            yield "Controller", "1104_" + split, path, None


def calibration_chunks(d):
    seg, t0 = motor.classify(d)
    fs = int(d["fs"])
    start = float(d["audio_t0"]) - t0
    step = float(d["audio_slope"])
    clips, states = [], []
    for r in seg.itertuples():
        if r.state not in ("stand", "motor_off") or r.duration_s < motor.MIN_RUN:
            continue
        left = max(r.t_start + motor.TRIM, start)
        right = min(r.t_end - motor.TRIM, start + step * len(d["audio"]))
        for t in np.arange(left, right - motor.CHUNK + 1e-8, motor.CHUNK):
            i = int(round((t - start) / step))
            clip = d["audio"][i : i + int(motor.CHUNK * fs)]
            if len(clip) == int(motor.CHUNK * fs):
                clips.append(clip)
                states.append(r.state)
    levels = np.array([motor.dbfs(c) for c in clips])
    states = np.asarray(states)
    flags = np.array(
        [v > np.median(levels[states == s]) + motor.OUTLIER_DB for v, s in zip(levels, states)]
    )
    return [c for c, bad in zip(clips, flags) if not bad]


def assign_split(df):
    rl = df[df.policy == "RL"]
    groups = list(rl.groupby("motion"))
    desired = 0.2 * np.array([len(g) for _, g in groups])
    quotas = np.floor(desired).astype(int)
    for i in np.argsort(-(desired - quotas), kind="stable")[: round(0.2 * len(rl)) - sum(quotas)]:
        quotas[i] += 1
    rng = np.random.default_rng(SEED)
    df["split"] = np.where(df.policy == "RL", "train", "controller_test")
    for (_, g), q in zip(groups, quotas):
        if q:
            ordered = g.assign(tie=rng.random(len(g))).sort_values(["command_speed", "cmd_wz", "tie"])
            for block in np.array_split(ordered.index.to_numpy(), q):
                df.loc[rng.choice(block), "split"] = "rl_test"
    return df


def speed_observations(d, times):
    # A common body-frame estimate for speed matching even when SportModeState is disabled.
    grid = np.arange(d["t"][0], d["t"][-1], 0.02)
    ids = d["t"].searchsorted(grid, side="right") - 1
    rows = {k: d[k][ids] for k in ("ls_tick", "ls_q", "ls_dq", "ls_ff", "ls_gyro")}
    od = estimate_leg_odometry(dict(rows, policy_t=grid, sequence=np.arange(len(grid))))
    speed = np.hypot(od["leg_odom_vx"], od["leg_odom_vy"])
    values = []
    for t in times:
        w = speed[(grid >= t - 0.1) & (grid <= t + 0.1) & np.isfinite(speed)]
        values.append(np.median(w) if len(w) >= 3 else np.nan)
    direct = np.full(len(times), np.nan)
    if len(d.get("sp_t", [])):
        recorded = d["sp_t"]
        right = np.clip(recorded.searchsorted(times), 0, len(recorded) - 1)
        left = np.maximum(right - 1, 0)
        j = np.where(np.abs(recorded[right] - times) < np.abs(recorded[left] - times), right, left)
        close = np.abs(recorded[j] - times) <= 0.05
        direct[close] = np.linalg.norm(d["sp_vel"][j[close], :2], axis=1)
    return values, direct


def prepare(out):
    cache = out / "cache"
    ds = out / "dataset"
    cache.mkdir(parents=True, exist_ok=True)
    ds.mkdir(exist_ok=True)
    kin = E.Go2Kinematics()
    manifest = []
    excluded = []
    events = []
    seen_audio = {}
    seen_sensor = {}
    for policy, folder, path, sim in source_files(out):
        trial = E.trial_key(path)
        rid = folder + "/" + trial
        info = dict(
            recording_id=rid,
            policy=policy,
            source=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            raw_sha256=digest(path.read_bytes()),
        )

        def exclude(reason):
            excluded.append(dict(**info, reason=reason))

        d = E.load(path, "real")
        if d is None or not len(d.get("audio", [])):
            exclude("No synchronized real LowState or PCM recording")
            continue
        meta = json.loads(str(d["meta"]))
        audio_hash = digest(d["audio"].tobytes())
        sensor_hash = digest(d["ls_q"].tobytes())
        info.update(audio_sha256=audio_hash, sensor_sha256=sensor_hash, duration_s=float(np.ptp(d["t"])))
        if audio_hash in seen_audio or sensor_hash in seen_sensor:
            exclude(
                "Duplicate PCM or joint trace of "
                + str(seen_audio.get(audio_hash, seen_sensor.get(sensor_hash)))
            )
            continue
        if folder == "raw_1118" and trial == "NORMAL_07":
            exclude("Stationary reference; no walking command")
            continue
        if policy == "RL" and not (
            folder in ("real_sim_straight", "real_sim_rotation", "raw_1118")
            or (folder == "real_sim_1126" and trial.startswith(("STRAIGHT_", "LATERAL_")))
            or (folder == "real_sim_1127" and trial.startswith("baseline_"))
        ):
            if folder in ("real_sim_No_mic", "real_sim_noMik"):
                reason = "Acquisition without cohort UMIK microphone"
            elif trial.lower().startswith(("model_qpace", "qpace")):
                reason = "Different walking policy: QPace"
            elif trial.lower().startswith("quiet"):
                reason = "Different walking policy: QuietPaw"
            elif trial.startswith(("OFF_", "STOP_")):
                reason = "Stationary motor-off or stop reference"
            else:
                reason = "Walking policy or acquisition protocol not established as Baseline cohort"
            exclude(reason)
            continue
        if policy == "Controller":
            assert meta["move"] and "move_start" in d["ev_label"] and 1008 in d["ev_api"]
        assert int(d["fs"]) == 48000
        seen_audio[audio_hash] = rid
        seen_sensor[sensor_hash] = rid
        if policy == "RL" and len(d.get("cmd_vel", [])):
            ct, cv = d["cmd_t"], d["cmd_vel"]
        elif sim:
            with np.load(sim, allow_pickle=False) as z:
                ct, cv = z["ls_t"], z["sim_command"]
        else:
            start, stop = E.moving_window(d)
            ct = np.array([d["t"][0], start - 0.0001, start, stop, stop + 0.0001, d["t"][-1]])
            assert np.all(np.diff(ct) >= 0)
            cv = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    E.command_of_meta(d),
                    E.command_of_meta(d),
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            )
        moving = np.max(np.abs(cv), axis=1) >= 0.02
        if not moving.any():
            exclude("No walking command")
            continue
        command = np.median(cv[moving], axis=0)
        active_commands = cv[moving]
        directions = {motion(c) for c in np.unique(np.round(active_commands, 2), axis=0)} - {
            "Stationary"
        }
        rec_motion = "Mixed" if len(directions) > 1 else next(iter(directions), motion(command))
        info.update(
            motion=rec_motion,
            cmd_vx=command[0],
            cmd_vy=command[1],
            cmd_wz=command[2],
            command_speed=np.median(np.linalg.norm(active_commands[:, :2], axis=1)),
            command_source=(
                "metadata Move"
                if policy == "Controller"
                else (
                    "recorded policy command"
                    if len(d.get("cmd_vel", []))
                    else "synchronized simulator command"
                )
            ),
        )
        state = E.downsample_hold(d, 200)
        tab, air, pos, vel, grf = E.detect(state, "real", kin)
        if tab is None:
            exclude("No detected touchdown")
            continue
        tab = E.group(tab)
        for k, name in enumerate(("vx", "vy", "wz")):
            tab[f"cmd_{name}"] = command[k]
            tab[f"cmd_{name}_at_td"] = np.interp(tab.t_abs, ct, cv[:, k], left=np.nan, right=np.nan)
        windows, kept = E.build_windows(state, tab, "real", pos, vel, grf, 0.02, 0.08, 0.0, air)
        tab["in_impacts_npz"] = tab.group.isin(kept)
        tab["dataset"] = folder
        tab["trial"] = trial
        tab["walk"] = rec_motion
        tab["t_rel"] = tab.t_abs - d["t"][0]
        table, _ = P.pair_table(tab)
        if table.empty:
            exclude("No diagonal pairs")
            continue
        for w in windows:
            w.update(
                dataset=folder,
                trial=trial,
                walk=rec_motion,
                t0_rel=w["t0_abs"] - d["t"][0],
                cmd=command,
                cmd_at_td=tab.loc[
                    tab.group == w["group"], ["cmd_vx_at_td", "cmd_vy_at_td", "cmd_wz_at_td"]
                ]
                .mean()
                .to_numpy(),
            )
        table = table[table.in_impacts_npz].copy()
        if table.empty:
            exclude("No pair with complete state/audio window")
            continue
        arrays = E.stack_groups(windows)
        arrays["fs"] = np.int64(48000)
        arrays["t_rel_ms"] = np.arange(-20, 80, dtype=np.float32)
        pairs, keep = P.pair_arrays(arrays, table)
        assert len(keep) == len(table)
        path_npz = cache / (folder + "__" + trial + ".npz")
        np.savez_compressed(path_npz, **pairs)
        raw = T.load_pairs(path_npz, features=FEATURES)
        measured = T.level_window(raw["audio"], SimpleNamespace(fs=48000, pre=0.02)) + OFFSET
        actual, direct = speed_observations(d, pairs["t0_abs"])
        cmds = np.where(np.isfinite(pairs["cmd_at_td"]), pairs["cmd_at_td"], pairs["cmd"])
        evt = pd.DataFrame(
            dict(
                recording_id=rid,
                policy=policy,
                motion=rec_motion,
                pair_index=np.arange(len(keep)),
                touchdown_timestamp_s=pairs["t0_abs"],
                time_s=pairs["t0_rel"],
                foot_identity=pairs["diagonal"],
                lead=pairs["lead"],
                relative_timing_ms=pairs["td_offset_ms"][:, 1] - pairs["td_offset_ms"][:, 0],
                cmd_vx=cmds[:, 0],
                cmd_vy=cmds[:, 1],
                cmd_wz=cmds[:, 2],
                command_speed=np.hypot(cmds[:, 0], cmds[:, 1]),
                actual_speed_mps=actual,
                recorded_body_speed_mps=direct,
                measured_dba=measured,
            )
        )
        for j, side in enumerate(("front", "rear")):
            evt[side + "_foot"] = pairs["pair_legs"][:, j]
            evt[side + "_touchdown_offset_ms"] = pairs["td_offset_ms"][:, j]
            for k, feat in enumerate(FEATURES):
                evt[side + "_" + feat] = raw["feats"][:, j, k]
            evt[side + "_touchdown_speed_mps"] = np.maximum(
                -(evt[side + "_foot_vz_pre"] + evt[side + "_body_vz_pre"]), 0.001
            )
        evt["touchdown_speed_mps"] = (evt.front_touchdown_speed_mps + evt.rear_touchdown_speed_mps) / 2
        events.append(evt)
        info.update(
            n_pairs=len(evt),
            pair_cache=path_npz.name,
            mean_actual_speed_mps=evt.actual_speed_mps.mean(),
            mean_recorded_body_speed_mps=evt.recorded_body_speed_mps.mean(),
        )
        manifest.append(info)
    df = assign_split(pd.DataFrame(manifest))
    assert df.recording_id.is_unique and df.audio_sha256.is_unique and df.sensor_sha256.is_unique
    all_events = pd.concat(events, ignore_index=True).merge(
        df[["recording_id", "split"]], validate="many_to_one"
    )
    all_events.to_csv(cache / "events.csv", index=False)
    df.to_csv(ds / "dataset_split.csv", index=False)
    write_json(
        ds / "dataset_split.json", dict(seed=SEED, recordings=json.loads(df.to_json(orient="records")))
    )
    stats = all_events.groupby("recording_id")[
        ["touchdown_speed_mps", "relative_timing_ms", "actual_speed_mps", "measured_dba"]
    ].describe()
    stats.columns = ["_".join(k) for k in stats]
    df.join(stats, on="recording_id").to_csv(ds / "dataset_summary.csv", index=False)
    summaries = []
    for group, recordings in df.groupby("split"):
        subset = all_events[all_events.split == group]
        row = dict(
            split=group,
            policy=recordings.policy.iloc[0],
            n_recordings=len(recordings),
            n_pairs=len(subset),
            duration_s=recordings.duration_s.sum(),
            motions=", ".join(sorted(recordings.motion.unique())),
        )
        for column in (
            "actual_speed_mps",
            "recorded_body_speed_mps",
            "command_speed",
            "cmd_wz",
            "touchdown_speed_mps",
            "relative_timing_ms",
            "measured_dba",
        ):
            for stat, value in subset[column].describe().items():
                row[f"{column}_{stat}"] = value
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(ds / "partition_summary.csv", index=False)
    for wav in sorted((ROOT / "src/db_preprocessing/dataset/1104").glob("*/*.wav")):
        if not wav.with_suffix(".npz").exists():
            excluded.append(
                dict(
                    recording_id=wav.parent.name + "/" + wav.stem,
                    policy="Controller",
                    source=str(wav.relative_to(ROOT)),
                    reason="Audio-only file, no paired robot states",
                )
            )
    pd.DataFrame(excluded).to_csv(ds / "excluded_recordings.csv", index=False)
    print(
        df.groupby(["policy", "split"]).agg(
            recordings=("recording_id", "size"), pairs=("n_pairs", "sum")
        ),
        flush=True,
    )
