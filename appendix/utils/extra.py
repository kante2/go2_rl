"""Adapt policy_evaluation.dataset.prepare to an explicit external roster, without changing its split."""

from utils.source import *
from tempfile import TemporaryDirectory


def extract_one(path, kin, tmp):
    from inputs import ds, common, LOC, sync_audio
    from ablation import additions
    from extract import pcm

    z = ds.E.load(path, "real")
    assert int(z["fs"]) == 48000 and len(z["audio"]) and float(z["audio_slope"]) > 0
    t, ct = z["t"], z["lc_t"]
    assert np.all(np.diff(t) > 0) and np.all(np.diff(ct) >= 0)
    cv = z["cmd_vel"]
    cmd = np.median(cv[np.max(abs(cv), axis=1) >= 0.02], axis=0)
    motion = common.motion(cmd)
    trial = ds.E.trial_key(path)
    rid = path.parent.name + "/" + trial
    family = (
        "Baseline"
        if trial.startswith("baseline")
        else "QuietPaw" if trial.startswith("quiet") else "QPace"
    )
    state = ds.E.downsample_hold(z, 200)
    tab, air, pos, vel, grf = ds.E.detect(state, "real", kin)
    info = dict(
        recording_id=rid,
        policy=family,
        motion=motion,
        source=str(path.relative_to(ROOT)),
        sha256=sha(path),
        audio_sha256=common.digest(z["audio"].tobytes()),
        sensor_sha256=common.digest(z["ls_q"].tobytes()),
        cmd_vx=cmd[0],
        cmd_vy=cmd[1],
        cmd_wz=cmd[2],
        n=0,
        max_gap_ms=np.diff(t).max() * 1000,
        clipped=int((abs(z["audio"].astype(float)) >= 32767).sum()),
        device=json.loads(str(z["meta"]))["device"],
    )
    if tab is None:
        return info, None
    tab = ds.E.group(tab)
    cols = []
    for k, name in enumerate(["vx", "vy", "wz"]):
        col = f"cmd_{name}"
        tab[col] = cmd[k]
        cols.append(col + "_at_td")
        tab[cols[-1]] = np.interp(tab.t_abs, z["cmd_t"], cv[:, k], left=np.nan, right=np.nan)
    windows, kept = ds.E.build_windows(state, tab, "real", pos, vel, grf, 0.02, 0.08, 0.0, air)
    tab = tab.assign(
        in_impacts_npz=tab.group.isin(kept),
        dataset=path.parent.name,
        trial=trial,
        walk=motion,
        t_rel=tab.t_abs - t[0],
    )
    table, _ = ds.P.pair_table(tab)
    if table.empty or not table.in_impacts_npz.any():
        return info, None
    for w in windows:
        w.update(
            dataset=path.parent.name,
            trial=trial,
            walk=motion,
            t0_rel=w["t0_abs"] - t[0],
            cmd=cmd,
            cmd_at_td=tab.loc[tab.group == w["group"], cols].mean().to_numpy(),
        )
    arr = ds.E.stack_groups(windows)
    arr.update(fs=np.int64(48000), t_rel_ms=np.arange(-20, 80, dtype=np.float32))
    pairs, keep = ds.P.pair_arrays(arr, table[table.in_impacts_npz].copy())
    cache = tmp / (trial + ".npz")
    np.savez(cache, **pairs)
    raw = ds.T.load_pairs(cache, features=common.FEATURES)
    gt = ds.T.level_window(raw["audio"], LOC) + 118
    ts = pairs["t0_abs"]
    actual, _ = ds.speed_observations(z, ts)
    cmds = np.where(np.isfinite(pairs["cmd_at_td"]), pairs["cmd_at_td"], pairs["cmd"])
    g = pd.DataFrame(
        dict(
            event_id=[f"{rid}#{j}" for j in range(len(ts))],
            recording_id=rid,
            policy=family,
            motion=motion,
            time_s=pairs["t0_rel"],
            touchdown_timestamp_s=ts,
            foot_identity=pairs["diagonal"],
            measured_dba=gt,
            command_speed=np.hypot(cmds[:, 0], cmds[:, 1]),
            cmd_wz=cmds[:, 2],
            cmd=np.hypot(*cmd[:2]),
            actual_speed_mps=actual,
            relative_timing_ms=np.diff(pairs["td_offset_ms"], axis=1).ravel(),
        )
    )
    for j, side in enumerate(["front", "rear"]):
        g[side + "_id"] = [["FR", "FL", "RR", "RL"].index(l) for l in pairs["pair_legs"][:, j]]
        g[side + "_touchdown_offset_ms"] = pairs["td_offset_ms"][:, j]
        for k, f in enumerate(common.FEATURES):
            g[side + "_" + f] = raw["feats"][:, j, k]
        g[side + "_touchdown_speed_mps"] = np.maximum(
            -(g[side + "_foot_vz_pre"] + g[side + "_body_vz_pre"]), 0.001
        )
    g["touchdown_speed_mps"] = (g.front_touchdown_speed_mps + g.rear_touchdown_speed_mps) / 2
    g["diag_fr"] = (g.foot_identity == "FR+RL").astype(float)
    g = g.merge(additions(z, g, kin), on="event_id", validate="1:1")
    # Same 25–45 ms held LowState and LowCmd samples as cohort7.extract.
    grid = np.arange(t[0], t[-1], 0.005)
    tt = grid[np.rint((ts - t[0]) * 200).astype(int)[:, None] + np.arange(5, 10)]
    a, b = [np.searchsorted(u, tt, side="right") - 1 for u in (t, ct)]
    assert min(a.min(), b.min()) >= 0 and tt.max() <= min(t[-1], ct[-1])
    tau = z["ls_tau"].astype(float)[a]
    power = np.abs(tau * z["ls_dq"].astype(float)[a]).reshape(len(g), 5, 4, 3).sum((1, 3)) * 0.005
    j = np.arange(len(g))
    g["rear_share"] = power[j, g.rear_id] / (power[j, g.front_id] + power[j, g.rear_id])
    g["rear_hip_jump"] = abs(
        np.diff(z["ls_tau"][a, 3 * g.rear_id.values[:, None]].astype(float), axis=1)
    ).max(1)
    g["tracking_rms"] = np.sqrt(((z["lc_q"][b].astype(float) - z["ls_q"][a]) ** 2).mean((1, 2)))
    g["sample_age_ms"] = np.maximum((tt - t[a]).max(1), (tt - ct[b]).max(1)) * 1000
    pcm(z, g)  # independently verifies the audio clock, window and A-weighted level
    offset, _, rise = sync_audio.onset(*sync_audio.trial_envelopes(path, ts))
    info.update(
        n=len(g), onset_ms=offset * 1000, rise_db=rise, stale_gt10ms=int((g.sample_age_ms > 10).sum())
    )
    if family != "Baseline":
        levels = pe_estimates(raw)
        for j in range(3):
            g[f"pe_seed{j}"] = levels[:, j]
    return info, g


def extra():
    import inputs
    from verify8 import F

    m, _, model = frozen()
    root = ROOT / "src/sim_to_real_data"
    paths = sorted((root / "real_sim_1127").glob("[bq]*[0-9].npz")) + sorted(
        (root / "real_sim").glob("model_qpace*[0-9].npz")
    )
    kin = inputs.ds.E.Go2Kinematics()
    with TemporaryDirectory(dir=A) as tmp:
        info, frames = zip(*(extract_one(p, kin, Path(tmp)) for p in paths))
    audit = pd.DataFrame(info)
    manifest = pd.read_csv(V2 / "manifest.csv")
    assert audit.sha256.is_unique and set(audit.sha256).isdisjoint(manifest.sha256)
    pe = pd.read_csv(E / "dataset/dataset_split.csv")
    for key in ("audio_sha256", "sensor_sha256"):
        assert audit[key].is_unique and set(audit[key]).isdisjoint(
            pe.loc[~pe.recording_id.str.contains("baseline_"), key]
        )
    d = pd.concat(frames, ignore_index=True)
    base = d[d.policy == "Baseline"]
    check = pd.read_csv(E / "cache/events.csv").query("recording_id==@base.recording_id.iloc[0]")
    np.testing.assert_allclose(
        base[["measured_dba", "touchdown_speed_mps"]],
        check[["measured_dba", "touchdown_speed_mps"]],
        rtol=0,
        atol=1e-6,
    )
    d["background_energy"] = meta(V1 / "preprocessing_config.json")["background_energy"]
    a, levels = predict(d, model)
    allowed = d[~d.recording_id.isin(pe.query("split=='train'").recording_id)]
    assert "Baseline" not in set(allowed.policy)
    test = ensemble(
        allowed[
            [
                "event_id",
                "recording_id",
                "policy",
                "motion",
                "time_s",
                "touchdown_timestamp_s",
                "foot_identity",
                "actual_speed_mps",
                "command_speed",
                "touchdown_speed_mps",
                "measured_dba",
            ]
        ],
        "PE",
        allowed[["pe_seed0", "pe_seed1", "pe_seed2"]].values,
        range(3),
    )
    return audit, pd.concat([ensemble(a, "M0", levels, range(3)), m12(a)], ignore_index=True), test
