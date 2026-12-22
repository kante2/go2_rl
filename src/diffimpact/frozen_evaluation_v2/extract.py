"""Read the frozen cohort, recheck predictions, and derive synchronized sensor and PCM diagnostics."""

from pathlib import Path
import hashlib, io, json, subprocess, sys, shutil
import pandas as pd
import numpy as np
from scipy.signal import stft
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
import torch
from dynamics import mass, LEGS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "src/locomotion_rl/go2_qpace/step_02_learning")]
import extract_touchdowns as E
from diffimpact_model import a_weight_power
from prediction_paths import RELEASE_IDS, VERSIONS
from noise_model import DiffImpactNoiseModel, DEFAULT_TABLE

P = json.loads((HERE / "protocol.json").read_text())
V1 = RELEASE_IDS[P["reference"]]
OUT = VERSIONS[2]
RID = "recording_id"
DIAG = "foot_identity"
ID = "event_id"
D1 = "FR+RL"
D2 = "FL+RR"
F, R, T, V = (
    "front_touchdown_speed_mps",
    "rear_touchdown_speed_mps",
    "relative_timing_ms",
    "actual_speed_mps",
)
CONTROL = [F, R, T, V]
KEYS = [ID, RID, "split", "cmd", DIAG]
WINDOWS = P["audio_ms"]
BANDS = P["bands_hz"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rawbytes(source):
    if source.startswith("e26423f:"):
        return subprocess.check_output(["git", "-C", str(ROOT), "show", source])
    return (ROOT / source).read_bytes()


def read(src):
    b = rawbytes(src)
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k.startswith(("ls_", "sim_", "sp_foot", "audio")) or k == "fs"}
    d["t"] = d["ls_t"].astype(float)
    return d, sha(b)


def write_json(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def db(x):
    return 118 + 10 * np.log10(np.maximum(x, 1e-20))


def rerun(d):
    model = DiffImpactNoiseModel(DEFAULT_TABLE, "cpu")
    assert (
        sha(DEFAULT_TABLE.read_bytes())
        == json.loads((V1 / "checkpoint_manifest.json").read_text())["model_sha256"]
    )
    sides = ["front", "rear"]
    x = np.stack([d[[side + "_" + f for f in model.features]].values for side in sides], 1)
    legs = d[["front_id", "rear_id"]].values.ravel()
    times = d[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].values.ravel() / 1000
    result = model.foot_energy(
        torch.tensor(x.reshape(-1, x.shape[-1])), torch.tensor(legs), torch.tensor(times)
    )
    predicted = db(result["energy"].numpy().astype(float).reshape(-1, 2).sum(1) + d.background_energy)
    assert np.max(abs(d.predicted_dba - predicted)) < 1e-5
    return float(np.max(abs(d.predicted_dba - predicted)))


def pcm(d, g):
    assert int(d["fs"]) == 48000
    t0 = g.touchdown_timestamp_s.to_numpy()
    start = np.rint((t0 - 0.02 - float(d["audio_t0"])) / float(d["audio_slope"])).astype(int)
    assert min(start) >= 0 and max(start) + 4800 <= len(d["audio"])
    x = d["audio"][start[:, None] + np.arange(4800)] / 32768.0
    weights = np.sqrt(a_weight_power(np.maximum(np.fft.rfftfreq(4800, 1 / 48000), 1)))
    x = np.fft.irfft(np.fft.rfft(x - x.mean(1, keepdims=True)) * weights)[:, 960:]
    sq = x * x
    a80 = sq.mean(1)
    assert np.max(abs(db(a80) - g.measured_dba)) < 1e-6
    features = {"pcm_recheck_dba": db(a80)}
    for l, r in WINDOWS:
        sub = sq[:, l * 48 : r * 48]
        features[f"L{l}_{r}"] = db(sub.mean(1))
        features[f"part{l}_{r}"] = sub.sum(1) / sq.sum(1)
    env = sq.reshape(len(x), 16, 240).mean(2)
    features["peak_bin_ms"] = 5 * env.argmax(1)
    features["peak25_35"] = (env.argmax(1) >= 5) & (env.argmax(1) < 7)
    for i in range(16):
        features[f"audio_{i*5}ms"] = db(env[:, i])
    # Parseval-normalized band energy with no taper. Retain exact energy closure.
    for l, r in [(0, 80), (0, 25), (25, 50), (50, 80)]:
        v = x[:, l * 48 : r * 48]
        n = v.shape[1]
        freq = np.fft.rfftfreq(n, 1 / 48000)
        power = abs(np.fft.rfft(v) / n) ** 2
        power[:, 1:-1] *= 2
        assert np.allclose(power.sum(1), np.mean(v * v, axis=1), rtol=1e-10, atol=1e-15)
        for low, high in zip(BANDS, BANDS[1:]):
            ix = (freq >= low - 1e-6) & ((freq < high - 1e-6) | (high == 24000))
            features[f"band_{l}_{r}_{low}"] = db(power[:, ix].sum(1))
        if l == 25:
            features["centroid_hz"] = power @ freq / power.sum(1)
            features["peak_hz"] = freq[power.argmax(1)]
    freq, t, z = stft(x, 48000, nperseg=480, noverlap=360, nfft=480, boundary=None, padded=False)
    spectra = []
    for diag in (D1, D2):
        keep = g[DIAG].values == diag
        if keep.any():
            spec = db((abs(z[keep]) ** 2).mean(0))
            spectra.append(
                pd.DataFrame(
                    {
                        RID: g[RID].iloc[0],
                        DIAG: diag,
                        "ms": np.tile(t * 1e3, len(freq)),
                        "hz": np.repeat(freq, len(t)),
                        "stft_db": spec.ravel(),
                    }
                )
            )
    return pd.DataFrame(features), pd.concat(spectra)


def hits(d, sim=False):
    air = np.array(E.SIM_AIR) if sim else np.percentile(d["ls_ff"], 5, axis=0)
    ls = []
    for i, leg in enumerate(LEGS):
        for event in E.detect_leg(d["t"], d["ls_ff"][:, i].astype(float), air[i]):
            ls.append(dict(t_abs=d["t"][event["idx"]], leg=leg, stance_ms=event["stance_s"] * 1000))
    if not ls:
        return pd.DataFrame(columns=["t_abs", "leg", "stance_ms", "group"])
    return E.group(pd.DataFrame(ls).sort_values("t_abs").reset_index(drop=True))


def paired(h):
    entries = []
    for _, u in h.groupby("group"):
        if len(u) != 2:
            continue
        footset = set(u.leg)
        if footset not in [{"FR", "RL"}, {"FL", "RR"}]:
            continue
        a, b = (0, 3) if "FR" in footset else (1, 2)
        tm = u.set_index("leg").t_abs
        entries.append(
            dict(
                touchdown_timestamp_s=u.t_abs.min(),
                foot_identity=LEGS[a] + "+" + LEGS[b],
                front_id=a,
                rear_id=b,
                front_touchdown_offset_ms=1000 * (tm[LEGS[a]] - u.t_abs.min()),
                rear_touchdown_offset_ms=1000 * (tm[LEGS[b]] - u.t_abs.min()),
            )
        )
    return pd.DataFrame(entries)


def detection(d, row, g):
    h = hits(d)
    h2 = hits(E.downsample_hold(d, 200))
    a = paired(h)
    b = paired(h2)
    flags = np.zeros(len(g), bool)
    diff = np.full(len(g), np.nan)
    rows = []
    for diag in [D1, D2]:
        left = g[g[DIAG] == diag]
        right = a[a[DIAG] == diag] if len(a) else a
        if len(left) and len(right):
            delta = (
                right.touchdown_timestamp_s.to_numpy()[None, :]
                - left.touchdown_timestamp_s.to_numpy()[:, None]
            ) * 1000
            i, j = linear_sum_assignment(np.where(abs(delta) <= P["detector_match_ms"], abs(delta), 1e8))
            k = abs(delta[i, j]) <= P["detector_match_ms"]
            flags[left.index.values[i[k]]] = True
            diff[left.index.values[i[k]]] = delta[i[k], j[k]]
        info = {
            RID: row.recording_id,
            "split": row.split,
            "cmd": row.command_speed,
            DIAG: diag,
            "v1_valid": len(left),
            "matched": int(flags[left.index].sum()),
        }
        for label, tab, p in [("raw", h, a), ("hold200", h2, b)]:
            info[label + "_pairs"] = int((p[DIAG] == diag).sum()) if len(p) else 0
            for limb in diag.split("+"):
                side = "front" if limb.startswith("F") else "rear"
                info[label + "_" + side + "_hits"] = int((tab.leg == limb).sum())
                info[label + "_" + side + "_singles"] = int(
                    ((tab.leg == limb) & (tab.group_size == 1)).sum()
                )
        rows.append(info)
    return rows, flags, diff


def features(d, g, kin, sim=False, step_ms=None):
    # All pair-synchronous dynamic features use t=0 of the first foot.
    # Foot-specific pre-contact features use each foot's own timestamp.
    n = len(g)
    ts = d["t"]
    assert np.all(np.diff(ts) > 0)
    a = g.touchdown_timestamp_s.to_numpy()
    legs = g[["front_id", "rear_id"]].to_numpy().astype(int)
    onset = a[:, None] + g[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].to_numpy() / 1000
    air = np.array(E.SIM_AIR) if sim else np.percentile(d["ls_ff"], 5, axis=0)
    sensor = d["ls_ff"].astype(float) - air
    pos, vel, grf = E.foot_kinematics(d, kin)
    q = d["ls_q"].astype(float)
    dq = d["ls_dq"].astype(float)
    tau = d["ls_tau"].astype(float)
    gyro = np.linalg.norm(d["ls_gyro"], axis=1)
    acc = np.linalg.norm(d["ls_acc"], axis=1)
    power = abs(tau * dq).sum(1)
    preloc = (np.searchsorted(ts, onset - 1e-7) - 1).clip(0)
    legmass = mass(kin, q[preloc.ravel()], d["ls_quaternion"][preloc.ravel()], legs.ravel()).reshape(
        n, 2
    )
    # Fixed 2 ms grid for real, 5 ms for simulation. Auxiliary, not used for v1 inference.
    step = step_ms or (5 if sim else 2)
    ms = np.arange(0, 80, step)
    tt = a[:, None] + ms / 1000
    j = np.searchsorted(ts, tt, side="right").clip(1, len(ts) - 1)
    w = (tt - ts[j - 1]) / (ts[j] - ts[j - 1])

    def at(v):
        z = w.reshape(w.shape + (1,) * (v.ndim - 1))
        return v[j - 1] * (1 - z) + v[j] * z

    def feet(v):
        return np.take_along_axis(at(v), legs[:, None, :], axis=2)

    pressure = feet(sensor)
    force = np.maximum(feet(grf[:, :, 2]), 0)
    foot_load = pressure.sum(2)
    torque = at(tau).reshape(n, len(ms), 4, 3)
    torque = np.take_along_axis(torque, legs[:, None, :, None], axis=2)
    tangent = feet(np.linalg.norm(vel[:, :, :2], axis=2)).mean(2)
    vz = feet(vel[:, :, 2])
    tsdata = {
        "acc": at(acc),
        "gyro": at(gyro),
        "power": at(power),
        "load": foot_load,
        "front_load": pressure[:, :, 0],
        "rear_load": pressure[:, :, 1],
        "fz": force.sum(2),
        "tangent": tangent,
    }
    # Gaps and incomplete windows are flagged, not used to reject primary samples.
    r = np.searchsorted(ts, a + 0.08).clip(1, len(ts) - 1)
    l = (np.searchsorted(ts, a - 0.01) - 1).clip(0)
    maxgap = np.array([np.diff(ts[i : k + 1]).max() * 1e3 for i, k in zip(l, r)])
    complete = (a - 0.01 >= ts[0]) & (a + 0.08 <= ts[-1])
    f = {
        "state_gap_ms": maxgap,
        "complete_state": complete,
        "sensor_clean": complete & (maxgap <= P["quality_gap_ms"]),
    }
    for i, name in enumerate(["front", "rear"]):
        p = preloc[:, i]
        leg = legs[:, i]
        pre = np.searchsorted(ts, onset[:, i, None] + np.arange(-10, 0, step) / 1000, side="right") - 1
        pre = pre.clip(0)
        f[name + "_mass"] = legmass[:, i]
        f[name + "_knee"] = q[p, leg * 3 + 2]
        f[name + "_dq"] = np.linalg.norm(dq.reshape(-1, 4, 3)[p, leg], axis=1)
        f[name + "_tau"] = np.linalg.norm(tau.reshape(-1, 4, 3)[p, leg], axis=1)
        v = vel[pre, leg[:, None]].mean(1)
        f[name + "_tangent"] = np.linalg.norm(v[:, :2], axis=1)
        f[name + "_vz"] = v[:, 2]
        f[name + "_z"] = pos[p, leg, 2]
        f[name + "_x"] = pos[p, leg, 0]
        f[name + "_y"] = abs(pos[p, leg, 1])
        f[name + "_decel"] = (vz[:, int(20 / step), i] - v[:, 2]) / 0.02
        f[name + "_reversal"] = (vz[:, (ms >= 20) & (ms < 50), i].max(1) > 0).astype(float)
        f[name + "_duration"] = step * np.sum(pressure[:, :, i] >= 4, axis=1)
        f[name + "_rise"] = np.max(np.diff(pressure[:, ms < 20, i], axis=1), axis=1) / step
        f[name + "_peak_ms"] = np.argmax(pressure[:, ms < 20, i], axis=1) * step
        early = pressure[:, ms < 20, i]
        late = pressure[:, (ms >= 20) & (ms < 50), i]
        f[name + "_reload"] = np.maximum(
            late - np.minimum.accumulate(np.column_stack([early[:, -1], late]), axis=1)[:, 1:], 0
        ).max(1)
        f[name + "_unload"] = early.max(1) - late.min(1)
    f["gyro_pre"] = gyro[preloc[:, 0]]
    f["mean_mass"] = legmass.mean(1)
    f["mean_tangent"] = (f["front_tangent"] + f["rear_tangent"]) / 2
    for start, end in [(0, 20), (20, 50), (50, 80)]:
        tag = f"_{start}_{end}"
        mask = (ms >= start) & (ms < end)
        for k, v in tsdata.items():
            f[k + "_peak" + tag] = v[:, mask].max(1)
        f["estimated_impulse" + tag] = force[:, mask].sum((1, 2)) * step / 1000
        f["load_integral" + tag] = foot_load[:, mask].sum(1) * step / 1000
        f["torque_sd" + tag] = torque[:, mask].std(1).mean((1, 2))
        f["acc_rms" + tag] = np.sqrt((at(acc)[:, mask] ** 2).mean(1))
        f["relative_path" + tag] = tangent[:, mask].sum(1) * step / 1000
        f["work_abs" + tag] = at(power)[:, mask].sum(1) * step / 1000
    f["torque_change"] = np.linalg.norm(torque[:, ms < 20] - torque[:, 0:1], axis=3).max((1, 2))
    traces = pd.DataFrame(
        {
            "ms": np.tile(ms, n),
            ID: np.repeat(g[ID].values, len(ms)),
            **{k: v.ravel() for k, v in tsdata.items()},
        }
    )
    return pd.DataFrame(f), traces


def sim_source(src):
    if src.startswith("e26423f:"):
        candidates = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "ls-tree",
                    "-r",
                    "--name-only",
                    "e26423f",
                    "--",
                    "src/sim_to_real_data/real_sim",
                ]
            )
            .decode()
            .splitlines()
        )
        paths = ["e26423f:" + k for k in candidates if k.endswith("_sim.npz")]
    else:
        paths = [str(p.relative_to(ROOT)) for p in (ROOT / src).parent.glob("*_sim.npz")]
    matches = [p for p in paths if E.trial_key(Path(p)) == E.trial_key(Path(src))]
    assert len(matches) <= 1
    return matches[0] if matches else None


def extract(out):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    manifest = pd.read_csv(V1 / "dataset_manifest.csv")
    events = pd.read_csv(V1 / "event_predictions.csv")
    maxdiff = rerun(events)
    assert not manifest.source.str.lower().str.contains("qpace|quiet").any()
    kin = E.Go2Kinematics()
    frames = []
    spectra = []
    sims = []
    audit = []
    traces = []
    prov = []
    for ix, row in enumerate(manifest.itertuples()):
        if ix % 10 == 0:
            print(ix, row.recording_id, flush=True)
        g = events[events[RID] == row.recording_id].reset_index(drop=True)
        d, h = read(row.source)
        assert h == row.raw_sha256
        meta = {
            RID: row.recording_id,
            "source": row.source,
            "sha256": h,
            "n": len(g),
            "split": row.split,
            "sim_n": 0,
        }
        g["cmd"] = row.command_speed
        g["residual_db"] = g.measured_dba - g.predicted_dba
        audio, spec = pcm(d, g)
        sensors, trace = features(d, g, kin)
        rows, match, delta = detection(d, row, g)
        audit += rows
        g["raw_match"] = match
        g["raw_delta_ms"] = delta
        frames.append(pd.concat([g, audio, sensors], axis=1))
        traces.append(trace)
        spectra.append(spec)
        if row.split != "Controller":
            src = sim_source(row.source)
            if src:
                z, digest = read(src)
                z["t"] = z["sim_time"] + np.median(z["t"] - z["sim_time"])
                pair = paired(hits(z, True))
                meta.update(sim_source=src, sim_sha256=digest, sim_n=len(pair))
                if len(pair):
                    pair[ID] = [row.recording_id + "@sim" + str(i) for i in range(len(pair))]
                    pair[RID] = row.recording_id
                    pair["split"] = row.split
                    s, _ = features(z, pair, kin, True)
                    sims.append(pd.concat([pair, s], axis=1))
        prov.append(meta)
    pd.concat(frames, ignore_index=True).to_csv(out / "events.csv", index=False)
    pd.concat(sims, ignore_index=True).to_csv(out / "simulation_features.csv", index=False)
    pd.concat(spectra).to_csv(out / "recording_stft.csv.gz", index=False, float_format="%.7g")
    pd.concat(traces).to_csv(out / "sensor_traces.csv.gz", index=False, float_format="%.7g")
    pd.DataFrame(prov).to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "detector_audit.csv", index=False)
    write_json(
        out / "provenance.json",
        dict(
            model=sha(DEFAULT_TABLE.read_bytes()),
            parent_csv=sha((V1 / "event_predictions.csv").read_bytes()),
            urdf=sha(kin.path.read_bytes()),
            max_replay_error_db=maxdiff,
            git=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip(),
        ),
    )


if __name__ == "__main__":
    extract(OUT)
