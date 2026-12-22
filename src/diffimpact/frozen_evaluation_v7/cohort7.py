"""Restore v3 frozen predictions, v2 model inputs and held-tick tracking features."""

from pathlib import Path
import sys, shutil, io, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen_evaluation_v3"))
import ablation as base
from ablation import (
    ID,
    RID,
    Y,
    DIAG,
    D1,
    D2,
    V2,
    OUT as V3,
    data,
    sha,
    write_json,
    DEFAULT_TABLE,
    metrics,
)

from prediction_paths import VERSIONS, v7_source_id

P = json.loads((HERE / "protocol.json").read_text())
OUT = VERSIONS[7]
FILES = [
    V2 / "events.csv",
    V2 / "manifest.csv",
    V3 / "event_predictions.csv",
    V3 / "models.json",
    V3 / "representatives.csv",
]
SINGLE = [k for k in P["models"] if k not in ["M10", "MD_MLP"]]
MULTI = ["M10", "MD_MLP"]
BASE = P["fixed"] + SINGLE


def extract(out):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    orig, m, d = [pd.read_csv(p) for p in FILES[:3]]
    assert sha(DEFAULT_TABLE.read_bytes()) == base.P["base_sha256"]
    assert set(d[ID]) == set(orig[ID]) and d[ID].is_unique and orig[ID].is_unique
    orig = orig.set_index(ID, drop=False).loc[d[ID]].reset_index(drop=True)
    for k in [RID, "split", DIAG]:
        assert orig[k].equals(d[k])
    np.testing.assert_allclose(orig[Y], d[Y], atol=1e-8, rtol=0)
    err = data.rerun(orig)
    np.testing.assert_allclose(d.M0, orig.predicted_dba, atol=1e-6, rtol=0)
    lock = json.loads(FILES[3].read_text())
    np.testing.assert_allclose(
        d.M3, base.level(d, base.impact_gain(d, lock["models"]["M3"])), atol=1e-6, rtol=0
    )
    assert set(lock["fit_recordings"]) == set(d[d.split == "Train"][RID])
    model = data.DiffImpactNoiseModel(DEFAULT_TABLE, "cpu")
    features = [s + "_" + k for s in ["front", "rear"] for k in model.features]
    cols = [
        ID,
        RID,
        "split",
        "motion",
        "cmd",
        "time_s",
        "touchdown_timestamp_s",
        DIAG,
        "region",
        "actual_speed_mps",
        "front_touchdown_speed_mps",
        "rear_touchdown_speed_mps",
        "relative_timing_ms",
        "pair_delay_ms",
        "sensor_clean",
        "impact_energy",
        "background_energy",
        Y,
        "M0",
        "M3",
        *base.FEATURES,
    ]
    x = pd.concat([d[cols], orig[features + ["touchdown_speed_mps", "command_speed"]]], axis=1)
    x["diag_fr"] = (x[DIAG] == D1).astype(float)
    x["policy"] = np.where(x.split == "Controller", "Controller", "RL")
    assert not m.source.str.contains("qpace|quietpaw", case=False).any()
    assert len(m) == 59 and m.sha256.is_unique and x.groupby(RID).split.nunique().max() == 1
    audit = []
    for r in m.itertuples():
        raw = data.rawbytes(r.source)
        assert sha(raw) == r.sha256
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            t = f["ls_t"].astype(float)
            ct = f["lc_t"].astype(float)
            cmd = f["lc_q"].astype(float)
            q = f["ls_q"].astype(float)
            tau = f["ls_tau"].astype(float)
            dq = f["ls_dq"].astype(float)
        assert np.all(np.diff(t) > 0) and np.all(np.diff(ct) >= 0)
        g = orig[orig[RID] == r.recording_id]
        grid = np.arange(t[0], t[-1], 0.005)
        tick = np.rint((g.touchdown_timestamp_s.values - grid[0]) * 200).astype(int)
        assert abs(grid[tick] - g.touchdown_timestamp_s.values).max() < 1e-6
        tt = grid[tick[:, None] + np.arange(5, 10)]
        a = np.searchsorted(t, tt, side="right") - 1
        b = np.searchsorted(ct, tt, side="right") - 1
        assert a.min() >= 0 and b.min() >= 0 and tt.max() <= min(t[-1], ct[-1])
        power = abs(tau[a] * dq[a]).reshape(len(g), 5, 4, 3).sum((1, 3)) * 0.005
        j = np.arange(len(g))
        rear = g.rear_id.to_numpy(int)
        front = g.front_id.to_numpy(int)
        share = power[j, rear] / (power[j, front] + power[j, rear])
        jump = abs(np.diff(tau[a, 3 * rear[:, None]], axis=1)).max(1)
        rms = np.sqrt(((cmd[b] - q[a]) ** 2).mean((1, 2)))
        age = np.maximum((tt - t[a]).max(1), (tt - ct[b]).max(1)) * 1000
        x.loc[g.index, ["rear_share", "rear_hip_jump", "tracking_rms", "sample_age_ms"]] = np.stack(
            [share, jump, rms, age], axis=1
        )
        audit.append(
            dict(
                recording_id=r.recording_id,
                split=r.split,
                n=len(g),
                source=r.source,
                sha256=r.sha256,
                cmd_joints=cmd.shape[1],
                cmd_age_max_ms=1000 * (tt - ct[b]).max(),
                state_age_max_ms=1000 * (tt - t[a]).max(),
                state_or_command_stale=int((age > 10).sum()),
                cmd_abs_max=abs(cmd[b]).max(),
            )
        )
    features += [
        "relative_timing_ms",
        "diag_fr",
        *base.FEATURES,
        "rear_share",
        "rear_hip_jump",
        "tracking_rms",
    ]
    assert np.isfinite(x[features]).all().all()
    assert x.groupby("split").size().to_dict() == {"Train": 639, "RL": 155, "Controller": 2107}
    assert (x.background_energy > 0).all() and (x.impact_energy > 0).all()
    x.to_csv(out / "inputs.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "sensor_audit.csv", index=False)
    write_json(
        out / "provenance.json",
        dict(
            features=features,
            base_sha256=base.P["base_sha256"],
            max_replay_error_db=err,
            source_hashes={v7_source_id(p): sha(p.read_bytes()) for p in FILES},
            protocol_sha256=sha((HERE / "protocol.json").read_bytes()),
        ),
    )
    print("Cohort", len(x), "events", len(features), "features", flush=True)


def folds(d):
    rltrain = d.split == "Train"
    controller = d.split == "Controller"
    fixed_train = controller & d[RID].str.startswith("1104_train/")
    fixed_test = controller & d[RID].str.startswith("1104_test/")
    assert (fixed_train | fixed_test).equals(controller)
    yield "rl_only", rltrain, ~rltrain, SINGLE
    yield "mixed_fixed", rltrain | fixed_train, (d.split == "RL") | fixed_test, MULTI
    for speed in P["commands"]:
        hold = d.cmd.eq(speed)
        yield f"loco_{speed:.1f}", rltrain | (fixed_train & ~hold), controller & hold, MULTI


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    extract(OUT)
