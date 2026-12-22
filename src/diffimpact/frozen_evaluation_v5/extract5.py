"""Immutable replay of the original detector with a minimum-stance sweep."""

import sys, json, types, shutil, io
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen_evaluation_v2"))
from extract import E, ID, RID, D1, D2, DIAG, OUT as V2, db, a_weight_power, sha, write_json, rawbytes

from prediction_paths import VERSIONS

P = json.loads((HERE / "protocol.json").read_text())
OUT = VERSIONS[5]
INPUTS = [V2 / k for k in ["manifest.csv", "events.csv", "front_contact_audit.csv"]]
LEGS = E.LEGS
FOCUS = [0.6, 0.8]


def detector(ms):
    f = E.detect_leg
    return types.FunctionType(f.__code__, dict(f.__globals__, MIN_STANCE=ms / 1000), name=f.__name__)


def groups(z, ms, ticks=False, gap=0):
    rows = []
    detect = detector(ms)
    detect.__globals__["BOUNCE_GAP"] = gap / 1000
    t = z["t"]
    if ticks:
        t = np.arange(len(t))
        detect.__globals__.update(MIN_SWING=12, MIN_STANCE=ms // 5)
    for i, leg in enumerate(LEGS):
        f = z["ls_ff"][:, i].astype(float)
        for v in detect(t, f, np.percentile(f, 5)):
            rows.append(
                dict(
                    t_abs=z["t"][v["idx"]],
                    leg=leg,
                    stance_ms=v["stance_s"] * (5 if ticks else 1000),
                    censored=v["censored_stance"],
                    cross_s=z["t"][v["cross_idx"]],
                )
            )
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).sort_values("t_abs").reset_index(drop=True)
    if not ticks:
        return E.group(table)
    fn = types.FunctionType(E.group.__code__, dict(E.group.__globals__, GROUP_WINDOW=16))
    table["t_abs"] = np.rint((table.t_abs - z["t"][0]) * 200).astype(int)
    h = fn(table)
    for k in ["t_abs", "group_t0"]:
        h[k] = z["t"][h[k].to_numpy()]
    for k in ["offset_in_group_ms", "prev_group_gap_ms", "next_group_gap_ms"]:
        h[k] /= 200
    return h


def acoustic(z, times):
    assert z["audio"].ndim == 1 and int(z["fs"]) == 48000

    def window(pre, post):
        n = (pre + post) * 48
        i = np.rint((times - pre / 1000 - float(z["audio_t0"])) / float(z["audio_slope"])).astype(int)
        ok = (i >= 0) & (i + n <= len(z["audio"]))
        p = z["audio"][i[ok, None] + np.arange(n)] / 32768.0
        a = np.sqrt(a_weight_power(np.maximum(np.fft.rfftfreq(n, 1 / 48000), 1)))
        y = np.fft.irfft(np.fft.rfft(p - p.mean(1, keepdims=True)) * a)
        return ok, y

    result = pd.DataFrame(dict(t_abs=times))
    ok, y = window(20, 80)
    result["audio_ok"] = ok
    for l, r in [(0, 25), (25, 50), (50, 80), (0, 80)]:
        x = y[:, (20 + l) * 48 : (20 + r) * 48]
        result.loc[ok, f"L{l}_{r}"] = db((x * x).mean(1))
        if l == 25:
            f = np.fft.rfftfreq(x.shape[1], 1 / 48000)
            spec = 2 * abs(np.fft.rfft(x) / x.shape[1]) ** 2
            result.loc[ok, "band1_2k"] = db(spec[:, (f >= 1000) & (f < 2000)].sum(1))
    ok, y = window(50, 80)
    result.loc[ok, "pre"] = db((y[:, :2400] ** 2).mean(1))
    return result


def body(z, anchors, kin):
    t = z["t"]
    t0 = anchors.t_abs.values
    grid = t0[:, None] + np.arange(25, 50, 2) / 1000
    for key, k in [("ls_acc", "acc"), ("ls_gyro", "gyro")]:
        v = np.stack([np.interp(grid, t, c) for c in z[key].T], axis=-1)
        anchors[k] = np.sqrt(v.var(axis=1).sum(1))
    anchors["imu_ok"] = [
        a >= t[0]
        and a + 0.05 <= t[-1]
        and np.max(
            np.diff(t[max(0, np.searchsorted(t, a + 0.025) - 1) : np.searchsorted(t, a + 0.05) + 1]),
            initial=0,
        )
        <= 0.010
        for a in t0
    ]
    anchors.loc[~anchors.imu_ok, ["acc", "gyro"]] = np.nan
    # Body-frame positions at the front anchor, including the nominal opposite rear.
    q = z["ls_q"][np.searchsorted(t, t0, side="right") - 1].astype(float)
    pos = np.stack(
        [kin.position_jacobian(leg.lower(), q[:, 3 * i : 3 * i + 3])[0] for i, leg in enumerate(LEGS)],
        axis=1,
    )
    j = (anchors.leg == "FL").values.astype(int)
    for y, tag in [(-0.1, "right"), (0, "center"), (0.1, "left")]:
        r = np.linalg.norm(pos - [0.15, y, 0.1], axis=2)
        f = r[np.arange(len(r)), j]
        b = r[np.arange(len(r)), 3 - j]
        anchors[tag + "_front_m"] = f
        anchors[tag + "_rear_m"] = b
        for k, pwr in [("front", 1 / f**2), ("rear", 1 / b**2), ("pair", 1 / f**2 + 1 / b**2)]:
            anchors[tag + "_" + k] = 10 * np.log10(pwr)
    return anchors


def extract(out):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    m, ev, front = [pd.read_csv(f) for f in INPUTS]
    m = m[m.split.isin(["RL", "Controller"])]
    assert len(m) == 35 and not m.source.str.contains("qpace|quiet", case=False).any()
    kin = E.Go2Kinematics()
    all_hits = []
    all_groups = []
    fixed = []
    logs = []
    for row in m.itertuples():
        rid = row.recording_id
        raw = rawbytes(row.source)
        assert sha(raw) == row.sha256
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            z = {
                k: f[k]
                for k in f.files
                if k.startswith("ls_") or k in ["fs", "audio", "audio_t0", "audio_slope"]
            }
            keys = (
                sorted(json.loads(str(f["meta"])).keys())
                if "meta" in f.files and f["meta"].dtype.kind in "SU" and str(f["meta"]).startswith("{")
                else []
            )
        z["t"] = z["ls_t"].astype(float)
        hold = E.downsample_hold(z, 200)
        g = ev[ev[RID] == rid]
        info = dict(recording_id=rid, split=row.split, cmd=g.cmd.iloc[0])
        logs.append(
            dict(
                **info,
                source=row.source,
                sha256=row.sha256,
                audio_channels=z["audio"].ndim,
                meta_keys=",".join(keys),
                median_hz=1 / np.median(np.diff(z["t"])),
                max_gap_ms=1000 * np.diff(z["t"]).max(),
            )
        )
        hits = []
        gr = []
        for grid, s in [
            ("held200", hold),
            ("native", z),
            ("ticks200", hold),
            ("bridge10", z),
            ("bridge20", z),
            ("bridge40", z),
        ]:
            for ms in P["threshold_ms"]:
                bridge = grid.startswith("bridge")
                if bridge and ms != 40:
                    continue
                h = groups(s, ms, grid == "ticks200", int(grid[6:]) if bridge else 0)
                assert len(h)
                h = h.assign(grid=grid, threshold=ms, **info)
                hits.append(h)
                gg = h.groupby("group", sort=False)
                r = gg.agg(
                    t_abs=("t_abs", "min"),
                    n=("leg", "size"),
                    legs=("group_legs", "first"),
                    min_stance=("stance_ms", "min"),
                    censored=("censored", "max"),
                ).reset_index()
                r["kind"] = [
                    (
                        D1
                        if len(v) == 2 and set(v) == {"FR", "RL"}
                        else (
                            D2
                            if len(v) == 2 and set(v) == {"FL", "RR"}
                            else v[0] if len(v) == 1 else "other"
                        )
                    )
                    for v in r.legs.str.split("+")
                ]
                gr.append(r.assign(grid=grid, threshold=ms, **info))
        h = pd.concat(hits, ignore_index=True)
        r = pd.concat(gr, ignore_index=True)
        a = h[(h.grid == "held200") & (h.threshold == 40) & h.leg.isin(["FR", "FL"])].copy()
        a["side"] = a.leg.map({"FR": D1, "FL": D2})
        a["paired"] = a.group_legs.isin(["FR+RL", "RL+FR", "FL+RR", "RR+FL"])
        a[ID] = ""
        for v in g.itertuples():
            ok = (abs(a.t_abs - v.touchdown_timestamp_s - v.front_touchdown_offset_ms / 1000) < 1e-6) & (
                a.side == v.foot_identity
            )
            assert ok.sum() == 1 and a.loc[ok, "paired"].all()
            a.loc[ok, ID] = v.event_id
        for ms in P["threshold_ms"]:
            hh = h[(h.grid == "held200") & (h.threshold == ms)]
            lookup = hh.set_index(["leg", "t_abs"]).group_legs
            a["selection_" + str(ms)] = [lookup.get((k, t), "missing") for k, t in zip(a.leg, a.t_abs)]
        sound = acoustic(z, np.unique(np.r_[r.t_abs.values, a.t_abs.values]))
        a = body(z, a.merge(sound, on="t_abs", validate="m:1"), kin)
        r = r.merge(sound, on="t_abs", validate="m:1")
        if row.split == "Controller":
            base = front[front[RID] == rid].sort_values("t_abs")
            assert len(a) == len(base) and np.array_equal(a.leg, base.leg)
            np.testing.assert_allclose(a.L25_50, base.front_L25_50, atol=1e-6, rtol=0)
            assert np.array_equal(a.paired, base.accepted)
            a["native_rear_reason"] = base.native_reason.values
        fixed.append(a)
        all_groups.append(r)
        all_hits.append(h)
    for name, frames in [("contacts", all_hits), ("groups", all_groups), ("front_anchors", fixed)]:
        pd.concat(frames, ignore_index=True).to_csv(out / (name + ".csv"), index=False)
    pd.DataFrame(logs).to_csv(out / "recordings.csv", index=False)
    write_json(
        out / "provenance.json",
        dict(
            input_hashes={k.name: sha(k.read_bytes()) for k in INPUTS},
            detector_sha256=sha(Path(E.__file__).read_bytes()),
            urdf_sha256=sha(Path(kin.path).read_bytes()),
        ),
    )
    print("Detector sweep complete", flush=True)


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    extract(OUT)
