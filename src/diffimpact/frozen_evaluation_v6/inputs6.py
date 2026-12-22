"""Mirror Go2 joint channels into homologous roles. Reuse frozen event IDs."""

from pathlib import Path
import json, sys, shutil
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen_evaluation_v2"))
from extract import (
    VERSIONS,
    E,
    ID,
    RID,
    D1,
    D2,
    DIAG,
    OUT as V2,
    read,
    db,
    a_weight_power,
    rerun,
    sha,
    write_json,
    DEFAULT_TABLE,
    CONTROL,
)

P = json.loads((HERE / "protocol.json").read_text())
V4, V5, OUT = [VERSIONS[i] for i in (4, 5, 6)]
FILES = [
    V2 / "events.csv",
    V4 / "matched_pairs.csv",
    V5 / "recordings.csv",
    V5 / "groups.csv",
    V5 / "front_anchors.csv",
    V2 / "provenance.json",
]
ROLES = P["role_order"]
JOINTS = P["joints"]
LABELS = [r + "_" + j for r in ROLES for j in JOINTS]
WINDOWS = [tuple(k) for k in P["window_ms"]]


def tag(w):
    return "%d_%d" % w


def col(m):
    return [m + "__" + j for j in LABELS]


MEAS = [
    "torque",
    "omega",
    "power",
    "torque_rms",
    "omega_rms",
    "work",
    "positive",
    "negative",
    "jump",
    "power_abs_peak",
]
META = [ID, RID, "split", "cmd", DIAG, "source", "t0", "L25_50", "L0_80", "M0", "residual_db", *CONTROL]


def cohorts():
    events = pd.read_csv(FILES[0]).query("split!='Train'").copy()
    assert set(events.split) == {"Controller", "RL"}
    assert sha(DEFAULT_TABLE.read_bytes()) == json.loads(FILES[5].read_text())["model"]
    delta = rerun(events)
    o = events.assign(
        t0=events.touchdown_timestamp_s,
        source="original",
        M0=events.predicted_dba,
        residual_db=events.measured_dba - events.predicted_dba,
        L0_80=events.measured_dba,
    )
    b = pd.read_csv(FILES[3]).query("split=='Controller' & grid=='bridge20'").copy()
    b = b[b.kind.isin([D1, D2])].copy()
    b[ID] = b[RID] + "@bridge" + b.group.astype(str)
    b[DIAG] = b.kind
    b["source"] = "bridge20"
    a = pd.read_csv(FILES[4]).query("split=='Controller'").copy()
    a[ID] = a[RID] + "@front" + a.index.astype(str)
    a[DIAG] = a.side
    a["source"] = "front"
    for t in (b, a):
        t["t0"] = t.t_abs
    d = pd.concat([t.reindex(columns=META) for t in (o, b, a)], ignore_index=True)
    assert d[ID].is_unique and len(o) == 2262 and len(b) == 3141 and len(a) == 3119
    return d, delta


def pcm(z, g):
    assert int(z["fs"]) == 48000

    def audio(pre, n):
        i = np.rint((g.t0.values - pre * 0.001 - float(z["audio_t0"])) / float(z["audio_slope"])).astype(
            int
        )
        ok = (i >= 0) & (i + n <= len(z["audio"]))
        a = np.sqrt(a_weight_power(np.maximum(np.fft.rfftfreq(n, 1 / 48000), 1)))
        wave = z["audio"][i[ok, None] + np.arange(n)] / 32768.0
        y = np.full((len(g), n), np.nan)
        y[ok] = np.fft.irfft(np.fft.rfft(wave - wave.mean(1, keepdims=True)) * a)
        return y

    x = audio(20, 4800)[:, 960:]
    np.testing.assert_allclose(db((x * x).mean(1)), g.L0_80, atol=1e-6, rtol=0)
    np.testing.assert_allclose(db((x[:, 1200:2400] ** 2).mean(1)), g.L25_50, atol=1e-6, rtol=0)
    y = audio(50, 7200)
    return db((y * y).reshape(len(g), 30, 240).mean(2))


def indexmap(g):
    idx = np.array([[E.LEGS.index(k) for k in P["D1" if v == D1 else "D2"]] for v in g[DIAG]])
    ix = (idx[:, :, None] * 3 + np.arange(3)).reshape(len(g), 12)
    signs = np.where((g[DIAG].values == D1)[:, None], 1, np.tile(P["D2_signs"], 4))
    return ix, signs


def sample(z, g):
    t = z["t"]
    assert (np.diff(t) > 0).all()
    ix, signs = indexmap(g)
    times = g.t0.values[:, None] + np.arange(-50, 101) / 1000
    y = interp1d(
        t,
        np.column_stack([z["ls_tau"], z["ls_dq"]]).astype(float),
        axis=0,
        bounds_error=False,
        assume_sorted=True,
    )

    def mirror(a):
        return np.take_along_axis(a, ix[:, None, :], axis=2) * signs[:, None, :]

    edge = mirror(y(times)[:, :, :12])
    val = y((times[:, 1:] + times[:, :-1]) / 2)
    tau = mirror(val[:, :, :12])
    dq = mirror(val[:, :, 12:])
    power = tau * dq
    np.testing.assert_allclose(
        np.sum(power, axis=2), np.sum(val[:, :, :12] * val[:, :, 12:], axis=2), atol=1e-8, equal_nan=True
    )
    dt = np.diff(t) * 1e3
    i = np.searchsorted(t, times, side="right").clip(1, len(t) - 1) - 1
    features = {}
    for l, r in WINDOWS:
        start = l + 50
        end = r + 50
        a = tau[:, start:end]
        b = dq[:, start:end]
        c = power[:, start:end]
        gap = np.array([dt[j : k + 1].max() for j, k in zip(i[:, start], i[:, end])])
        ok = (times[:, start] >= t[0]) & (times[:, end] <= t[-1])
        q = edge[:, start : end + 1]
        arr = [
            a.mean(1),
            b.mean(1),
            c.mean(1),
            np.sqrt((a * a).mean(1)),
            np.sqrt((b * b).mean(1)),
            abs(c).sum(1) * 0.001,
            np.maximum(c, 0).sum(1) * 0.001,
            np.maximum(-c, 0).sum(1) * 0.001,
            abs(q[:, 5:] - q[:, :-5]).max(1),
            abs(c).max(1),
        ]
        mat = np.hstack(arr)
        mat[~ok] = np.nan
        f = pd.DataFrame(mat, columns=sum([col(k) for k in MEAS], []))
        f[ID] = g[ID].values
        f["complete"] = ok
        f["max_gap_ms"] = gap
        f["clean"] = ok & (gap <= 10)
        features[tag((l, r))] = f
    avg = lambda x: x.reshape(len(g), 30, 5, 12).mean(2)
    profiles = dict(
        torque=avg(tau),
        omega=avg(dq),
        power=avg(power),
        abs_power=avg(abs(power)),
        jump=abs(edge[:, 5::5] - edge[:, :-5:5]),
        sound=pcm(z, g),
    )
    return features, profiles


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    events, delta = cohorts()
    m = pd.read_csv(FILES[2])
    assert not m.source.str.contains("qpace|quietpaw", case=False).any()
    assert len(m) == 35 and set(m[RID]) == set(events[RID])
    frames = {tag(w): [] for w in WINDOWS}
    traces = {}
    index = []
    for row in m.itertuples():
        z, h = read(row.source)
        assert h == row.sha256
        g = events[events[RID] == row.recording_id]
        f, p = sample(z, g)
        index.append(g)
        for k, v in f.items():
            frames[k].append(v)
        for k, v in p.items():
            traces.setdefault(k, []).append(v.astype("float32"))
    d = pd.concat(index, ignore_index=True)
    d.to_csv(out / "events.csv", index=False)
    # Same row order as events.csv. Mechanical channels use the mirrored frame.
    np.savez_compressed(
        out / "profiles_5ms.npz",
        event_id=d[ID].to_numpy(str),
        ms=np.arange(-50, 100, 5),
        channels=np.array(LABELS),
        **{k: np.concatenate(v) for k, v in traces.items()},
    )
    for w, frameset in frames.items():
        pd.concat(frameset, ignore_index=True).to_csv(
            out / ("features_" + w + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
            float_format="%.10g",
        )
    write_json(
        out / "provenance.json",
        dict(
            input_hashes={str(p.relative_to(V2.parent)): sha(p.read_bytes()) for p in FILES},
            table_sha256=sha(DEFAULT_TABLE.read_bytes()),
            urdf_sha256=sha(Path(E.Go2Kinematics().path).read_bytes()),
            replay_error_db=delta,
            original=2262,
            bridge20=3141,
            front=3119,
        ),
    )
    print("Extracted", len(d), "rows across three overlapping definitions", flush=True)


def tables(out):
    d = pd.read_csv(out / "events.csv")
    for w in WINDOWS:
        f = pd.read_csv(out / ("features_" + tag(w) + ".csv.gz"))
        assert f[ID].equals(d[ID])
        yield tag(w), pd.concat([d, f.drop(columns=ID)], axis=1)


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    prepare(OUT)
