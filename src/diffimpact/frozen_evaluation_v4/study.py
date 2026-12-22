"""Time-resolved frozen-base experiment. No deployment side effects."""

import sys, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "frozen_evaluation_v3"))
import ablation as base
from ablation import ID, RID, Y, DIAG, D1, D2, V2, OUT as V3, sha, write_json, data, E, metrics
from evaluate_v3 import scopes, summarize

from prediction_paths import VERSIONS

P = json.loads((HERE / "protocol.json").read_text())
OUT = VERSIONS[4]
W = P["windows"]
D = np.array(P["durations"]) / 80
S = P["new_features"]
X = P["controls"]
MODELS = ["M0", "M3", "M4", *P["models"]]
FILES = [
    V2 / "events.csv",
    V2 / "simulation_features.csv",
    V2 / "audio_context.csv",
    V2 / "manifest.csv",
    V3 / "event_predictions.csv",
    V3 / "models.json",
    V3 / "oof_train.csv",
]


def signals(state, g, sim):
    z = state if sim else E.downsample_hold(state, 200)
    t = z["t"]
    a = g.touchdown_timestamp_s.values
    i = np.searchsorted(t, a - 1e-6)
    assert np.max(abs(t[i] - a)) < 1e-6
    idx = i[:, None] + np.arange(5, 10)
    assert idx.max() < len(t) and np.max(abs(t[idx] - a[:, None] - np.arange(5, 10) * 0.005)) < 1e-5
    f = z["ls_ff"][idx].astype(float)
    legs = g[["front_id", "rear_id"]].values.astype(int)
    f = np.take_along_axis(f, legs[:, None, :], axis=2)
    # A rise from a trough is counted only up to the previous drop.
    drop = np.maximum.accumulate(f, axis=1) - f
    rise = np.maximum.accumulate(f[:, ::-1], axis=1)[:, ::-1] - f
    recovery = np.minimum(drop, rise).max(1)
    result = {ID: g[ID].values, S[0]: recovery[:, 0], S[1]: recovery[:, 1]}
    for raw, k in zip(["ls_acc", "ls_gyro"], S[2:]):
        v = z[raw][idx].astype(float)
        result[k] = np.sqrt(np.var(v, axis=1).sum(1))
    return pd.DataFrame(result)


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    events, sim, ctx, manifest, prior = [pd.read_csv(f) for f in FILES[:5]]
    assert not manifest.source.str.contains("qpace|quietpaw", case=False).any()
    assert sha(base.DEFAULT_TABLE.read_bytes()) == base.P["base_sha256"]
    err = data.rerun(events)
    assert set(events[ID]) == set(prior[ID]) == set(ctx[ID])
    real = []
    sims = []
    for row in manifest.itertuples():
        g = events[events[RID] == row.recording_id]
        state, h = data.read(row.source)
        assert h == row.sha256
        pcm, _ = data.pcm(state, g)
        np.testing.assert_allclose(pcm[W], g[W], atol=1e-7, rtol=0)
        real.append(signals(state, g, False))
        if row.split != "Controller":
            z, h = data.read(row.sim_source)
            assert h == row.sim_sha256
            z["t"] = z["sim_time"] + np.median(z["t"] - z["sim_time"])
            sims.append(signals(z, sim[sim[RID] == row.recording_id], True))
    # V3 held-grid features and fixed M0/M3/M4. Labels come separately from PCM.
    take = [
        ID,
        RID,
        "split",
        "motion",
        "cmd",
        "time_s",
        DIAG,
        *X,
        "sensor_clean",
        "raw_match",
        "region",
        Y,
        "M0",
        "M3",
        "M4",
        "background_energy",
        "impact_energy",
        "pair_delay_ms",
        *base.FEATURES,
    ]
    d = (
        prior[take]
        .merge(events[[ID, *W, "peak_bin_ms"]], on=ID, validate="1:1")
        .merge(ctx[[ID, "context_-50_0", "context_80_150", "context_25_50"]], on=ID, validate="1:1")
    )
    d = d.merge(pd.concat(real), on=ID, validate="1:1")
    s = sim[[ID, RID, "split", DIAG, *base.FEATURES]].merge(pd.concat(sims), on=ID, validate="1:1")
    assert len(d) == 2901 and len(s) == 722 and d.groupby(RID).split.nunique().max() == 1
    for df in (d, s):
        assert np.isfinite(df[S]).all().all() and df[S].min().min() >= 0
    np.testing.assert_allclose(data.db(10 ** ((d[W].values - 118) / 10) @ D), d[Y], atol=1e-7, rtol=0)
    d.to_csv(out / "inputs.csv", index=False)
    s.to_csv(out / "simulation_inputs.csv", index=False)
    write_json(
        out / "provenance.json",
        dict(
            source_sha256={str(f.relative_to(data.ROOT)): sha(f.read_bytes()) for f in FILES},
            base_sha256=base.P["base_sha256"],
            replay_max_abs_db=err,
            pcm_verified=len(d),
        ),
    )
    print("Signals verified", len(d), len(s), flush=True)


def transform(d):
    x = d.copy()
    x[S] = x[S] + 1
    return x


def fit_heads(tr):
    assert set(tr.split) == {"Train"} and P["ridge"] == base.P["ridge"]
    q = 10 ** ((tr[W] - 118) / 10) * D
    share = q.div(q.sum(axis=1), axis=0).groupby(tr[RID]).mean().mean()
    x = transform(tr)
    specs = {}
    for m, added in P["models"].items():
        specs[m] = {}
        for w, p, t in zip(W, share, D):
            u = x.assign(impact_energy=x.impact_energy * p / t, measured_dba=x[w])
            specs[m][w] = base.fit(u, base.FEATURES + added)
    return dict(share=share.tolist(), models=specs, train_recordings=sorted(tr[RID].unique()))


def gains(x, spec, m):
    return np.column_stack([base.impact_gain(x, spec["models"][m][k]) for k in W])


def predict(d, spec):
    d = d.copy()
    x = transform(d)
    for m in P["models"]:
        q = 10 ** (gains(x, spec, m) / 10) * np.array(spec["share"])
        e = q * d.impact_energy.values[:, None]
        d[m] = data.db(e.sum(axis=1) + d.background_energy)
        d[[m + "_" + w for w in W]] = data.db(e / D + d.background_energy.values[:, None])
    for m in MODELS:
        d[m + "_error"] = d[m] - d[Y]
    d["earliest_ms"] = np.maximum(50, d.pair_delay_ms)
    return d


def models(out):
    d = pd.read_csv(out / "inputs.csv")
    tr = d[d.split == "Train"]
    assert len(tr) == 639 and tr[RID].nunique() == 24
    spec = fit_heads(tr)
    write_json(out / "models.json", spec)
    pred = predict(d, spec)
    pred.to_csv(out / "event_predictions.csv", index=False)
    folds = []
    for rid, hold in tr.groupby(RID):
        z = predict(hold, fit_heads(tr[tr[RID] != rid]))
        folds.append(z[[ID, RID, Y, "M0", *P["models"]]])
    cv = pd.concat(folds)
    old = pd.read_csv(V3 / "oof_train.csv")
    cv = cv.merge(old[[ID, "M3", "M4"]], on=ID, validate="1:1")
    cv.to_csv(out / "oof_train.csv", index=False)
    pd.DataFrame([summarize(cv, m) for m in MODELS]).to_csv(out / "cv.csv", index=False)
    print("Fitted 3 windows on original RL training recordings", flush=True)


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    prepare(OUT)
    models(OUT)
