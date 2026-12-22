"""Freeze DiffImpact and estimate separate impact-energy factors on the original training partition."""

from pathlib import Path
import sys, json, shutil
from functools import partial
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "frozen_evaluation_v2"), str(HERE.parent / "frozen_evaluation")]
import extract as data
import estimates as metrics
from dynamics import mass
from extract import E, ID, RID, DIAG, D1, D2, V1, OUT as V2, write_json, sha, DEFAULT_TABLE

from prediction_paths import VERSIONS

P = json.loads((HERE / "protocol.json").read_text())
OUT = VERSIONS[3]
MODELS = P["models"]
FEATURES = MODELS["M4"]
Y = "measured_dba"
K = np.log(10) / 10


def additions(state, g, kin):
    # Index the exact held ticks. No interpolating from a later tick.
    held = E.downsample_hold(state, 200)
    ts = held["t"]
    times = g.touchdown_timestamp_s.values
    ticks = np.rint((times - ts[0]) * 200).astype(int)
    assert np.max(abs(ts[ticks] - times)) < 1e-6
    offsets = g[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].values
    legs = g[["front_id", "rear_id"]].values.astype(int)
    pre = ticks[:, None] + np.rint(offsets / 5).astype(int) - 1
    assert pre.min() >= 0 and np.max(pre) < len(ts) and ticks.max() + 9 < len(ts)
    assert np.max(abs(ts[pre] - (times[:, None] + offsets / 1000 - 0.005))) < 1e-6
    effective = mass(
        kin, held["ls_q"][pre.ravel()].astype(float), held["ls_quaternion"][pre.ravel()], legs.ravel()
    ).reshape(-1, 2)
    power = np.abs(held["ls_tau"].astype(float) * held["ls_dq"].astype(float)).sum(axis=1)
    early = power[ticks[:, None] + np.arange(4)]
    _, velocity, _ = E.foot_kinematics(held, kin)
    late = velocity[ticks[:, None, None] + np.arange(4, 10)[None, :, None], legs[:, None, :], :2]
    speed = np.linalg.norm(late, axis=-1).mean(axis=2)
    result = pd.DataFrame(
        {
            ID: g[ID].values,
            "mean_mass": effective.mean(1),
            "work_abs_0_20": 0.005 * early.sum(1),
            "power_peak_0_20": early.max(1),
            "tangent_peak_20_50": speed.max(1),
        }
    )
    result["pair_delay_ms"] = offsets.max(1)
    return result


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    original = pd.read_csv(V2 / "events.csv")
    m = pd.read_csv(V2 / "manifest.csv")
    ref = pd.read_csv(V1 / "event_predictions.csv")
    assert sha(DEFAULT_TABLE.read_bytes()) == P["base_sha256"]
    assert original[ID].is_unique and set(original[ID]) == set(ref[ID])
    assert not m.source.str.contains("qpace|quiet", case=False).any()
    base_diff = data.rerun(original)
    kin = E.Go2Kinematics()
    rows = []
    for row in m.itertuples():
        g = original[original[RID] == row.recording_id]
        src, h = data.read(row.source)
        assert row.sha256 == h
        rows.append(additions(src, g, kin))
    aux = pd.concat(rows)
    cols = [
        ID,
        RID,
        "split",
        "motion",
        "cmd",
        DIAG,
        "region",
        "time_s",
        "touchdown_timestamp_s",
        "actual_speed_mps",
        "front_touchdown_speed_mps",
        "rear_touchdown_speed_mps",
        "relative_timing_ms",
        "sensor_clean",
        "raw_match",
        "impact_energy",
        "background_energy",
        Y,
        "predicted_dba",
        "error_db",
        *FEATURES,
    ]
    d = (
        original[cols]
        .rename(columns={k: "native_" + k for k in FEATURES})
        .merge(aux, on=ID, validate="one_to_one")
    )
    assert np.isfinite(d[FEATURES]).all().all() and (d[FEATURES] > 0).all().all()
    assert d.groupby("split").size().to_dict() == {"Train": 639, "RL": 155, "Controller": 2107}
    assert d.groupby(RID).split.nunique().max() == 1
    # Compare independent integer-grid indexing against v2 5 ms interpolation summaries.
    parity = pd.read_csv(V2 / "sim_real_recordings_200hz.csv").set_index(RID)
    held = d[d.split != "Controller"].groupby(RID)[FEATURES].median()
    expected = parity.loc[held.index, ["real_" + k for k in FEATURES]]
    discrepancy = abs(held.values - expected.values).max(0)
    np.testing.assert_allclose(held, expected, rtol=1e-5, atol=1e-6)
    write_json(
        out / "provenance.json",
        dict(
            table_sha256=sha(DEFAULT_TABLE.read_bytes()),
            max_replay_error_db=base_diff,
            raw_manifest_sha256=sha((V2 / "manifest.csv").read_bytes()),
            max_feature_differences=dict(zip(FEATURES, discrepancy.tolist())),
            input_sha256={
                str(p.relative_to(data.ROOT)): sha(p.read_bytes())
                for p in [
                    V1 / "event_predictions.csv",
                    V2 / "events.csv",
                    V2 / "simulation_features.csv",
                    V2 / "sim_real_recordings_200hz.csv",
                ]
            },
            splits=m.groupby("split")[RID].agg(list).to_dict(),
        ),
    )
    d.to_csv(out / "inputs_200hz.csv", index=False)
    print("Prepared", len(d), "events from", len(m), "recordings", flush=True)


def impact_gain(d, model, prefix=""):
    cols = model["features"]
    if not cols:
        return np.zeros(len(d))
    x = d[[prefix + k for k in cols]].to_numpy()
    z = (np.log(x) - np.asarray(model["log_mean"])) / np.asarray(model["log_sd"])
    return z @ np.array(model["beta_db"])


def level(d, gain):
    return (
        118
        + np.logaddexp(
            np.log(d.background_energy.to_numpy()), np.log(d.impact_energy.to_numpy()) + K * gain
        )
        / K
    )


def fit(train, cols):
    assert set(train.split) == {"Train"}
    if not cols:
        return dict(features=[], log_mean=[], log_sd=[], beta_db=[])
    x = np.log(train[cols].to_numpy())
    weights = 1 / train.groupby(RID)[RID].transform("size").to_numpy()
    weights /= weights.sum()
    mu = weights @ x
    sd = np.sqrt(weights @ ((x - mu) ** 2))
    z = (x - mu) / sd
    amp = np.sqrt(weights)
    reg = np.sqrt(P["ridge"])

    def loss(b):
        return np.r_[amp * (level(train, z @ b) - train[Y].values), reg * b]

    def jac(b):
        p = expit(np.log(train.impact_energy.values / train.background_energy.values) + K * (z @ b))
        return np.vstack([(p * amp)[:, None] * z, reg * np.eye(len(cols))])

    est = least_squares(loss, np.zeros(len(cols)), jac=jac, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    assert est.success and np.linalg.norm(est.grad, np.inf) < 1e-5
    return dict(
        features=cols,
        log_mean=mu.tolist(),
        log_sd=sd.tolist(),
        beta_db=est.x.tolist(),
        train_range_low=np.exp(x.min(0)).tolist(),
        train_range_high=np.exp(x.max(0)).tolist(),
        gradient_inf=float(np.linalg.norm(est.grad, np.inf)),
    )


def train_addons(out):
    # Do not use any evaluation labels in fitting or standardization.
    d = pd.read_csv(out / "inputs_200hz.csv")
    tr = d[d.split == "Train"].copy()
    assert len(tr) == 639 and tr[RID].nunique() == 24
    coef = []
    oof = tr[[ID, RID, Y]].copy()
    final = {}
    for name, cols in MODELS.items():
        for held in sorted(tr[RID].unique()) + [None]:
            keep = tr[RID] != held
            model = fit(tr[keep], cols)
            for j, k in enumerate(cols):
                coef.append(
                    dict(
                        model=name,
                        excluded=held or "none",
                        feature=k,
                        beta=model["beta_db"][j],
                        mean=model["log_mean"][j],
                        sd=model["log_sd"][j],
                        recordings=tr[keep][RID].nunique(),
                        train_n=int(keep.sum()),
                    )
                )
            if held is None:
                final[name] = model
            else:
                test = tr[~keep]
                oof.loc[test.index, name] = level(test, impact_gain(test, model))
    assert not oof.isna().any().any()
    write_json(
        out / "models.json",
        dict(frozen_table=P["base_sha256"], fit_recordings=sorted(tr[RID].unique()), models=final),
    )
    pd.DataFrame(coef).to_csv(out / "coefficients.csv", index=False)
    oof.to_csv(out / "oof_train.csv", index=False)
    oof_rows = []
    for name in MODELS:
        a = oof.assign(ae=(oof[Y] - oof[name]).abs()).groupby(RID).ae.mean()
        oof_rows.append(
            dict(
                model=name,
                macro_mae=a.mean(),
                pooled_mae=abs(oof[Y] - oof[name]).mean(),
                better_than_m0=int(
                    (a < oof.assign(base=(oof[Y] - oof.M0).abs()).groupby(RID).base.mean() - 1e-9).sum()
                ),
            )
        )
    pd.DataFrame(oof_rows).to_csv(out / "cv_summary.csv", index=False)
    print("Locked add-ons on 24 recordings", flush=True)


def predict(out):
    d = pd.read_csv(out / "inputs_200hz.csv")
    locked = json.loads((out / "models.json").read_text())
    assert set(locked["fit_recordings"]) == set(d[d.split == "Train"][RID])
    for name, model in locked["models"].items():
        gain = impact_gain(d, model)
        d[name] = level(d, gain)
        d[name + "_error"] = d[name] - d[Y]
        d[name + "_gain_db"] = gain
        d[name + "_impact_energy"] = d.impact_energy * np.exp(K * gain)
        d[name + "_native"] = level(d, impact_gain(d, model, "native_"))
        d[name + "_ready_ms"] = np.maximum(d.pair_delay_ms, P["window_ms"][name])
        cols = model["features"]
        if cols:
            vals = d[cols].values
            d[name + "_outside"] = (
                (vals < np.asarray(model["train_range_low"]) * (1 - 1e-10))
                | (vals > np.asarray(model["train_range_high"]) * (1 + 1e-10))
            ).any(1)
    assert abs(d.M0 - d.predicted_dba).max() < 1e-6
    d.to_csv(out / "event_predictions.csv", index=False)
    return d


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    prepare(OUT)
    train_addons(OUT)
    predict(OUT)
