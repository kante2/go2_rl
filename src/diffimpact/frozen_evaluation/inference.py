"""Deploy the unmodified QPace ensemble, independently reconstruct member outputs."""

import copy
import io
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit
from scipy.spatial import cKDTree
from inputs import common, P, checkpoint, F, R, M, X, RID, git, DiffImpactStepNoise


def db(e):
    return 118 + 10 * np.log10(e)


def energy(l):
    return 10 ** ((l - 118) / 10)


def members(model, legs, v, offset):
    """Independent interpolation of each seed for numerical parity."""
    result = np.zeros((len(legs), 3))
    for s in range(3):
        for foot in range(4):
            idx = legs == foot
            m, t, a, b, a0 = [
                float(getattr(model, k)[s, foot]) for k in ("log_m", "tau_raw", "alpha", "beta", "logA0")
            ]
            ratio = v[idx] / model.v_ref
            tau0 = model.tau_min + model.tau_span * expit(t)
            tau = np.clip(tau0 * ratio ** (-b), model.tau_min, model.tau_min + model.tau_span)
            lut = RegularGridInterpolator(
                (model.offset_grid.numpy(), model.log_tau_grid.numpy()),
                model.logK[s, foot].numpy(),
                bounds_error=False,
                fill_value=None,
            )
            result[idx, s] = (np.exp(2 * m) * ratio ** (2 * a) + np.exp(2 * a0)) * np.exp(
                lut((offset[idx], np.log(tau)))
            )
    return result


def support(d, out):
    tr = d[d.split == "Train"]
    levels = ["Central", "Tail", "Extrapolation"]
    codes = {}
    bounds = []
    for k in [M, "maximum_speed_mps", *X]:
        lo, l, h, hi = tr[k].quantile([0, 0.01, 0.99, 1])
        bounds.append(dict(feature=k, minimum=lo, p01=l, p99=h, maximum=hi))
        codes[k] = np.where(~d[k].between(lo, hi), 2, np.where(d[k].between(l, h), 0, 1))
        d["support_" + k] = np.take(levels, codes[k])
    d["region"] = np.take(levels, np.maximum.reduce([codes[k] for k in X]))
    pd.DataFrame(bounds).to_csv(out / "training_feature_bounds.csv", index=False)
    for diag, g in d.groupby("foot_identity"):
        z = tr[tr.foot_identity == diag][X]
        dist = cKDTree(((z - z.mean()) / z.std()).values).query(
            ((g[X] - z.mean()) / z.std()).values, k=2
        )[0]
        d.loc[g.index, "distance"] = np.where(g.split == "Train", dist[:, 1], dist[:, 0])
    cut = d.loc[d.split == "Train", "distance"].quantile([0.5, 0.95, 0.99])
    d["sparsity"] = pd.cut(
        d.distance, [-np.inf, *cut, np.inf], labels=["<=P50", "P50-95", "P95-99", ">P99"]
    )
    q = tr.measured_dba.quantile([0.5, 0.9, 0.95]).to_numpy()
    d["impact_class"] = pd.cut(
        d.measured_dba, [-np.inf, *q[1:], np.inf], right=False, labels=["normal", "high", "extreme"]
    )
    d["loud"] = d.measured_dba >= q[1]
    d["false_quiet"] = d.loud & (d.predicted_dba <= q[0])
    d["cost_false_quiet"] = d.loud & (d.cost_equivalent_total_dba <= q[0])
    common.write_json(
        out / "training_thresholds.json",
        dict(distance_p50_p95_p99=cut.tolist(), dba_p50_p90_p95=q.tolist()),
    )
    return d


@torch.inference_mode()
def predict(out):
    model, cfg = checkpoint(out)
    d = pd.read_csv(out / "event_inputs.csv")
    raw = np.stack(
        [d[[s + "_" + f for f in model.features]].values for s in ("front", "rear")], 1
    ).astype("float32")
    x = torch.from_numpy(raw.reshape(-1, len(model.features)))
    legs = torch.tensor(d[["front_id", "rear_id"]].values.ravel(), dtype=torch.long)
    offsets = torch.tensor(
        d[["front_touchdown_offset_ms", "rear_touchdown_offset_ms"]].values.ravel() / 1000,
        dtype=torch.float32,
    )
    assert torch.isfinite(x).all() and offsets.min() >= 0 and offsets.max() <= 0.080001
    y = model.foot_energy(x, legs, offsets)
    speed = d[[F, R]].values.ravel()
    np.testing.assert_allclose(y["contact_speed"], speed, atol=1e-6)
    member = members(model, legs.numpy(), speed, offsets.numpy())
    np.testing.assert_allclose(db(member.mean(1)), db(y["energy"].numpy()), atol=0.0001, rtol=0)
    foot = y["energy"].numpy().reshape(-1, 2).astype(float)
    pair = member.reshape(-1, 2, 3).sum(1)
    e = foot.sum(1)
    bg = d.background_energy
    for s in range(3):
        d[f"seed{s}_impact_dba"] = db(pair[:, s])
        d[f"seed{s}_total_dba"] = db(pair[:, s] + bg.to_numpy())
    d["ensemble_std_db"] = db(pair).std(1, ddof=1)
    d["mean_db_prediction"] = db(pair + bg.to_numpy()[:, None]).mean(1)
    d["ood_score"] = y["ood"].reshape(-1, 2).sum(1).numpy()
    d["impact_energy"] = e
    d["impact_prediction_dba"] = db(e)
    d["predicted_dba"] = db(e + bg)
    d["background_dba"] = db(bg)
    sub = energy(d.measured_dba) - energy(d.pre_dba)
    d["impact_measured_dba"] = db(sub.where(sub > 0))
    d["impact_error_db"] = d.impact_prediction_dba - d.impact_measured_dba
    d["error_db"] = d.predicted_dba - d.measured_dba
    d["absolute_error_db"] = d.error_db.abs()
    d["maximum_speed_mps"] = d[[F, R]].max(axis=1)
    for i, side in enumerate(["front", "rear"]):
        d[side + "_std_db"] = y["db_std"].numpy()[i::2]
        d[side + "_energy"] = foot[:, i]
        d[side + "_impulse20"] = np.exp(d[side + "_log_grf_impulse20"])
    for i, name in enumerate(["first", "second"]):
        for k in ["foot", "touchdown_speed_mps"]:
            d[name + "_" + k] = np.where(d.lead == ["front", "rear"][i], d["front_" + k], d["rear_" + k])
    # A single synthetic batch slot per event. This is the pair's additive
    # contribution to the sum of step costs, not a replay of the online tracker.
    c = cfg["noise_cost"]
    tracker = DiffImpactStepNoise(
        len(d),
        "cpu",
        model=model,
        **{k: c[k] for k in ("uncertainty_k", "uncertainty_max_db", "foot_floor_db")},
    )
    idx = torch.arange(len(d)).repeat_interleave(2)
    ready = torch.zeros(len(d), 4, dtype=torch.bool)
    feats = torch.zeros(len(d), 4, x.shape[-1])
    off = torch.zeros(len(d), 4)
    ready[idx, legs] = True
    feats[idx, legs] = x
    off[idx, legs] = offsets
    tracker.begin_step()
    tracker.add_touchdowns(ready, feats, off)
    cost_e = tracker.end_step()["energy"].numpy().astype(float)
    penalized = foot * 10 ** (
        np.minimum(c["uncertainty_k"] * y["db_std"].numpy().reshape(-1, 2), c["uncertainty_max_db"]) / 10
    )
    floor = tracker.foot_floor_energy
    np.testing.assert_allclose(cost_e, np.maximum(penalized, floor).sum(1), rtol=1e-6)
    d["floored_feet"] = (penalized < floor).sum(1)
    d["floor_only_dba"] = db(np.maximum(foot, floor).sum(1) + bg)
    d["penalty_only_dba"] = db(penalized.sum(1) + bg)
    d["cost_equivalent_total_dba"] = db(cost_e + bg)
    d["cost_energy"] = cost_e
    d["pair_cost_contribution"] = cost_e / (
        cfg["step_dt"] * 10 ** (cfg["noise_condition"]["reference_db"] / 10)
    )
    d["actual_online_step_cost"] = np.nan
    d["quality_flags"] = [
        "|".join(
            x
            for x, b in [
                ("pre>=total", p >= m),
                ("clipped", z > 0),
                ("onset>6ms", abs(a) > 6),
                ("gap>10ms", g > 10),
                ("missing_state", n > 0),
            ]
            if b
        )
        or "ok"
        for p, m, z, a, g, n in zip(
            d.pre_dba, d.measured_dba, d.clipped_samples, d.onset_ms, d.max_gap_ms, d.missing_values
        )
    ]
    tr = d.split == "Train"
    stats = pd.DataFrame(
        {
            "feature": model.features,
            "recovered_mu": raw[tr].reshape(-1, 12).mean(0),
            "table_mu": model.mu[0].numpy(),
            "recovered_sd": raw[tr].reshape(-1, 12).std(0),
            "table_sd": model.sd[0].numpy(),
        }
    )
    stats.to_csv(out / "feature_check.csv", index=False)
    rec = pd.read_csv(
        io.BytesIO(
            git(
                "show",
                P["reference_commit"]
                + ":plots/prediction/results/diffimpact_recontact_ablation/data/recontact_events.csv",
            )
        )
    )
    ids = rec[rec.status == "confirmed"].merge(d, on=[RID, "pair_index"])
    assert np.allclose(ids.pair_onset_s, ids.touchdown_timestamp_s, rtol=0, atol=0.0001)
    d["confirmed_recontact"] = d.event_id.isin(ids.event_id)
    d = support(d, out)
    d.to_csv(out / "event_predictions.csv", index=False)
    return d
