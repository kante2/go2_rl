"""Frozen inference and metrics, including recording-cluster uncertainty and matched conditions."""

from scipy.stats import rankdata, wasserstein_distance
import torch

import json
import numpy as np
import pandas as pd
from common import FEATURES, OFFSET, SECTIONS, SEED, WALKING_MOTIONS, digest, write_json
import train_diffimpact as T
from diffimpact_model import DiffImpact

METRICS = [
    "mae_db",
    "rmse_db",
    "mse_db2",
    "r2",
    "pearson_r",
    "bias_db",
    "spearman_rho",
    "median_abs_db",
    "p95_abs_db",
    "within_1db_pct",
    "within_2db_pct",
    "within_3db_pct",
]
GAP = {"mae_db": 1, "rmse_db": 1, "r2": -1, "pearson_r": -1, "spearman_rho": -1}


def scores(obs, pred):
    y = np.asarray(obs, float)
    p = np.asarray(pred, float)
    n = len(y)
    assert n and np.isfinite(y).all() and np.isfinite(p).all()
    e = p - y
    a = np.abs(e)
    mse = np.mean(e**2)
    reasons = []
    if n < 2:
        reasons.append("fewer than two pairs")
    if np.ptp(y) == 0:
        reasons.append("constant measurement")
    if np.ptp(p) == 0:
        reasons.append("constant prediction")
    r = rho = np.nan
    if not reasons:
        r = np.corrcoef(y, p)[0, 1]
        rho = np.corrcoef(rankdata(y), rankdata(p))[0, 1]
    return dict(
        n_pairs=n,
        mae_db=a.mean(),
        rmse_db=np.sqrt(mse),
        mse_db2=mse,
        r2=1 - mse / y.var() if n >= 2 and np.ptp(y) > 0 else np.nan,
        pearson_r=r,
        bias_db=e.mean(),
        spearman_rho=rho,
        median_abs_db=np.median(a),
        p95_abs_db=np.percentile(a, 95),
        **{f"within_{d}db_pct": 100 * np.mean(a <= d) for d in (1, 2, 3)},
        undefined_reason=", ".join(reasons),
    )


def recording_scores(frame):
    return pd.DataFrame(
        [
            dict(recording_id=rid, motion=g.motion.iloc[0], **scores(g.measured_dba, g.predicted_dba))
            for rid, g in frame.groupby("recording_id")
        ]
    )


def summary(frame, rec=None):
    if rec is None:
        rec = recording_scores(frame)
    n = len(rec)
    return [
        dict(
            aggregation="pooled_pairs", n_recordings=n, **scores(frame.measured_dba, frame.predicted_dba)
        ),
        dict(
            aggregation="recording_macro",
            n_recordings=n,
            n_pairs=len(frame),
            **rec[METRICS].mean().to_dict(),
            undefined_reason="; ".join(
                f"{m}: {rec[m].isna().sum()} undefined recordings omitted"
                for m in METRICS
                if rec[m].isna().any()
            ),
        ),
    ]


def speed_bin(v):
    return np.where(
        pd.isna(v),
        "Unavailable",
        [f"{np.floor(x*10)/10:.1f}–{(np.floor(x*10)+1)/10:.1f}" if np.isfinite(x) else "" for x in v],
    )


def infer(out, policy):
    path = out / SECTIONS[policy]
    path.mkdir(exist_ok=True)
    stamp = out / "training/training_config.json"
    config = json.loads(stamp.read_text())
    train_hash = digest(stamp.read_bytes())
    models = []
    fingerprints = []
    for seed in config["seeds"]:
        ckpath = out / "training/checkpoints" / f"seed{seed}.pt"
        ck = torch.load(ckpath, map_location="cpu", weights_only=False)
        assert ck["fit_config_sha256"] == train_hash and ck["features"] == list(FEATURES)
        if models:
            np.testing.assert_array_equal(ck["feat_mu"], models[0][0]["feat_mu"])
            np.testing.assert_array_equal(ck["feat_sd"], models[0][0]["feat_sd"])
        model = DiffImpact(**ck["config"])
        T.load_state(model, ck["state"])
        model.eval()
        models.append((ck, model))
        fingerprints.append(digest(ckpath.read_bytes()))
    roster = pd.read_csv(out / "dataset/dataset_split.csv")
    rows = roster[roster.split == ("rl_test" if policy == "RL" else "controller_test")]
    assert set(rows.recording_id).isdisjoint(config["fit_recordings"])
    event_table = pd.read_csv(out / "cache/events.csv")
    frames = []
    for row in rows.itertuples():
        df = event_table[event_table.recording_id == row.recording_id].sort_values("pair_index").copy()
        d = T.load_pairs(out / "cache" / row.pair_cache, features=list(FEATURES))
        raw = d["feats"]
        np.testing.assert_allclose(
            df.measured_dba, T.level_window(d["audio"], models[0][1]) + OFFSET, atol=1e-6
        )
        estimates = []
        costs = []
        for ck, net in models:
            d["feats"] = ((raw - ck["feat_mu"]) / ck["feat_sd"]).astype(np.float32)
            with torch.no_grad():
                draws = T.evaluate(net, d, "cpu", use_feats=True, draws=8)["samples"]
                estimates.append(T.predicted_level(net, draws, weighting="A"))
                a = T.to_dev(d, "cpu")
                synth = net(a["td"], a["legs"], None, a["feats"], jitter=False)
                costs.append(net.impact_energy(synth, weighting="A").numpy())
        df["predicted_dba"] = 10 * np.log10(np.mean(10 ** (np.array(estimates) / 10), axis=0)) + OFFSET
        df["impact_cost_db"] = 10 * np.log10(np.mean(costs, axis=0) + 1e-20)
        df["error_db"] = df.predicted_dba - df.measured_dba
        df["absolute_error_db"] = df.error_db.abs()
        df["recording_command_speed"] = row.command_speed
        df["recording_command_yaw_rate"] = row.cmd_wz
        df["actual_speed_bin_mps"] = speed_bin(df.actual_speed_mps)
        frames.append(df)
    frame = pd.concat(frames, ignore_index=True)
    frame["ensemble_sha256"] = digest("|".join(fingerprints).encode())
    frame.to_csv(path / "event_predictions.csv", index=False)
    write_json(
        path / "inference.json",
        dict(
            training_config_sha256=train_hash,
            preprocessing_sha256=digest((out / "dataset/provenance.json").read_bytes()),
            feature_names=list(FEATURES),
            normalizer_sha256=digest(
                models[0][0]["feat_mu"].tobytes() + models[0][0]["feat_sd"].tobytes()
            ),
            target="A-weighted mean squared pressure, 0–80 ms after first touchdown",
            seed_ensemble="mean acoustic power",
            noise_seeds=list(range(1000, 1008)),
            seeds=config["seeds"],
            checkpoint_sha256=fingerprints,
            realizations=8,
            clip=False,
            spl_offset=OFFSET,
        ),
    )
    section_metrics(path, frame)


def section_metrics(path, frame):
    rec = recording_scores(frame)
    rec.to_csv(path / "recording_metrics.csv", index=False)
    pd.DataFrame(summary(frame, rec)).to_csv(path / "overall_metrics.csv", index=False)
    for group, file in [
        ("motion", "motion_metrics"),
        ("actual_speed_bin_mps", "velocity_metrics"),
        ("recording_command_speed", "command_velocity_metrics"),
    ]:
        rows = [dict(**{group: c}, **r) for c, g in frame.groupby(group) for r in summary(g)]
        if group == "motion":
            for missing in set(WALKING_MOTIONS) - set(frame.motion):
                for aggregation in ("pooled_pairs", "recording_macro"):
                    rows.append(
                        dict(
                            motion=missing,
                            aggregation=aggregation,
                            n_recordings=0,
                            n_pairs=0,
                            undefined_reason="No test recording for this motion",
                        )
                    )
            order = {name: i for i, name in enumerate(WALKING_MOTIONS)}
            rows.sort(key=lambda row: (order.get(row["motion"], len(order)), row["aggregation"]))
        pd.DataFrame(rows).to_csv(path / (file + ".csv"), index=False)
    residual = (
        frame.assign(predicted_bin_dba=2 * np.floor(frame.predicted_dba / 2))
        .groupby("predicted_bin_dba")
        .error_db
    )
    residual.agg(["count", "mean", "median", "std"]).to_csv(path / "residual_bins.csv")


def boot(frame, n=1000):
    rng = np.random.default_rng(SEED + (1 if frame.policy.iloc[0] == "Controller" else 0))
    groups = [g[["measured_dba", "predicted_dba"]].to_numpy() for _, g in frame.groupby("recording_id")]
    samples = []
    for _ in range(n):
        data = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        samples.append(scores(data[:, 0], data[:, 1]))
    return pd.DataFrame(samples)[METRICS]


def data_shift(out, frames, prefix=""):
    pairs = {
        "touchdown_speed_mps": "m/s",
        "relative_timing_ms": "ms",
        "actual_speed_mps": "m/s",
        "recorded_body_speed_mps": "m/s",
        "measured_dba": "dBA",
    }
    for side in ("front", "rear"):
        pairs[side + "_touchdown_speed_mps"] = "m/s"
        pairs[side + "_touchdown_offset_ms"] = "ms"
        for ft in FEATURES:
            if ft != "is_second":
                pairs[side + "_" + ft] = {"cmd_wz": "rad/s", "log_grf_impulse20": "log(N s)"}.get(
                    ft, "m" if ft in ("foot_x", "foot_y", "foot_z") else "m/s"
                )
    rows = []
    for f, unit in pairs.items():
        vs = [g[f].dropna().to_numpy() for g in frames]
        combined = np.concatenate(vs)
        if not len(combined):
            continue
        edges = np.histogram_bin_edges(combined, bins=30)
        hist = [np.histogram(v, edges)[0] / len(v) for v in vs if len(v)]
        both = all(len(v) for v in vs)
        for label, v in zip(SECTIONS, vs):
            rows.append(
                dict(
                    feature=f,
                    unit=unit,
                    policy=label,
                    n=len(v),
                    mean=v.mean() if len(v) else np.nan,
                    sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                    median=np.median(v) if len(v) else np.nan,
                    min=v.min() if len(v) else np.nan,
                    max=v.max() if len(v) else np.nan,
                    q25=np.percentile(v, 25) if len(v) else np.nan,
                    q75=np.percentile(v, 75) if len(v) else np.nan,
                    iqr=np.ptp(np.percentile(v, [25, 75])) if len(v) else np.nan,
                    wasserstein=wasserstein_distance(*vs) if both else np.nan,
                    overlap=np.minimum(*hist).sum() if both else np.nan,
                )
            )
    dest = out / SECTIONS["Controller"]
    pd.DataFrame(rows).to_csv(dest / (prefix + "distribution_shift.csv"), index=False)
    cats = []
    for key in ("foot_identity", "lead", "motion", "front_is_second", "rear_is_second"):
        freq = [g[key].value_counts(normalize=True) for g in frames]
        bins = sorted(set(freq[0].index) | set(freq[1].index))
        for i, g in enumerate(frames):
            for b in bins:
                cats.append(
                    dict(
                        feature=key,
                        category=b,
                        policy=g.policy.iloc[0],
                        count=(g[key] == b).sum(),
                        fraction=freq[i].get(b, 0),
                        overlap=sum(min(f.get(b, 0) for f in freq) for b in bins),
                    )
                )
    pd.DataFrame(cats).to_csv(dest / (prefix + "categorical_shift.csv"), index=False)


def match_conditions(out, frames):
    a, b = [f.reset_index(drop=True) for f in frames]
    results = []
    links = []
    for m in sorted(set(a.motion) & set(b.motion)):
        groups = [g[(g.motion == m)] for g in (a, b)]
        for g in groups:
            results += [
                dict(condition="shared_recording_motion", motion=m, policy=g.policy.iloc[0], **s)
                for s in summary(g)
            ]
        # Same walking direction; compare active events on common measured-speed support;
        # no replacement and no use of either acoustic outcome.
        va, vb = [
            g.loc[(g.command_speed >= 0.02) & g.actual_speed_mps.notna(), "actual_speed_mps"]
            for g in groups
        ]
        dist = np.abs(va.to_numpy()[:, None] - vb.to_numpy()[None, :])
        used_a = set()
        used_b = set()
        for k in np.argsort(dist, axis=None, kind="stable"):
            i, j = np.unravel_index(k, dist.shape)
            if dist[i, j] > 0.025:
                break
            if i not in used_a and j not in used_b:
                used_a.add(i)
                used_b.add(j)
                links.append((va.index[i], vb.index[j], dist[i, j], m))
        exact = set(groups[0].recording_command_speed.round(2)) & set(
            groups[1].recording_command_speed.round(2)
        )
        for v in sorted(exact):
            for g in groups:
                h = g[g.recording_command_speed.round(2) == v]
                results += [
                    dict(condition=f"same_command_{v:.2f}_mps", motion=m, policy=g.policy.iloc[0], **s)
                    for s in summary(h)
                ]
    paired = []
    matchrows = []
    for i, j, d, m in links:
        rr = a.loc[i]
        cc = b.loc[j]
        matchrows.append(
            dict(
                motion=m,
                rl_recording=rr.recording_id,
                rl_pair=rr.pair_index,
                rl_speed=rr.actual_speed_mps,
                controller_recording=cc.recording_id,
                controller_pair=cc.pair_index,
                controller_speed=cc.actual_speed_mps,
                speed_difference_mps=d,
            )
        )
    if links:
        for g, ids in zip((a, b), zip(*[(i, j) for i, j, d, m in links])):
            subset = g.loc[list(ids)]
            paired.append(subset)
            results += [
                dict(
                    condition="matched_actual_speed_0.025_mps",
                    motion="+".join(sorted(set(subset.motion))),
                    policy=subset.policy.iloc[0],
                    **s,
                )
                for s in summary(subset)
            ]
    pd.DataFrame(matchrows).to_csv(out / "comparison/matched_speed_pairs.csv", index=False)
    pd.DataFrame(results).to_csv(out / "comparison/matched_condition_metrics.csv", index=False)
    return paired


def evaluate_training_support(dest, training, frames):
    # Evaluate exactly the contact velocities and timing used by the physical model.
    # Bounds are descriptive and never used to clip or adjust predictions.
    columns = ["front_touchdown_speed_mps", "rear_touchdown_speed_mps", "relative_timing_ms"]
    rows = []
    bounds = []
    for definition, quantiles in [("full_range", (0, 1)), ("central_98pct", (0.01, 0.99))]:
        lower, upper = (training[columns].quantile(q) for q in quantiles)
        for feature in columns:
            bounds.append(
                dict(range=definition, feature=feature, low=lower[feature], high=upper[feature])
            )
        for frame in frames:
            inside = (frame[columns].ge(lower) & frame[columns].le(upper)).all(axis=1)
            for name, subset in [("inside", frame[inside]), ("outside", frame[~inside])]:
                if subset.empty:
                    rows.append(
                        dict(
                            policy=frame.policy.iloc[0],
                            range=definition,
                            support=name,
                            n_pairs=0,
                            n_recordings=0,
                        )
                    )
                else:
                    rows.append(
                        dict(
                            policy=frame.policy.iloc[0],
                            range=definition,
                            support=name,
                            n_recordings=subset.recording_id.nunique(),
                            **scores(subset.measured_dba, subset.predicted_dba),
                        )
                    )
    pd.DataFrame(bounds).to_csv(dest / "training_feature_bounds.csv", index=False)
    pd.DataFrame(rows).to_csv(dest / "feature_support_metrics.csv", index=False)


def compare(out):
    dest = out / "comparison"
    dest.mkdir(exist_ok=True)
    frames = [pd.read_csv(out / s / "event_predictions.csv") for s in SECTIONS.values()]
    fingerprints = set(pd.concat(frames).ensemble_sha256)
    if len(fingerprints) != 1:
        raise ValueError("Sections used different ensembles")
    for frame in frames:
        section_metrics(out / SECTIONS[frame.policy.iloc[0]], frame)
    perf = []
    gaps = []
    pooled = []
    rep = []
    for g in frames:
        p = scores(g.measured_dba, g.predicted_dba)
        pooled.append(p)
        draw = boot(g)
        rep.append(draw)
        for k in METRICS:
            lo, hi = draw[k].quantile([0.025, 0.975])
            perf.append(
                dict(
                    policy=g.policy.iloc[0],
                    metric=k,
                    value=p[k],
                    low95=lo,
                    high95=hi,
                    n_pairs=len(g),
                    n_recordings=g.recording_id.nunique(),
                )
            )
    for k, sign in GAP.items():
        lo, hi = (sign * (rep[1][k] - rep[0][k])).quantile([0.025, 0.975])
        gaps.append(
            dict(
                metric=k,
                rl=pooled[0][k],
                controller=pooled[1][k],
                gap=sign * (pooled[1][k] - pooled[0][k]),
                low95=lo,
                high95=hi,
            )
        )
    pd.DataFrame(perf).to_csv(dest / "performance_comparison.csv", index=False)
    pd.DataFrame(gaps).to_csv(dest / "generalization_gap.csv", index=False)
    data_shift(out, frames)
    if (out / "cache/events.csv").is_file():
        training = pd.read_csv(out / "cache/events.csv").query("split=='train'")
        data_shift(out, [training, frames[1]], prefix="rl_train_reference_")
        evaluate_training_support(dest, training, frames)
    match_conditions(out, frames)
    matched = pd.read_csv(dest / "matched_condition_metrics.csv").query("aggregation=='pooled_pairs'")
    conditional = []
    for (c, m), g in matched.groupby(["condition", "motion"]):
        v = g.set_index("policy")
        for k, sign in GAP.items():
            conditional.append(
                dict(
                    condition=c,
                    motion=m,
                    metric=k,
                    rl=v.loc["RL", k],
                    controller=v.loc["Controller", k],
                    gap=sign * (v.loc["Controller", k] - v.loc["RL", k]),
                )
            )
    pd.DataFrame(conditional).to_csv(dest / "matched_condition_gap.csv", index=False)
