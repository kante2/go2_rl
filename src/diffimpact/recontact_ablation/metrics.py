"""Pair-preserving recording-cluster intervals; macro rank correlations stay within a recording."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BOOT = 1000
SEED = 1026
COLUMNS = [
    "mae_db",
    "rmse_db",
    "bias_db",
    "p95_abs_db",
    "mean_shortfall_db",
    "mean_excess_db",
    "overprediction_pct",
    "within_record_rho",
    "impact_within_record_rho",
]


def rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def event_stats(errors):
    absolute = np.abs(errors)
    return [
        absolute.mean(),
        np.sqrt((errors**2).mean()),
        errors.mean(),
        np.percentile(absolute, 95),
        np.maximum(-errors, 0).mean(),
        np.maximum(errors, 0).mean(),
        100 * np.mean(errors > 0),
    ]


def metric_tables(frame, windows):
    summary = []
    individual = []
    for policy, group in frame.groupby("policy"):
        positive = group.recontact_count > 0
        subsets = {
            "all": group,
            "confirmed": group[positive],
            "no_confirmed": group[~positive],
            "uncertain_sensor": group[group.sensor_ambiguous],
            "loud": group[group.loud],
            "other_level": group[~group.loud],
            "confirmed_loud": group[positive & group.loud],
            "confirmed_other": group[positive & ~group.loud],
        }
        for subset, g in subsets.items():
            groups = list(g.groupby("recording_id", sort=True))
            count = len(groups)
            rng = np.random.default_rng(SEED)
            # Resample the recordings that contribute to each stated estimand.
            selections = rng.integers(count, size=(N_BOOT, count)) if count >= 2 else []
            for window in windows:
                errs = []
                ranks = []
                for rid, rec in groups:
                    y = rec[f"measured_{window}_dba"].to_numpy()
                    err = np.stack([rec[f"{v}_{window}_error_db"] for v in ("a", "b")])
                    rank = np.array(
                        [
                            [rho(y, rec[f"{v}_{window}_dba"]), rho(y, rec[f"{v}_{window}_impact_db"])]
                            for v in ("a", "b")
                        ]
                    )
                    errs.append(err)
                    ranks.append(rank)
                    ivals = np.array([event_stats(e) for e in err])
                    ab = np.concatenate((ivals, rank), axis=1)
                    for j, k in enumerate(COLUMNS):
                        individual.append(
                            dict(
                                policy=policy,
                                subset=subset,
                                window=window,
                                recording_id=rid,
                                n=len(rec),
                                metric=k,
                                a=ab[0, j],
                                b=ab[1, j],
                                delta=ab[1, j] - ab[0, j],
                                undefined_reason=(
                                    "fewer than two pairs or constant series"
                                    if not np.isfinite(ab[:, j]).all()
                                    else ""
                                ),
                            )
                        )
                data = dict(policy=policy, subset=subset, window=window, n_pairs=len(g), n_recordings=count)
                if not count:
                    for k in COLUMNS:
                        summary.append(
                            dict(
                                **data,
                                metric=k,
                                reason="no pairs in stratum",
                                bootstrap_valid=0,
                                n_valid_recordings=0,
                            )
                        )
                    continue
                ranks = np.stack(ranks)

                def calc(ids):
                    event = np.concatenate([errs[i] for i in ids], axis=1)
                    # For each rank metric keep identical eligible recording IDs for A and B.
                    sub = ranks[ids]
                    common = np.isfinite(sub).all(axis=1)
                    valid = common.sum(axis=0)
                    means = np.where(common[:, None, :], sub, 0).sum(axis=0) / np.where(
                        valid, valid, np.nan
                    )
                    return np.concatenate(([event_stats(e) for e in event], means), axis=1)

                ab = calc(np.arange(count))
                both = np.isfinite(ranks).all(axis=1).sum(axis=0)
                boot = np.array([np.diff(calc(ids), axis=0)[0] for ids in selections])
                for j, k in enumerate(COLUMNS):
                    valid = count if j < 7 else int(both[j - 7])
                    estimates = boot[:, j] if count >= 2 else np.empty(0)
                    estimates = estimates[np.isfinite(estimates)]
                    ci = (
                        np.quantile(estimates, [0.025, 0.975])
                        if valid >= 2 and len(estimates)
                        else [np.nan, np.nan]
                    )
                    reason = (
                        ""
                        if valid >= 2
                        else (
                            "only one contributing recording"
                            if valid == 1
                            else "no recording with two nonconstant series"
                        )
                    )
                    summary.append(
                        dict(
                            **data,
                            metric=k,
                            a=ab[0, j],
                            b=ab[1, j],
                            delta=ab[1, j] - ab[0, j],
                            low95=ci[0],
                            high95=ci[1],
                            n_valid_recordings=valid,
                            bootstrap_valid=len(estimates),
                            reason=reason,
                        )
                    )
    return pd.DataFrame(summary), pd.DataFrame(individual)
