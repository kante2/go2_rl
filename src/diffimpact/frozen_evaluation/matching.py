"""Optimal bipartite matching using only kinematics and diagonal identifiers."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from inputs import F, R, T, V, RID, P, common


def matching(d, out):
    rng = np.random.default_rng(P["seed"])
    tr = d[d.split == "Train"]
    cp = P["calipers"]
    cols = [V, F, R, T]
    limits = np.array(
        [
            cp["speed"],
            cp["foot_train_sd"] * tr[F].std(),
            cp["foot_train_sd"] * tr[R].std(),
            cp["delay_ms"],
        ]
    )
    common.write_json(out / "matching_limits.json", dict(zip(cols, limits.tolist())))
    rl, cc = [
        d[(d.split == s) & (d.motion == "Forward") & (d.command_speed >= 0.02) & d[V].notna()]
        for s in ("RL", "Controller")
    ]
    diff = (rl[cols].values[:, None, :] - cc[cols].values[None, :, :]) / limits
    same = rl.foot_identity.values[:, None] == cc.foot_identity.values
    balances = []
    summaries = []
    pairs = []
    for label, k in [("speed", 1), ("physical", 4)]:
        ok = same & (np.abs(diff[:, :, :k]).max(2) <= 1)
        cost = np.where(ok, np.linalg.norm(diff[:, :, :k], axis=2), 1e6)
        # Remove only isolated columns before solving. Keep their recording
        # IDs in the cluster resampling population.
        pool = np.flatnonzero(ok.any(0))

        def solve(a, b):
            mat = cost[np.ix_(a, b)]
            i, j = linear_sum_assignment(mat)
            keep = mat[i, j] < 1e6
            return a[i[keep]], b[j[keep]]

        a, b = solve(np.arange(len(rl)), pool)
        assert len(set(a)) == len(set(b)) == len(a)
        left, right = rl.iloc[a], cc.iloc[b]
        for stage, u, w in [("before", rl, cc), ("after", left, right)]:
            for col in cols:
                delta = w[col].mean() - u[col].mean()
                sd = np.sqrt((rl[col].var() + cc[col].var()) / 2)
                balances.append(
                    dict(
                        match=label,
                        stage=stage,
                        feature=col,
                        rl=u[col].mean(),
                        controller=w[col].mean(),
                        delta=delta,
                        smd=delta / sd if sd else np.nan,
                    )
                )
        pair = pd.DataFrame(
            dict(match=label, match_id=[f"{label}_{j}" for j in range(len(a))], distance=cost[a, b])
        )
        for name, g in [("rl", left), ("controller", right)]:
            for col in [
                RID,
                "event_id",
                "foot_identity",
                *cols,
                "measured_dba",
                "predicted_dba",
                "error_db",
            ]:
                pair[name + "_" + col] = g[col].values
            d.loc[g.index, "match_" + label] = pair.match_id.values
        for col in cols:
            pair["delta_" + col] = pair["controller_" + col] - pair["rl_" + col]

        def values(g):
            return g[["measured_dba", "predicted_dba", "error_db", "absolute_error_db"]].to_numpy()

        y, z = values(rl), values(cc)
        names = ["delta_measured", "delta_predicted", "delta_residual", "delta_mae"]
        pair[names] = z[b] - y[a]
        pairs.append(pair)
        summary = dict(
            match=label,
            n=len(a),
            rl_eligible=len(rl),
            controller_eligible=len(cc),
            rl_unmatched=len(rl) - len(a),
            controller_unmatched=len(cc) - len(a),
            rl_rate=len(a) / len(rl),
            controller_rate=len(b) / len(cc),
            rl_recordings=left[RID].nunique(),
            controller_recordings=right[RID].nunique(),
            mae_rl=left.absolute_error_db.mean(),
            mae_controller=right.absolute_error_db.mean(),
            bias_rl=left.error_db.mean(),
            bias_controller=right.error_db.mean(),
        )

        def samples(g, ix):
            code, groups = pd.factorize(g[RID])
            n = len(groups)
            weights = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"])
            return (np.repeat(ix, w[code[ix]]) for w in weights)

        draws = []
        for x1, x2 in zip(samples(rl, np.arange(len(rl))), samples(cc, pool)):
            i, j = solve(x1, x2)
            if len(i):
                draws.append((z[j] - y[i]).mean(0))
        summary["valid_replicates"] = len(draws)
        for n, col in enumerate(names):
            summary[col] = pair[col].mean()
            summary[col + "_lo"], summary[col + "_hi"] = (
                np.percentile(np.asarray(draws)[:, n], [2.5, 97.5]) if draws else [np.nan] * 2
            )
        summaries.append(summary)
    pd.concat(pairs).to_csv(out / "matched_event_pairs.csv", index=False)
    pd.DataFrame(balances).to_csv(out / "matching_balance.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "matched_condition_metrics.csv", index=False)
    d.to_csv(out / "event_predictions.csv", index=False)
    return pd.DataFrame(summaries)
