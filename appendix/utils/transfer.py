from utils.stats import *
from utils.source import primary
from utils.extra import extra
from itertools import combinations


def describe(g):
    return dict(
        recordings=g.recording_id.nunique(),
        **sample(g),
        centered_rho=sample(centered(g))["spearman"],
        **interval(g),
        actual_mps=g.actual_speed_mps.mean(),
        command_mps=g.command_speed.mean(),
        contact_mps=g.touchdown_speed_mps.mean()
    )


def sixth():
    d = primary()
    audit, add, pe_test = extra()
    save(6, "pe_external", pe_test)
    save(
        6,
        "pe_external_performance",
        [dict(model="PE", policy=k, **describe(g)) for k, g in pe_test.groupby("policy")],
    )
    save(6, "synchronization", audit)
    save(6, "external", add)
    d = pd.concat([d, add[d.columns]], ignore_index=True)
    assert not d.duplicated(["model", "event_id"]).any()
    d["cohort"] = np.where(d.policy.isin(["RL", "Controller"]), "Primary", "External")
    d["bin"] = np.floor(d.actual_speed_mps * 10) / 10
    save(6, "events", d)
    rows = []
    matches = []
    ranks = []
    gaps = []
    for (model, cohort), z in d.groupby(["model", "cohort"]):
        ctx = dict(model=model, cohort=cohort)
        f = z[z.motion == "Forward"]
        shared = f.groupby("bin").policy.nunique()
        common = f[f.bin.isin(shared[shared == z.policy.nunique()].index)]
        for scope, g in [("All", z), ("Forward", f), ("Common", common)]:
            scores_by_policy = {}
            for policy, t in g.groupby("policy"):
                r = describe(t)
                rows.append(dict(**ctx, scope=scope, policy=policy, **r))
                scores_by_policy[policy] = r
            if cohort == "Primary" and len(scores_by_policy) == 2:
                a, b = [scores_by_policy[i] for i in ["Controller", "RL"]]
                gaps.append(
                    dict(
                        **ctx,
                        scope=scope,
                        rl_n=b["n"],
                        controller_n=a["n"],
                        **{
                            k: a[k] - b[k]
                            for k in [
                                "mae",
                                "rmse",
                                "bias",
                                "spearman",
                                "centered_rho",
                                "within1_pct",
                                "within2_pct",
                            ]
                        }
                    )
                )
        for speed, g in common.groupby("bin"):
            for policy, t in g.groupby("policy"):
                matches.append(
                    dict(
                        **ctx,
                        lower=speed,
                        upper=speed + 0.1,
                        policy=policy,
                        measured=t.measured_dba.median(),
                        predicted=t.predicted_dba.median(),
                        **describe(t)
                    )
                )
        # All policies contribute to the same bins, independent of the number of touchdowns.
        for mode, g in [("All", z), ("Forward", f), *common.groupby("bin")]:
            med = g.groupby("policy")[["measured_dba", "predicted_dba"]].median()
            for p, q in combinations(med.index, 2):
                x, y = med.loc[p] - med.loc[q]
                ranks.append(
                    dict(
                        **ctx,
                        scope=str(mode),
                        policy_a=p,
                        policy_b=q,
                        delta_gt=x,
                        delta_pred=y,
                        correct=int(x * y > 0) if x else np.nan
                    )
                )
    mt = pd.DataFrame(matches)
    save(6, "matched_bins", mt)
    save(6, "performance", rows)
    save(6, "gap", gaps)
    ra = pd.DataFrame(ranks)
    ra["type"] = np.where(ra.scope.isin(["All", "Forward"]), ra.scope, "Matched")
    save(6, "comparisons", ra)
    group = ["model", "cohort", "type"]
    result = ra.groupby(group).correct.agg(correct="sum", total="count", accuracy="mean").reset_index()
    result["accuracy_pct"] = 100 * result.accuracy
    save(6, "ranking", result)
    std = (
        mt.groupby(["model", "cohort", "policy"])[
            ["mae", "rmse", "bias", "actual_mps", "measured", "predicted"]
        ]
        .mean()
        .reset_index()
    )
    save(6, "equal_bins", std)
