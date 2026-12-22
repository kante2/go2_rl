"""Post-hoc feature checks. Not part of the primary sign-flip families."""

from stats6 import *


def supplement(out):
    rng = np.random.default_rng(P["seed"])

    def weights(n):
        return rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"]) / n

    assoc_rows = []
    means = []
    pairs = pd.read_csv(FILES[1]).query("scale==1")
    for w, d in tables(out):
        g = d[d.complete & (d.source == "original")].copy()
        for role in ROLES:
            g[role] = g[["work__" + role + "_" + k for k in JOINTS]].sum(1)
        g["total"] = g[ROLES].sum(axis=1)
        g["rear_share"] = g.landing_rear / (g.landing_rear + g.landing_front)
        g["rear_minus_front"] = g.landing_rear - g.landing_front
        cols = [
            "total",
            "landing_front",
            "landing_rear",
            "rear_share",
            "rear_minus_front",
            "jump__landing_rear_hip",
            "work__landing_rear_thigh",
            "work__landing_rear_calf",
        ]
        for scope, h in scopes(g).items():
            stats, _ = assoc(h, cols, CONTROL, [RID, DIAG], TARGET, weights)
            assoc_rows.extend(dict(scope=scope, window=w, method="within", n=len(h), **s) for s in stats)
            if scope != "Focus":
                continue
            p = pairs[pairs[RID].isin(h[RID])]
            a, b = paired(h, p)
            sub = a[cols + TARGET] - b[cols + TARGET]
            sub[RID] = a[RID]
            stats, _ = assoc(sub, cols, [], [RID], TARGET, weights)
            assoc_rows.extend(
                dict(scope=scope, window=w, method="paired", n=len(sub), **s) for s in stats
            )
            for k in cols:
                r = sub.groupby(RID)[k].mean()
                lo, hi = np.percentile(weights(len(r)) @ r.values, [2.5, 97.5])
                means.append(
                    dict(
                        window=w,
                        feature=k,
                        left=a.groupby(RID)[k].mean().mean(),
                        right=b.groupby(RID)[k].mean().mean(),
                        delta=r.mean(),
                        positive=(r > 0).sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(assoc_rows).to_csv(out / "exploratory_correlations.csv", index=False)
    pd.DataFrame(means).to_csv(out / "exploratory_means.csv", index=False)


if __name__ == "__main__":
    supplement(OUT)
