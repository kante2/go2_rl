"""Pair diagonals without outcomes. Report common support and remaining imbalance."""

from study import *
from scipy.optimize import linear_sum_assignment


def match(g, scale, seconds=None):
    limits = np.array(P["calipers"]) * scale
    a = g[g[DIAG] == D1].sort_values(ID)
    b = g[g[DIAG] == D2].sort_values(ID)
    delta = (a[X].values[:, None, :] - b[X].values[None, :, :]) / limits
    dist = np.sum(delta**2, axis=-1)
    ok = (abs(delta) <= 1 + 1e-8).all(axis=-1)
    if seconds is not None:
        ok &= abs(a.time_s.values[:, None] - b.time_s.values[None, :]) <= seconds
    i, j = linear_sum_assignment(np.where(ok, dist, (len(X) + 1) * (len(g) + 1)))
    keep = ok[i, j]
    i, j = i[keep], j[keep]
    return pd.DataFrame(dict(left=a[ID].values[i], right=b[ID].values[j], distance=np.sqrt(dist[i, j])))


def by_rec(d):
    gs = dict(Train=d[d.split == "Train"], **scopes(d))
    return {s: set(g[RID]) for s, g in gs.items()}


def analyze(out):
    d = pd.read_csv(out / "event_predictions.csv")
    rng = np.random.default_rng(P["seed"])
    groups = by_rec(d)
    cols = [
        *X,
        *W,
        "context_-50_0",
        "context_25_50",
        "context_80_150",
        Y,
        *S,
        *MODELS,
        *[m + "_L25_50" for m in P["models"]],
    ]
    rows = []
    cover = []
    balances = []
    results = []
    assoc = []
    unmatched = []
    for scale in P["scales"]:
        for rid, g in d.groupby(RID):
            z = match(g[[ID, DIAG, *X]], scale)
            z[RID] = rid
            z["scale"] = scale
            rows.append(z)
            cover.append(
                dict(
                    recording_id=rid,
                    scale=scale,
                    n_left=sum(g[DIAG] == D1),
                    n_right=sum(g[DIAG] == D2),
                    matches=len(z),
                )
            )
    cov = pd.DataFrame(cover)
    cov.to_csv(out / "match_coverage.csv", index=False)
    p = pd.concat(rows, ignore_index=True)
    a = d.set_index(ID).loc[p.left].reset_index(drop=True)
    b = d.set_index(ID).loc[p.right].reset_index(drop=True)
    assert (a[RID] == b[RID]).all() and (a[DIAG] == D1).all() and (b[DIAG] == D2).all()
    p[cols] = a[cols] - b[cols]
    p["clean"] = a.sensor_clean & b.sensor_clean
    p["time_gap_s"] = abs(a.time_s - b.time_s)
    p["both_recovered"] = (a[S[0]] + a[S[1]] > 0) & (b[S[0]] + b[S[1]] > 0)
    p.to_csv(out / "matched_pairs.csv", index=False)
    for scope, ids in groups.items():
        group = d[d[RID].isin(ids)]
        u = group.groupby([RID, DIAG])[cols].mean().unstack()
        diff = (u.xs(D1, level=1, axis=1) - u.xs(D2, level=1, axis=1)).dropna()
        for k in cols:
            unmatched.append(dict(scope=scope, metric=k, recordings=len(diff), delta=diff[k].mean()))
        for scale in P["scales"]:
            z = p[(p.scale == scale) & p[RID].isin(ids)]
            for scenario, h in [
                ("main", z),
                ("clean", z[z.clean]),
                ("exact_delay", z[z[X[2]].abs() < 1e-6]),
                ("near_time", z[z.time_gap_s <= 1]),
            ]:
                avg = h.groupby(RID)[cols].mean()
                n = len(avg)
                if not n:
                    continue
                weights = rng.multinomial(n, np.ones(n) / n, size=P["boot"]) / n
                for k in cols:
                    v = avg[k]
                    results.append(
                        dict(
                            scope=scope,
                            scale=scale,
                            scenario=scenario,
                            n=len(h),
                            recordings=n,
                            metric=k,
                            delta=v.mean(),
                            positive=int((v > 0).sum()),
                            **metrics.interval(weights @ v.values)
                        )
                    )
            if not len(z):
                continue
            for k in X:
                sd = np.sqrt(group.groupby(DIAG)[k].var().mean())
                balances.append(
                    dict(
                        scope=scope,
                        scale=scale,
                        feature=k,
                        before=diff[k].mean() / sd,
                        after=z.groupby(RID)[k].mean().mean() / sd,
                        mean_abs=z[k].abs().mean(),
                        max_abs=z[k].abs().max(),
                    )
                )
            # Remove recording level and rank both sides within recording, then pool.
            rank = z.groupby(RID)[[*S, "L25_50"]].rank(pct=True)
            rank -= rank.groupby(z[RID]).transform("mean")
            n = rank.groupby(z[RID]).ngroups
            weights = rng.multinomial(n, np.ones(n) / n, size=P["boot"])
            for k in S:
                r = rank[k]
                v = rank.L25_50
                stats = pd.DataFrame({"rr": r * r, "vv": v * v, "rv": r * v}).groupby(z[RID]).sum()

                def rho(x):
                    aa, bb, ab = x.T
                    with np.errstate(invalid="ignore", divide="ignore"):
                        return ab / np.sqrt(aa * bb)

                assoc.append(
                    dict(
                        scope=scope,
                        scale=scale,
                        feature=k,
                        n=len(z),
                        recordings=n,
                        informative=((stats.rr > 0) & (stats.vv > 0)).sum(),
                        rho=rho(stats.sum().values),
                        **metrics.interval(rho(weights @ stats.values))
                    )
                )
    for name, r in [
        ("unmatched", unmatched),
        ("balance", balances),
        ("matched_summary", results),
        ("matched_associations", assoc),
    ]:
        pd.DataFrame(r).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    analyze(OUT)
