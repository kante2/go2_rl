"""Recording-aware matched contrasts and within-stratum partial ranks."""

from inputs6 import *
from itertools import product

FOCUS = [0.6, 0.8]
PRIMARY = col("work") + col("jump")
ALL = sum([col(k) for k in MEAS], [])
TARGET = ["L25_50", "residual_db"]


def signed_max(x):
    # Sign invariance at the recording level is an assumption. The denominator
    # is invariant under every flip. Family includes all columns in x.
    assert len(x) == 12
    flips = np.array(list(product([-1.0, 1.0], repeat=12)))
    norm = np.sqrt((x * x).sum(0))
    stat = abs(flips @ x) / np.where(norm > 0, norm, np.inf)
    return (stat.max(1)[:, None] >= stat[-1] - 1e-12).mean(0)


def detail(k):
    if "__" not in k:
        return dict(metric=k, role="all", joint="all")
    m, c = k.split("__")
    if c in ROLES:
        return dict(metric=m, role=c, joint="all")
    role, _, j = c.rpartition("_")
    return dict(metric=m, role=role, joint=j)


def paired(g, p):
    ix = g.set_index(ID, drop=False)
    a = ix.loc[p.left].reset_index(drop=True)
    b = ix.loc[p.right].reset_index(drop=True)
    assert (a[DIAG] == D1).all() and (b[DIAG] == D2).all() and a[RID].equals(b[RID])
    return a, b


def scopes(g):
    c = g[g.split == "Controller"]
    return dict(
        Focus=c[c.cmd.isin(FOCUS)], Controller=c, Other=c[~c.cmd.isin(FOCUS)], RL=g[g.split == "RL"]
    )


def assoc(g, cols, controls, groups, targets, weights):
    # Percentile midranks centered per stratum, common control slopes.
    z = g.groupby(groups)[cols + targets + controls].rank(pct=True)
    z = z - z.groupby([g[k] for k in groups]).transform("mean")
    arr = z[cols + targets].values
    if controls:
        h = z[controls].values
        arr = arr - h @ np.linalg.lstsq(h, arr, rcond=None)[0]
    x = arr[:, : len(cols)]
    y = arr[:, len(cols) :]
    ids, keys = pd.factorize(g[RID], sort=True)

    def sum_rec(v):
        return np.array([v[ids == i].sum(0) for i in range(len(keys))])

    sx = sum_rec(x * x)
    sy = sum_rec(y * y)
    w = weights(len(keys))
    stats = []
    cross = []
    for i, target in enumerate(targets):
        xy = sum_rec(x * y[:, i, None])
        cross.append(xy)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = xy.sum(0) / np.sqrt(sx.sum(0) * sy[:, i].sum())
            draws = (w @ xy) / np.sqrt((w @ sx) * (w @ sy[:, i : i + 1]))
        lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        for k, r, l, h in zip(cols, val, lo, hi):
            stats.append(dict(target=target, feature=k, rho=r, lo=l, hi=h, **detail(k)))
    return stats, np.hstack(cross)


def analyze(out):
    rng = np.random.default_rng(P["seed"])
    cache = {}

    def weights(n):
        if n not in cache:
            cache[n] = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"]) / n
        return cache[n]

    pair = pd.read_csv(FILES[1]).query("scale==1")
    pairs = []
    contrasts = []
    associations = []
    individual = []
    quality = []
    recordings = []
    physical = []
    for w, d in tables(out):
        extra = {}
        for m in ["work", "positive", "negative"]:
            for role in ROLES:
                extra[m + "__" + role] = d[[m + "__" + role + "_" + j for j in JOINTS]].sum(
                    1, min_count=3
                )
            extra[m] = d[col(m)].sum(1, min_count=12)
        d = pd.concat([d, pd.DataFrame(extra)], axis=1)
        c = ALL + list(extra) + ["L25_50", "L0_80"]
        orig = d[d.source == "original"]
        for source, h in d.groupby("source"):
            for scope, g in scopes(h).items():
                if not len(g):
                    continue
                quality.append(
                    dict(
                        window=w,
                        source=source,
                        scope=scope,
                        n=len(g),
                        complete=g.complete.sum(),
                        clean=g.clean.sum(),
                    )
                )
                # Describe actual legs without mirroring, including signs.
                for diag, u in g[g.complete].groupby(DIAG):
                    labels = P["D1" if diag == D1 else "D2"]
                    q = u.groupby(RID)[ALL].mean().mean()
                    for leg, role in zip(labels, ROLES):
                        for j in JOINTS:
                            values = {}
                            for m in MEAS:
                                sign = (
                                    -1 if diag == D2 and j == "hip" and m in ["torque", "omega"] else 1
                                )
                                values[m] = sign * q[m + "__" + role + "_" + j]
                            physical.append(
                                dict(
                                    window=w,
                                    source=source,
                                    scope=scope,
                                    side=diag,
                                    leg=leg,
                                    role=role,
                                    joint=j,
                                    n=len(u),
                                    **values
                                )
                            )
                g = g[g.complete]
                if source == "original" and w == "25_50":
                    for limit, u in [("all", g), ("clean", g[g.clean])]:
                        # All accepted events. These are conditional associations, not a model.
                        stats, cross = assoc(u, PRIMARY, CONTROL, [RID, DIAG], TARGET, weights)
                        if scope == "Focus" and limit == "all":
                            for r, v in zip(stats, signed_max(cross)):
                                r["p_max"] = v
                        individual.extend(
                            dict(scope=scope, subset=limit, n=len(u), recordings=u[RID].nunique(), **s)
                            for s in stats
                        )
                cols = c + (["M0", "residual_db"] if source == "original" else [])
                if source == "original":
                    p = pair[pair[RID].isin(g[RID])]
                    a, b = paired(orig, p)
                    use = a.complete & b.complete
                    opts = [("matched", a[use], b[use]), ("all", g[g[DIAG] == D1], g[g[DIAG] == D2])]
                    if scope == "Focus" and w == "25_50":
                        use = use & a.clean & b.clean
                        opts.append(("matched_clean", a[use], b[use]))
                else:
                    opts = [("all", g[g[DIAG] == D1], g[g[DIAG] == D2])]
                for group, a, b in opts:
                    am = a.groupby(RID)[cols].mean()
                    bm = b.groupby(RID)[cols].mean()
                    diff = (am - bm).dropna()
                    n = len(diff)
                    if not n:
                        continue
                    meta = dict(
                        source=source,
                        scope=scope,
                        window=w,
                        subset=group,
                        n_left=len(a),
                        n_right=len(b),
                        recordings=n,
                    )
                    if group == "matched":
                        u = a[cols] - b[cols]
                        u[RID] = a[RID]
                        u["left"] = a[ID]
                        u["right"] = b[ID]
                        u["clean"] = a.clean & b.clean
                        if scope in ["Controller", "RL"]:
                            pairs.append(u.assign(window=w))
                        if w == "25_50" and scope in ["Focus", "Controller", "Other"]:
                            stats, cross = assoc(u, PRIMARY, [], [RID], TARGET, weights)
                            if scope == "Focus":
                                for r, v in zip(stats, signed_max(cross)):
                                    r["p_max"] = v
                            associations.extend(
                                dict(scope=scope, n=len(u), recordings=n, **s) for s in stats
                            )
                    fwer = {}
                    if group == "matched" and scope == "Focus" and w == "25_50":
                        fwer = dict(zip(PRIMARY, signed_max(diff[PRIMARY].values)))
                    ci = np.percentile(weights(n) @ diff.values, [2.5, 97.5], axis=0)
                    avg_a = am.loc[diff.index].mean()
                    avg_b = bm.loc[diff.index].mean()
                    mean = diff.mean()
                    pos = (diff > 0).sum()
                    for j, k in enumerate(cols):
                        contrasts.append(
                            dict(
                                **meta,
                                feature=k,
                                left=avg_a[k],
                                right=avg_b[k],
                                delta=mean[k],
                                positive=pos[k],
                                lo=ci[0, j],
                                hi=ci[1, j],
                                p_max=fwer.get(k, np.nan),
                                **detail(k)
                            )
                        )
                    if scope in ["Controller", "RL"]:
                        recordings.append(
                            diff.reset_index().assign(window=w, subset=group, source=source)
                        )
    for name, rows in [
        ("contrasts", contrasts),
        ("within_associations", individual),
        ("matched_associations", associations),
        ("physical_joints", physical),
        ("quality", quality),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    pd.concat(pairs, ignore_index=True).to_csv(
        out / "pair_deltas.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0, "compresslevel": 3},
    )
    pd.concat(recordings, ignore_index=True).to_csv(out / "recording_contrasts.csv", index=False)
    print("Contrasts and rank diagnostics ready", flush=True)


if __name__ == "__main__":
    analyze(OUT)
