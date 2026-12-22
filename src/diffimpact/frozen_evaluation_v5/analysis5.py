"""Recording-balanced differences. FR minus FL or FR+RL minus FL+RR."""

from extract5 import *
from scipy.optimize import linear_sum_assignment

Y = ["L0_80", "L25_50", "L0_25", "L50_80", "band1_2k", "pre"]


def scopes(d):
    c = d[d.split == "Controller"]
    return dict(
        Controller=c,
        Focus=c[c.cmd.isin(FOCUS)],
        RL=d[d.split == "RL"],
        **{f"C{k:.1f}": g for k, g in c.groupby("cmd")},
    )


def difference(d, label, levels, metrics):
    q = d[d[label].isin(levels)].groupby([RID, label])[metrics].mean()
    v = q.unstack().reindex(columns=pd.MultiIndex.from_product([metrics, levels]))
    return v.xs(levels[0], axis=1, level=1) - v.xs(levels[1], axis=1, level=1)


def near(g):
    a = g[g.leg == "FR"]
    b = g[g.leg == "FL"]
    diff = abs(a.t_abs.to_numpy()[:, None] - b.t_abs.to_numpy())
    i, j = linear_sum_assignment(np.where(diff <= 0.4, diff, 1e5))
    ok = diff[i, j] <= 0.4
    i, j = i[ok], j[ok]
    x = a.iloc[i].reset_index(drop=True)
    y = b.iloc[j].reset_index(drop=True)
    u = x[Y] - y[Y]
    u["right_front_s"] = x.t_abs
    u["left_front_s"] = y.t_abs
    u["gap_s"] = diff[i, j]
    return u


def analyze(out):
    a = pd.read_csv(out / "front_anchors.csv")
    d = pd.read_csv(out / "groups.csv")
    rng = np.random.default_rng(P["seed"])
    cache = {}

    def stats(x):
        v = x.dropna().values
        n = len(v)
        if not n:
            return dict(n_rec=0, delta=np.nan, lo=np.nan, hi=np.nan, positive=0)
        if n not in cache:
            cache[n] = rng.multinomial(n, np.ones(n) / n, size=P["boot"]) / n
        lo, hi = np.percentile(cache[n] @ v, [2.5, 97.5])
        return dict(n_rec=n, delta=v.mean(), lo=lo, hi=hi, positive=int((v > 0).sum()))

    sweep = []
    rec = []
    front = []
    effects = []
    paths = []
    matched = []
    durations = []
    reason = []
    for scope, g in scopes(d).items():
        for (grid, ms), h in g.groupby(["grid", "threshold"]):
            p = h.kind.isin([D1, D2])
            e = 10 ** ((h.L0_80 - 118) / 10)
            t = difference(h, "kind", [D1, D2], Y)
            for k, row in t.iterrows():
                rec.append(dict(scope=scope, grid=grid, threshold=ms, recording_id=k, **row))
            for name in Y:
                sweep.append(
                    dict(
                        scope=scope,
                        grid=grid,
                        threshold=ms,
                        n=len(h),
                        audio=int(h.audio_ok.sum()),
                        fr_rl=(h.kind == D1).sum(),
                        fl_rr=(h.kind == D2).sum(),
                        singles=(h.n == 1).sum(),
                        other=((h.n > 1) & ~p).sum(),
                        pair_energy_share=e[p].sum() / e.sum(),
                        metric=name,
                        **stats(t[name]),
                    )
                )
    for scope, g in scopes(a).items():
        for (leg, paired, native), u in g.groupby(["leg", "paired", "native_rear_reason"]):
            reason.append(dict(scope=scope, leg=leg, paired=paired, reason=native, n=len(u)))
        subsets = {"all": g, "paired": g[g.paired], "single": g[g.group_size == 1]}
        for label, h in subsets.items():
            res = difference(h, "leg", ["FR", "FL"], Y)
            for name in Y:
                front.append(
                    dict(
                        scope=scope,
                        selection=label,
                        fr=(h.leg == "FR").sum(),
                        fl=(h.leg == "FL").sum(),
                        metric=name,
                        **stats(res[name]),
                    )
                )
        sel = difference(subsets["paired"], "leg", ["FR", "FL"], Y)
        total = difference(g, "leg", ["FR", "FL"], Y)
        orig = scopes(d)[scope].query('grid=="held200" and threshold==40')
        initial = difference(orig, "kind", [D1, D2], Y)
        for label, x in [
            ("add_singles_fixed_front", total - sel),
            ("front_minus_first_same_pairs", sel - initial),
            ("all_front_minus_original", total - initial),
        ]:
            for k in Y:
                effects.append(dict(scope=scope, change=label, metric=k, **stats(x[k])))
        temp = []
        for rid, h in g.groupby(RID):
            z = near(h).assign(scope=scope, recording_id=rid)
            temp.append(z)
            matched.append(z)
        temp = pd.concat(temp)
        for name in Y:
            front.append(
                dict(
                    scope=scope,
                    selection="near",
                    fr=len(temp),
                    fl=len(temp),
                    metric=name,
                    **stats(temp.groupby(RID)[name].mean()),
                )
            )
        fields = [
            "acc",
            "gyro",
            *[k + "_" + j for k in ["left", "center", "right"] for j in ["front", "rear", "pair"]],
        ]
        q = difference(g, "leg", ["FR", "FL"], fields)
        for k in fields:
            paths.append(dict(scope=scope, feature=k, n=g[k].count(), **stats(q[k])))
    r = pd.read_csv(out / "rear_pulses.csv")
    native = d.query("grid=='native' and threshold==0 and split=='Controller'")
    joined = r.merge(native[[RID, "group", "kind", *Y]], on=[RID, "group"], validate="1:1")
    assert ((joined.leg == "RL") == (joined.kind == D1)).all() and len(joined) == len(native)
    for scope, g in [("Controller", joined), ("Focus", joined[joined.cmd.isin(FOCUS)])]:
        for leg, h in g.groupby("leg"):
            tab = difference(h, "short", [True, False], Y)
            for k in Y:
                durations.append(
                    dict(
                        scope=scope,
                        leg=leg,
                        n_short=h.short.sum(),
                        n_long=(~h.short).sum(),
                        metric=k,
                        **stats(tab[k]),
                    )
                )
    pd.concat(matched).to_csv(out / "adjacent_fronts.csv", index=False)
    for file, rows in [
        ("sweep", sweep),
        ("recording_contrasts", rec),
        ("front_summary", front),
        ("selection_effect", effects),
        ("path_sensitivity", paths),
        ("pulse_contrast", durations),
        ("rejection_reasons", reason),
    ]:
        pd.DataFrame(rows).to_csv(out / (file + ".csv"), index=False)


if __name__ == "__main__":
    analyze(OUT)
