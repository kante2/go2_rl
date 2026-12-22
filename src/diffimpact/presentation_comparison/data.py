"""Read only existing exports and validate the evaluation cohort before joining."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
import sys

sys.path.append(str(HERE.parent))
from prediction_paths import PREDICTION as PLOT, PREVIOUS_SLIDES as DEST, ORIGINAL as REF, VERSIONS

V = {i: VERSIONS[i] for i in range(1, 7)}
MAIN = {1: "M0", 2: "M0", 3: "M4", 4: "M6", 5: "M0", 6: "M0"}
MODELS = {
    1: ["M0"],
    2: ["M0"],
    3: ["M0", "M1", "M2", "M3", "M4"],
    4: ["M0", "M3", "M4", "M5", "M6R", "M6V", "M6"],
    5: ["M0"],
    6: ["M0"],
}
ALL = list(dict.fromkeys(m for ms in MODELS.values() for m in ms))
ID = "event_id"
RID = "recording_id"
Y = "measured_dba"
Z = "predicted_dba"
KEYS = [
    ID,
    RID,
    "policy",
    "motion",
    "time_s",
    "touchdown_timestamp_s",
    "foot_identity",
    "touchdown_speed_mps",
    "relative_timing_ms",
    "actual_speed_mps",
    "command_speed",
    Y,
]
LABELS = {"RL": "Held-out RL walking", "Controller": "Conventional controller test"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    paths = [V[3] / "representatives.csv"]

    def read(p):
        paths.append(p)
        return pd.read_csv(p)

    data = {}
    for i in [1, 2, 3, 4, 6]:
        p = V[i] / ("events.csv" if i in [2, 6] else "event_predictions.csv")
        d = read(p)
        if i == 6:
            d = d[d.source == "original"].rename(columns={"L0_80": Y, "t0": "touchdown_timestamp_s"})
        d = d[d.split.isin(LABELS)].copy()
        assert len(d) == 2262 and d[ID].is_unique
        data[i] = d.set_index(ID)
    base = data[1]
    # v5 contains two time origins. Resolve group IDs at first contact,
    # never join a front-anchored measurement to a first-contact prediction.
    a = read(V[5] / "front_anchors.csv")
    a = a.loc[a[ID].notna() & a.paired, [ID, RID, "group", "split", "group_t0"]]
    h = read(V[5] / "groups.csv")
    h = h[(h.grid == "held200") & (h.threshold == 40) & (h.kind.isin(["FR+RL", "FL+RR"]))]
    assert len(a) == len(h) == len(base)
    v5 = a.merge(h[[RID, "group", "t_abs", "kind", "L0_80"]], on=[RID, "group"], validate="1:1")
    np.testing.assert_allclose(v5.t_abs, v5.group_t0, rtol=0, atol=1e-7)
    data[5] = v5.rename(
        columns={"L0_80": Y, "kind": "foot_identity", "t_abs": "touchdown_timestamp_s"}
    ).set_index(ID)
    data[5]["M0"] = base[Z]
    wide = base.reset_index()[KEYS].set_index(ID)
    check = []
    for i in V:
        d = data[i].loc[base.index]
        assert d.index.is_unique and d.index.equals(base.index)
        for k in [RID, "split", "foot_identity"]:
            assert d[k].equals(base[k])
        np.testing.assert_allclose(d[Y], base[Y], atol=1e-6, rtol=0)
        if "touchdown_timestamp_s" in d:
            np.testing.assert_allclose(
                d.touchdown_timestamp_s, base.touchdown_timestamp_s, atol=1e-7, rtol=0
            )
        if "time_s" in d:
            np.testing.assert_allclose(d.time_s, base.time_s, atol=1e-7, rtol=0)
        for m in MODELS[i]:
            pred = d[Z] if i <= 2 else d[m]
            if m in wide:
                np.testing.assert_allclose(pred, wide[m], atol=1e-6, rtol=0)
            else:
                wide[m] = pred
        for k in LABELS:
            mask = d.split == k
            check.append(
                dict(
                    version=i,
                    policy=k,
                    main=MAIN[i],
                    models=",".join(MODELS[i]),
                    recordings=d[mask][RID].nunique(),
                    n=int(mask.sum()),
                    measurement_max_diff_db=(d[Y] - base[Y])[mask].abs().max(),
                    m0_max_diff_db=(d[Z if i <= 2 else "M0"] - base[Z])[mask].abs().max(),
                    prediction_origin="V1 M0 via original group IDs" if i == 5 else "stored",
                )
            )
    assert wide.groupby("policy").size().to_dict() == {"Controller": 2107, "RL": 155}
    assert wide.groupby("policy")[RID].nunique().to_dict() == {"Controller": 29, "RL": 6}
    assert np.isfinite(wide[[Y, *ALL]]).all().all()
    refs = pd.concat(
        [
            read(REF / f / "event_predictions.csv")
            for f in ["section1_rl_to_rl", "section2_rl_to_controller"]
        ],
        ignore_index=True,
    )
    return (
        wide.reset_index(),
        refs,
        pd.DataFrame(check),
        {str(p.relative_to(ROOT)): digest(p) for p in paths},
    )


def metrics(g):
    y = g[Y].values
    p = g[Z].values
    e = p - y
    corr = lambda a, b: np.corrcoef(a, b)[0, 1] if len(a) > 1 and np.ptp(a) * np.ptp(b) > 0 else np.nan
    return dict(
        n_pairs=len(g),
        n_recordings=g[RID].nunique(),
        mae_db=abs(e).mean(),
        rmse_db=np.sqrt(np.mean(e**2)),
        r2=1 - np.mean(e**2) / np.var(y) if np.ptp(y) else np.nan,
        bias_db=e.mean(),
        pearson_r=corr(y, p),
        spearman_rho=corr(rankdata(y), rankdata(p)),
        **{f"within_{k}db_pct": 100 * (abs(e) <= k).mean() for k in [1, 2, 3]},
    )


def compare(g):
    z = g.copy()
    z["error_db"] = z[Z] - z[Y]
    return z


def selected(d, m):
    return compare(d[KEYS + [m]].rename(columns={m: Z})).assign(model=m)


def rec_metrics(g):
    return pd.DataFrame(
        [
            dict(recording_id=rid, policy=s.policy.iloc[0], motion=s.motion.iloc[0], **metrics(s))
            for rid, s in g.groupby(RID)
        ]
    )


def choose(d):
    r = rec_metrics(selected(d, "M0"))
    # Fix representatives for all panels so differences are not caused by changing trials.
    rows = []
    for k in LABELS:
        g = r[r.policy == k]
        md = g.mae_db.median()
        distance = (g.mae_db - md).abs()
        rid = pd.read_csv(V[3] / "representatives.csv").set_index("scope").loc[k, RID]
        assert np.isclose(distance[g[RID] == rid].item(), distance.min(), atol=1e-9)
        rows.append(dict(**g[g[RID] == rid].iloc[0].to_dict(), median_mae=md))
    return pd.DataFrame(rows)


def intervals(g):
    ids, names = pd.factorize(g[RID], sort=True)
    n = len(names)
    rng = np.random.default_rng(1026)
    weights = rng.multinomial(n, np.ones(n) / n, size=5000)
    y = g[Y].values
    p = g[Z].values
    e = p - y
    N = weights @ np.bincount(ids)

    def avg(v):
        return weights @ np.bincount(ids, weights=v) / N

    vy = avg(y * y) - avg(y) ** 2
    vp = avg(p * p) - avg(p) ** 2
    bs = dict(
        mae_db=avg(abs(e)),
        rmse_db=np.sqrt(avg(e * e)),
        r2=1 - avg(e * e) / vy,
        bias_db=avg(e),
        pearson_r=(avg(y * p) - avg(y) * avg(p)) / np.sqrt(vy * vp),
        **{f"within_{k}db_pct": 100 * avg(abs(e) <= k) for k in [1, 2, 3]},
    )

    # Exact midranks after integer replication of a whole recording, including ties.
    def rank(v, w):
        _, i = np.unique(v, return_inverse=True)
        j = i.argsort()
        start = np.r_[0, 1 + np.flatnonzero(np.diff(i[j]))]
        mass = np.add.reduceat(w[:, j], start, axis=1)
        return (mass.cumsum(1) - mass * 0.5)[:, i] - w.sum(1)[:, None] / 2

    rho = []
    for chunk in np.array_split(weights, 50):
        w = chunk[:, ids].astype(float)
        a = rank(y, w)
        b = rank(p, w)
        rho.extend((a * b * w).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1)))
    bs["spearman_rho"] = rho
    pt = metrics(g)
    return [
        dict(
            policy=g.policy.iloc[0],
            metric=k,
            value=pt[k],
            low95=np.percentile(v, 2.5),
            high95=np.percentile(v, 97.5),
        )
        for k, v in bs.items()
    ]
