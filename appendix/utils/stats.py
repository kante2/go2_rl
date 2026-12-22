from config import *
import numpy as np
import pandas as pd
from scipy.stats import rankdata, kendalltau


def save(i, name, d):
    f = directory(i) / "metrics"
    f.mkdir(exist_ok=True)
    pd.DataFrame(d).to_csv(f / (name + ".csv"), index=False)


def read(i, name):
    return pd.read_csv(directory(i) / "metrics" / (name + ".csv"), float_precision="round_trip")


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 1 and np.ptp(a) * np.ptp(b) > 0 else np.nan


def coeff(a, b):
    return dict(
        pearson=corr(a, b),
        spearman=corr(rankdata(a), rankdata(b)),
        kendall=kendalltau(a, b).statistic if len(a) > 1 else np.nan,
    )


def ranking(a, b):
    i, j = np.triu_indices(len(a), 1)
    x, y = a[i] - a[j], b[i] - b[j]
    n = (x != 0).sum()
    c = (x * y > 0).sum()
    return dict(correct=c, total=n, accuracy_pct=100 * c / n if n else np.nan)


def scores(a, b, rank=False):
    a, b = np.asarray(a), np.asarray(b)
    err = b - a
    return dict(
        n=len(a),
        mae=np.abs(err).mean(),
        rmse=np.sqrt(np.mean(err**2)),
        bias=err.mean(),
        median_error=np.median(err),
        within1_pct=100 * np.mean(abs(err) <= 1),
        within2_pct=100 * np.mean(abs(err) <= 2),
        **coeff(a, b),
        **(ranking(a, b) if rank else {})
    )


def centered(d):
    v = d[["measured_dba", "predicted_dba"]]
    return v - v.groupby(d.recording_id).transform("mean")


def sample(g):
    return scores(g.measured_dba, g.predicted_dba)


def clusters(g):
    ids = pd.factorize(g.recording_id, sort=True)[0]
    idx = [np.where(ids == i)[0] for i in range(ids.max() + 1)]
    rng = np.random.default_rng(SEED)
    if len(idx) > 1:
        for draws in rng.integers(len(idx), size=(B, len(idx))):
            yield np.concatenate([idx[j] for j in draws])


def ci(x):
    if not len(x):
        return np.nan, np.nan
    return np.nanpercentile(x, [2.5, 97.5])


def interval(g):
    a = g.absolute_error_db.values
    l, h = ci([a[j].mean() for j in clusters(g)])
    return dict(mae_low=l, mae_high=h)
