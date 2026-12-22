"""Exploratory sensitivity to group mix, asymmetric error tails and multiple comparisons."""

from train8 import *


def diagnostics(out):
    c = pd.read_csv(out / "event_predictions.csv").query("split=='Controller'")
    rec = c.groupby(RID).size()
    rng = np.random.default_rng(P["seed"])
    rng.multinomial(6, np.ones(6) / 6, size=P["bootstrap"])  # consume RL draws in evaluate8 order
    w = rng.multinomial(len(rec), np.ones(len(rec)) / len(rec), size=5000)
    n = w @ rec.values
    rows = []
    samples = {}
    tables = []
    for m in ALL:
        e = c[m] - c[Y]
        ae = e.abs()
        region = ae.groupby(c.cmd).mean()
        tables.append(
            dict(
                model=m,
                pooled=ae.mean(),
                equal_speed=region.mean(),
                equal_recording=ae.groupby(c[RID]).mean().mean(),
                over5_n=(e > 5).sum(),
                under5_n=(e < -5).sum(),
                abs5_n=(ae > 5).sum(),
                abs5=(ae > 5).mean(),
            )
        )
        for k, y in [("mae", ae), ("over5", e > 5), ("abs5", ae > 5)]:
            samples[m, k] = y.mean(), w @ y.groupby(c[RID]).sum().values / n
    for m in ALL:
        for k in ["mae", "over5", "abs5"]:
            v, b = samples[m, k]
            v0, b0 = samples["M9", k]
            lo, hi = np.percentile(b - b0, [0.5, 99.5])
            rows.append(
                dict(
                    model=m,
                    metric=k,
                    vs="M9",
                    delta=v - v0,
                    **metrics.interval(b - b0),
                    lo99=lo,
                    hi99=hi
                )
            )
    save(out, "sensitivity", tables)
    save(out, "sensitivity_deltas", rows)


if __name__ == "__main__":
    diagnostics(OUT)
