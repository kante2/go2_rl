"""Sensitivity analysis. Re-optimize assignments subject to a local time limit."""

from match_v4 import match
from study import *


def check(out):
    d = pd.read_csv(out / "event_predictions.csv")
    rng = np.random.default_rng(1026)
    records = []
    rows = []
    for scope in ["Focus", "Controller"]:
        for t in [0.4, 1, 2, 5, 10, 40]:
            diff = []
            for rid, g in scopes(d)[scope].groupby(RID):
                z = match(g[[ID, DIAG, "time_s", *X]], 1, t)
                if z.empty:
                    continue
                z["seconds"] = t
                z["scope"] = scope
                z[RID] = rid
                k = g.set_index(ID)
                for name in [Y, "L25_50", "M6_L25_50", "M6"]:
                    z[name] = k.loc[z.left, name].values - k.loc[z.right, name].values
                diff.append(z)
            a = pd.concat(diff)
            records.append(a)
            v = a.groupby(RID).L25_50.mean()
            n = len(v)
            b = rng.multinomial(n, np.ones(n) / n, size=P["boot"]) / n
            rows.append(
                dict(
                    scope=scope,
                    seconds=t,
                    recordings=n,
                    matches=len(a),
                    delta=v.mean(),
                    positive=(v > 0).sum(),
                    **metrics.interval(b @ v.values)
                )
            )
    pd.DataFrame(rows).to_csv(out / "time_sensitivity.csv", index=False)
    pd.concat(records).to_csv(out / "time_matches.csv", index=False)


if __name__ == "__main__":
    check(OUT)
