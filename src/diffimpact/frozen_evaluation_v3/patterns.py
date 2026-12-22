"""What portion of MSE comes from recording offsets and from within-recording variation?"""

import numpy as np
import pandas as pd
from evaluate_v3 import scopes, Y, MODELS, RID, OUT


def patterns(out):
    d = pd.read_csv(out / "event_predictions.csv")
    d["v"] = (d.front_touchdown_speed_mps + d.rear_touchdown_speed_mps) * 0.5
    d["bin"] = np.floor(d.v * 10).astype(int)
    tr = d[d.split == "Train"]
    rows = []
    bins = []
    cases = []
    loud = []
    for scope, g in scopes(d).items():
        for m in MODELS:
            e = g[m] - g[Y]
            mu = e.groupby(g[RID]).transform("mean")
            rows.append(
                dict(
                    scope=scope,
                    model=m,
                    total=(e**2).mean(),
                    offset=(mu**2).mean(),
                    within=((e - mu) ** 2).mean(),
                    within_rmse=np.sqrt(((e - mu) ** 2).mean()),
                )
            )
            for k, b in g.groupby("bin"):
                er = b[m] - b[Y]
                bins.append(
                    dict(
                        scope=scope,
                        model=m,
                        center=(k + 0.5) / 10,
                        n=len(b),
                        mean=er.mean(),
                        var=er.var(ddof=0),
                        mae=er.abs().mean(),
                        train_min=tr.v.min(),
                        train_max=tr.v.max(),
                    )
                )
            for k, b in g.groupby(g[Y] > tr[Y].max()):
                er = b[m] - b[Y]
                loud.append(
                    dict(
                        scope=scope,
                        model=m,
                        above_train=k,
                        train_max=tr[Y].max(),
                        n=len(b),
                        bias=er.mean(),
                        mae=er.abs().mean(),
                        under5=(er < -5).mean(),
                    )
                )
        base = g.M0_error.abs().groupby(g[RID]).mean().sort_index()
        cases.append(
            dict(scope=scope, recording_id=(base - base.median()).abs().idxmin(), median=base.median())
        )
    for name, table in [
        ("mse_components", rows),
        ("velocity_bins", bins),
        ("representatives", cases),
        ("loud_events", loud),
    ]:
        pd.DataFrame(table).to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    patterns(OUT)
