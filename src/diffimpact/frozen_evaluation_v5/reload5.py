"""Audit whether short rear force pulses are followed by further sensor loading."""

from extract5 import *


def reload_audit(out):
    h = pd.read_csv(out / "contacts.csv")
    h = h[
        (h.split == "Controller") & (h.grid == "native") & (h.threshold == 0) & h.leg.isin(["RL", "RR"])
    ]
    rows = []
    for r in pd.read_csv(out / "recordings.csv").query('split=="Controller"').itertuples():
        with np.load(io.BytesIO(rawbytes(r.source)), allow_pickle=False) as f:
            t = f["ls_t"].astype(float)
            p = f["ls_ff"].astype(float)
        p -= np.percentile(p, 5, axis=0)
        for e in h[h[RID] == r.recording_id].itertuples():
            u = p[:, LEGS.index(e.leg)]
            c = np.argmin(abs(t - e.cross_s))
            assert abs(t[c] - e.cross_s) < 1e-6 and u[c] > 10
            end = c
            while end < len(t) and u[end] >= 4:
                end += 1
            first_return = np.nan
            span = np.nan
            if end < len(t):
                v = np.flatnonzero(u[end:] > 10)
                if len(v):
                    i = end + v[0]
                    first_return = (t[i] - t[end]) * 1000
                    j = i
                    while j < len(t) - 1 and u[j] >= 4:
                        j += 1
                    span = (t[j] - t[i]) * 1000
            rows.append(
                dict(
                    recording_id=e.recording_id,
                    cmd=e.cmd,
                    group=e.group,
                    leg=e.leg,
                    t_abs=e.t_abs,
                    stance_ms=e.stance_ms,
                    censored=e.censored,
                    short=e.stance_ms < 40,
                    return_ms=first_return,
                    next_duration_ms=span,
                    observed_40ms=end < len(t) and t[-1] - t[end] >= 0.04,
                )
            )
    z = pd.DataFrame(rows)
    z.to_csv(out / "rear_pulses.csv", index=False)
    rows = []
    for scope, g in [("Controller", z), ("Focus", z[z.cmd.isin(FOCUS)])]:
        for leg, j in g[g.short].groupby("leg"):
            u = j[j.observed_40ms]
            rows.append(
                dict(
                    scope=scope,
                    leg=leg,
                    n_short=len(j),
                    observed=len(u),
                    duration=j.stance_ms.median(),
                    return10=(u.return_ms <= 10).sum(),
                    return20=(u.return_ms <= 20).sum(),
                    return40=(u.return_ms <= 40).sum(),
                    sustained40=((u.return_ms <= 40) & (u.next_duration_ms >= 40)).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "pulse_summary.csv", index=False)


if __name__ == "__main__":
    reload_audit(OUT)
