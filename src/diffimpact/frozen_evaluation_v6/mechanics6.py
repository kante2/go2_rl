"""Exploratory checks on motion similarity and exact product decomposition."""

from inputs6 import *
from stats6 import FOCUS
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def decompose(out):
    d = pd.read_csv(out / "events.csv")
    c = d[(d.source == "original") & (d.split == "Controller")]
    p = pd.read_csv(FILES[1]).query("scale==1")
    limits = np.array(json.loads((V4 / "protocol.json").read_text())["calipers"])
    assert list(CONTROL) == json.loads((V4 / "protocol.json").read_text())["controls"]
    rows = []
    pieces = []
    for r in pd.read_csv(FILES[2]).query("split=='Controller'").itertuples():
        g = c[c[RID] == r.recording_id].reset_index(drop=True)
        z, h = read(r.source)
        assert h == r.sha256
        ix, s = indexmap(g)

        def at(k, ms):
            v = interp1d(z["t"], z[k].astype(float), assume_sorted=True, axis=0)(
                g.t0.values[:, None] + ms[None, :] / 1000
            )
            return np.take_along_axis(v, ix[:, None, :], axis=2) * s[:, None, :]

        # Mirrored joint trajectories over five pre-touchdown samples.
        q, dq = [at(k, np.arange(-25, 0, 5)) for k in ["ls_q", "ls_dq"]]

        def rmsdiff(x):
            a = x.reshape(len(g), -1)
            return cdist(a, a) / np.sqrt(a.shape[1])

        angle = rmsdiff(q)
        speed = rmsdiff(dq)
        i0 = g.index[g[DIAG] == D1]
        j0 = g.index[g[DIAG] == D2]
        delta = g[CONTROL].values[i0, None, :] - g[CONTROL].values[None, j0, :]
        feasible = (abs(delta) <= limits + 1e-8).all(2)
        # Common scalar scales, fixed for sensitivity only. No outcomes.
        dist = (angle / 0.10) ** 2 + (speed / 2.0) ** 2
        u = dist[np.ix_(i0, j0)]
        ii, jj = linear_sum_assignment(np.where(feasible, u, (len(g) + 1) * (u.max() + 1)))
        valid = feasible[ii, jj]
        ii = i0[ii[valid]].values
        jj = j0[jj[valid]].values
        b = p[p[RID] == r.recording_id]
        assert len(ii) == len(b)
        if not len(ii):
            continue
        index = pd.Index(g[ID])
        tau, omega = [abs(at(k, np.arange(25.5, 50, 1))) for k in ["ls_tau", "ls_dq"]]
        for mode, i, j in [
            ("original", index.get_indexer(b.left), index.get_indexer(b.right)),
            ("motion", ii, jj),
        ]:
            assert i.min() >= 0 and j.min() >= 0
            a = (tau[i] - tau[j]) * (omega[i] + omega[j]) * 0.5
            v = (omega[i] - omega[j]) * (tau[i] + tau[j]) * 0.5
            diff = tau[i] * omega[i] - tau[j] * omega[j]
            np.testing.assert_allclose(a + v, diff, atol=1e-9)
            x = pd.DataFrame(
                dict(
                    recording_id=r.recording_id,
                    cmd=g.cmd.iloc[0],
                    method=mode,
                    left=g[ID].values[i],
                    right=g[ID].values[j],
                    angle_rms_rad=angle[i, j],
                    speed_rms_rad_s=speed[i, j],
                    motion_cost=dist[i, j],
                )
            )
            for k in [*CONTROL, "L25_50", "L0_80", "M0", "residual_db"]:
                x[k] = g[k].values[i] - g[k].values[j]
            q1 = a.sum(1) * 0.001
            q2 = v.sum(1) * 0.001
            for l, role in enumerate(ROLES):
                sl = slice(3 * l, 3 * l + 3)
                x[role] = (q1 + q2)[:, sl].sum(1)
            x["all_work"] = (q1 + q2).sum(1)
            rows.append(x)
            for k, channel in enumerate(LABELS):
                pieces.append(
                    dict(
                        method=mode,
                        recording_id=r.recording_id,
                        cmd=g.cmd.iloc[0],
                        channel=channel,
                        torque_term=q1[:, k].mean(),
                        omega_term=q2[:, k].mean(),
                        work_delta=(q1[:, k] + q2[:, k]).mean(),
                    )
                )
    m = pd.concat(rows)
    z = pd.DataFrame(pieces)
    m.to_csv(out / "motion_matches.csv", index=False)
    z.to_csv(out / "decomposition_recordings.csv", index=False)
    results = []
    stats = []
    rng = np.random.default_rng(P["seed"])
    for mode, g in m[m.cmd.isin(FOCUS)].groupby("method"):
        val = g.groupby(RID).mean(numeric_only=True).drop(columns="cmd")
        n = len(val)
        w = rng.multinomial(n, np.ones(n) / n, size=P["bootstrap"]) / n
        for k in val:
            lo, hi = np.percentile(w @ val[k].values, [2.5, 97.5])
            stats.append(
                dict(method=mode, metric=k, value=val[k].mean(), lo=lo, hi=hi, n=len(g), recordings=n)
            )
        table = z[(z.method == mode) & z.cmd.isin(FOCUS)]
        for channel in LABELS + ROLES + ["total"]:
            sub = (
                table
                if channel == "total"
                else table[(table.channel == channel) | table.channel.str.startswith(channel + "_")]
            )
            means = sub.groupby(RID)[["torque_term", "omega_term", "work_delta"]].sum()
            for k in means:
                lo, hi = np.percentile(w @ means[k].values, [2.5, 97.5])
                results.append(
                    dict(method=mode, channel=channel, metric=k, value=means[k].mean(), lo=lo, hi=hi)
                )
    pd.DataFrame(results).to_csv(out / "decomposition.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "motion_summary.csv", index=False)


def traces(out):
    d = pd.read_csv(out / "events.csv")
    m = pd.read_csv(out / "motion_matches.csv")
    m = m[m.cmd.isin(FOCUS) & (m.method == "original")]
    z = np.load(out / "profiles_5ms.npz")
    assert np.array_equal(z["event_id"], d[ID].values)
    rows = []
    rec = []
    for k in ["sound", "torque", "omega", "power", "abs_power", "jump"]:
        v = z[k]
        for side, key in [(D1, "left"), (D2, "right")]:
            subset = v[pd.Index(d[ID]).get_indexer(m[key])]
            if k == "sound":
                subset = subset[:, :, None]
            if k == "abs_power":
                subset = np.concatenate(
                    [subset, subset.reshape(len(m), 30, 4, 3).sum(3), subset.sum(2, keepdims=True)],
                    axis=2,
                )
            avg = np.stack(
                [np.nanmean(subset[m[RID].values == r], axis=0) for r in sorted(m[RID].unique())]
            )
            labels = (
                ["audio"] if k == "sound" else LABELS + ROLES + ["total"] if k == "abs_power" else LABELS
            )
            for j, label in enumerate(labels):
                rows.append(
                    pd.DataFrame(
                        dict(
                            metric=k,
                            channel=label,
                            side=side,
                            start_ms=z["ms"],
                            value=avg[:, :, j].mean(0),
                            sd=avg[:, :, j].std(0, ddof=1),
                        )
                    )
                )
    pd.concat(rows, ignore_index=True).to_csv(out / "matched_profiles.csv", index=False)


if __name__ == "__main__":
    decompose(OUT)
    traces(OUT)
