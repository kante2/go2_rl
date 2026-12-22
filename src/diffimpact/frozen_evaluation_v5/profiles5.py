"""Aligned pulse profiles from original state and A-weighted PCM."""

from extract5 import *


def profiles(out):
    g = pd.read_csv(out / "groups.csv")
    g = g[(g.grid == "native") & (g.threshold == 0) & (g.split == "Controller")]
    p = pd.read_csv(out / "rear_pulses.csv")
    h = p.merge(
        g[[RID, "group", "t_abs", "L0_80", "L25_50"]].rename(columns={"t_abs": "start"}),
        on=[RID, "group"],
        validate="1:1",
    )
    a = np.sqrt(a_weight_power(np.maximum(np.fft.rfftfreq(4800, 1 / 48000), 1)))
    rows = []
    timing = []
    for r in pd.read_csv(out / "recordings.csv").query('split=="Controller"').itertuples():
        x = h[h[RID] == r.recording_id]
        with np.load(io.BytesIO(rawbytes(r.source)), allow_pickle=False) as z:
            t = z["ls_t"]
            pressure = z["ls_ff"].astype(float)
            t0 = x.start.values
            i = np.rint((t0 - 0.020 - float(z["audio_t0"])) / float(z["audio_slope"])).astype(int)
            pcm = z["audio"][i[:, None] + np.arange(4800)] / 32768.0
            imu = z["ls_acc"].astype(float)
        y = np.fft.irfft(np.fft.rfft(pcm - pcm.mean(1, keepdims=True)) * a)[:, 960:]
        power = (y * y).reshape(len(x), 16, -1).mean(2)
        np.testing.assert_allclose(db(power[:, 5:10].mean(1)), x.L25_50, atol=1e-6, rtol=0)
        tm = t0[:, None] + np.arange(80)[None, :] / 1000
        pressure -= np.percentile(pressure, 5, axis=0)
        idx = np.searchsorted(t, tm, side="right") - 1
        rear = (
            pressure[idx, np.where(x.leg.values == "RL", 3, 2)[:, None]].reshape(len(x), 16, 5).mean(-1)
        )
        ok = (idx >= 0) & (idx < len(t) - 1) & (tm - t[idx] <= 0.010)
        acc = np.linalg.norm(imu[idx], axis=2).reshape(len(x), 16, 5).mean(-1)
        bad = ~ok.reshape(len(x), 16, 5).all(2)
        acc[bad] = np.nan
        rear[bad] = np.nan
        # Time of the largest 5 ms audio bin relative to the next rear on-crossing.
        # Classify the full interval to avoid assuming a within-bin peak timestamp.
        start = power.argmax(1) * 5
        ms = (x.t_abs.values - t0) * 1000 + x.stance_ms.values + x.return_ms.values
        h1 = x[[RID, "cmd", "leg", "group", "short"]].copy()
        h1["peak_start_ms"] = start
        h1["next_on_ms"] = ms
        h1["peak_relation"] = np.where(
            start + 5 <= ms, "before", np.where(start >= ms, "after", "overlap")
        )
        timing.append(h1[h1.short])
        for j, (_, v) in enumerate(x.iterrows()):
            rows.append(
                pd.DataFrame(
                    dict(
                        recording_id=r.recording_id,
                        group=v.group,
                        cmd=v.cmd,
                        leg=v.leg,
                        short=v.short,
                        ms=np.arange(0, 80, 5),
                        level=db(power[j]),
                        rear=rear[j],
                        acc=acc[j],
                    )
                )
            )
    pd.concat(timing).to_csv(out / "peak_timing.csv", index=False)
    z = pd.concat(rows)
    z.to_csv(out / "profiles.csv", index=False)
    r = (
        z[z.cmd.isin(FOCUS)]
        .groupby([RID, "leg", "short", "ms"])[["level", "rear", "acc"]]
        .mean()
        .reset_index()
    )
    r.groupby(["leg", "short", "ms"])[["level", "rear", "acc"]].mean().to_csv(out / "focus_profiles.csv")


if __name__ == "__main__":
    profiles(OUT)
