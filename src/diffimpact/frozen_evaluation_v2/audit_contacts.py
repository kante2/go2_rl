"""Check selection by looking at all front contacts, independently of admission as a diagonal."""

import numpy as np
import pandas as pd
from extract import V1, OUT, read, RID, DIAG, ID, E, hits, D1, D2, db, a_weight_power


def rear_candidate(t, f, t0):
    # Diagnostic only, never inserts a touchdown into the frozen evaluation.
    ix = np.flatnonzero((t[1:] >= t0 - 0.02) & (t[1:] <= t0 + 0.02) & (f[:-1] <= 10) & (f[1:] > 10)) + 1
    if not len(ix):
        return "no_cross", np.nan, np.nan, np.nan
    j = ix[np.argmin(abs(t[ix] - t0))]
    k = j - 1
    while k >= 0 and f[k] <= 10:
        k -= 1
    low = np.flatnonzero(f[k + 1 : j] < 4) + k + 1
    swing = 0 if not len(low) else t[low[-1]] - t[low[0]]
    start = j
    if len(low):
        while start > low[-1] and f[start - 1] > 2:
            start -= 1
    end = j
    while end < len(t) - 1 and f[end] >= 4:
        end += 1
    duration = t[end] - t[start]
    reason = (
        "short_swing"
        if swing < E.MIN_SWING
        else ("short_stance" if duration < E.MIN_STANCE else "passes_local")
    )
    return reason, 1000 * (t[j] - t0), 1000 * swing, 1000 * duration


def run(out):
    manifest = pd.read_csv(V1 / "dataset_manifest.csv")
    events = pd.read_csv(out / "events.csv")
    frames = []
    freq = np.fft.rfftfreq(4800, 1 / 48000)
    a = np.sqrt(a_weight_power(np.maximum(freq, 1)))
    for row in manifest[manifest.split == "Controller"].itertuples():
        d, h = read(row.source)
        assert h == row.raw_sha256
        g = events[events[RID] == row.recording_id]
        held = E.downsample_hold(d, 200)
        fronts = hits(held)
        fronts = fronts[fronts.leg.isin(["FL", "FR"])].copy()
        fronts[DIAG] = fronts.leg.map({"FL": D2, "FR": D1})
        fronts[RID] = row.recording_id
        fronts["cmd"] = row.command_speed
        fronts["accepted"] = fronts.group_size == 2
        assert int(fronts.accepted.sum()) == len(g)
        fronts[ID] = ""
        for r in g.itertuples():
            idx = (
                abs(fronts.t_abs - r.touchdown_timestamp_s - r.front_touchdown_offset_ms / 1000) < 1e-5
            ) & (fronts[DIAG] == r.foot_identity)
            assert idx.sum() == 1 and fronts.loc[idx, "accepted"].all()
            fronts.loc[idx, ID] = r.event_id
        for name, s in [("native", d), ("hold200", held)]:
            ff = s["ls_ff"].astype(float) - np.percentile(s["ls_ff"], 5, axis=0)
            z = [
                rear_candidate(s["t"], ff[:, 3 if r.leg == "FR" else 2], r.t_abs)
                for r in fronts.itertuples()
            ]
            for k, x in zip(["reason", "cross_ms", "swing_ms", "stance_ms"], zip(*z)):
                fronts[name + "_" + k] = x
        # All anchors are front-foot onset, including the retained group.
        start = np.rint(
            (fronts.t_abs.to_numpy() - 0.02 - float(d["audio_t0"])) / float(d["audio_slope"])
        ).astype(int)
        ok = (start >= 0) & (start + 4800 <= len(d["audio"]))
        pcm = d["audio"][start[ok, None] + np.arange(4800)] / 32768
        e = np.fft.irfft(np.fft.rfft(pcm - pcm.mean(1, keepdims=True)) * a) ** 2
        for l, r in [(0, 80), (25, 50), (0, 10)]:
            fronts.loc[ok, f"front_L{l}_{r}"] = db(e[:, (20 + l) * 48 : (20 + r) * 48].mean(1))
        frames.append(fronts)
    total = pd.concat(frames)
    total.to_csv(out / "front_contact_audit.csv", index=False)
    total.groupby(["cmd", DIAG, "accepted", "native_reason"]).size().rename("n").to_csv(
        out / "rear_candidate_counts.csv"
    )
    rows = []
    for (rid, cmd), g in total.groupby([RID, "cmd"]):
        for label, sub in [("all", g), ("accepted", g[g.accepted]), ("single", g[~g.accepted])]:
            for diag, u in sub.groupby(DIAG):
                rows.append(
                    {
                        RID: rid,
                        "cmd": cmd,
                        "selection": label,
                        DIAG: diag,
                        "n": len(u),
                        "n_audio": u.front_L0_80.count(),
                        **u[["front_L0_80", "front_L25_50", "front_L0_10"]].mean().to_dict(),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "front_recording_summary.csv", index=False)


if __name__ == "__main__":
    run(OUT)
