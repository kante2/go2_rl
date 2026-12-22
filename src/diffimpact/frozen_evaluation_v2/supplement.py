"""Native-clock controls, symmetric 200 Hz comparison and acoustic context."""

import numpy as np
import pandas as pd
from extract import OUT, V1, RID, ID, DIAG, KEYS, D1, D2, E, read, features, db, a_weight_power
from analysis_v2 import scopes, delta, intervals, names, Y


def run(out):
    manifest = pd.read_csv(V1 / "dataset_manifest.csv")
    d = pd.read_csv(out / "events.csv")
    s = pd.read_csv(out / "simulation_features.csv")
    kin = E.Go2Kinematics()
    frames = []
    ctx = []
    for row in manifest.itertuples():
        g = d[d[RID] == row.recording_id].reset_index(drop=True)
        z, h = read(row.source)
        assert h == row.raw_sha256
        # Larger context is filtered separately, never enters v1 A80 or residuals.
        start = np.rint(
            (g.touchdown_timestamp_s.to_numpy() - 0.05 - float(z["audio_t0"])) / float(z["audio_slope"])
        ).astype(int)
        ok = (start >= 0) & (start + 9600 <= len(z["audio"]))
        x = z["audio"][start[ok, None] + np.arange(9600)] / 32768.0
        f = np.fft.rfftfreq(9600, 1 / 48000)
        a = np.fft.irfft(
            np.fft.rfft(x - x.mean(1, keepdims=True)) * np.sqrt(a_weight_power(np.maximum(f, 1)))
        )
        context = g[KEYS].copy()
        for l, r in [(-50, 0), (0, 10), (10, 25), (25, 50), (50, 80), (80, 150)]:
            context.loc[ok, f"context_{l}_{r}"] = db((a[:, (l + 50) * 48 : (r + 50) * 48] ** 2).mean(1))
        # Sparse low-frequency bins for 25 ms. Only resolved 1/3 octave bands, f_c >=200 Hz.
        spec = abs(np.fft.rfft(a[:, 3600:4800]) / 1200) ** 2
        spec[:, 1:-1] *= 2
        bins = np.arange(spec.shape[1]) * 40
        for i in range(-7, 14):
            c = 1000 * 10 ** (i / 10)
            subset = (bins >= c * 10 ** (-0.05)) & (bins < c * 10**0.05)
            if subset.any():
                context.loc[ok, f"third_{c:.1f}"] = db(spec[:, subset].sum(1))
        ctx.append(context)
        if row.split != "Controller":
            held = E.downsample_hold(z, 200)
            # Both clocks use a 5ms grid. Retain the real airborne reference.
            u, _ = features(held, g, kin, sim=False, step_ms=5)
            frames.append(pd.concat([g[KEYS], u], axis=1))
    context = pd.concat(ctx)
    context.to_csv(out / "audio_context.csv", index=False)
    rows = []
    for label, g in scopes(context).items():
        intervals(rows, label, delta(g, [k for k in context if k.startswith(("context_", "third_"))]))
    pd.DataFrame(rows).to_csv(out / "audio_context_differences.csv", index=False)
    real = pd.concat(frames)
    feats = names(d)
    a = real.groupby(RID)[feats].median()
    b = s.groupby(RID)[feats].median().reindex(a.index)
    pd.concat([a.add_prefix("real_"), b.add_prefix("sim_")], axis=1).to_csv(
        out / "sim_real_recordings_200hz.csv"
    )
    r = pd.DataFrame(
        dict(
            real_median=a.median(),
            sim_median=b.median(),
            median_gap=(b - a).median(),
            rho=a.corrwith(b, method="spearman"),
            mae=(b - a).abs().mean(),
            n_rec=len(a),
        )
    )
    r.to_csv(out / "sim_real_parity_200hz.csv")
    rows = []
    dfs = []
    for label, g in scopes(d).items():
        gap = delta(g, [*feats, Y])
        gap.to_csv(out / f"feature_deltas_{label}.csv")
        intervals(rows, label, gap)
        dfs.append(
            pd.DataFrame(
                dict(scope=label, metric=gap.columns, contrast_rho=gap.corr(method="spearman")[Y].values)
            )
        )
    pd.DataFrame(rows).merge(pd.concat(dfs), on=["scope", "metric"]).to_csv(
        out / "feature_contrasts.csv", index=False
    )


if __name__ == "__main__":
    run(OUT)
