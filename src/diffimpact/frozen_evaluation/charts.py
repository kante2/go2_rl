"""Publication figures from archived event predictions and summary CSVs."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from inputs import RID, M, F, R, T, X
from estimates import GROUPS, Y, Z, C, groups

blue = "#1168A4"
orange = "#C75410"
gray = "#788692"
dark = "#243547"
palette = {"RL": blue, "Controller": orange, "Train": gray, "Forward": "#168378"}
labels = {
    "RL": "Held-out RL",
    "Controller": "Controller",
    "Train": "RL training",
    "Forward": "RL forward",
}
levels = ["Central", "Tail", "Extrapolation"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#a6b3bb",
        "axes.axisbelow": True,
        "text.color": dark,
        "axes.labelcolor": dark,
        "axes.grid": True,
        "grid.color": "#e3e9ed",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "xtick.color": dark,
        "ytick.color": dark,
        "lines.linewidth": 1.7,
        "savefig.facecolor": "white",
    }
)


def make(out):
    folder = out / "figures"
    (folder / "recordings").mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for fmt in ["png", "pdf"]:
            fig.savefig(folder / (name + "." + fmt), dpi=300)
        plt.close(fig)

    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    d = read("event_predictions")
    tr = d[d.split == "Train"]
    G = groups(d)
    metrics = read("overall_metrics").query("aggregation=='pooled'").set_index("scope")
    rec = read("recording_metrics").set_index(RID)
    bins = read("velocity_bin_metrics")
    sets = ["RL", "Controller"]

    def band(ax, k):
        a, b, c, e = tr[k].quantile([0, 0.01, 0.99, 1])
        ax.axvspan(b, c, color=gray, alpha=0.12, lw=0)
        for j in [a, e]:
            ax.axvline(j, color=gray, ls="--", lw=1)

    def layout(r, c, w, h, title, sub=None, **kw):
        f, axes = plt.subplots(r, c, figsize=(w, h), **kw)
        f.suptitle(title, x=0.075, ha="left", y=0.977, weight="bold", fontsize=15)
        if sub:
            f.text(0.075, 0.977 - 0.31 / h, sub, fontsize=9, color="#496073", va="top")
        f.subplots_adjust(
            left=0.085,
            right=0.97,
            top=1 - (0.97 if sub else 0.73) / h,
            bottom=0.61 / h,
            hspace=0.82 / (h / r - 0.95),
            wspace=0.24,
        )
        return f, axes

    f, axs = layout(
        2,
        2,
        11,
        7.4,
        "01    Input and measured level distributions",
        "Empirical cumulative distributions   /   Shading shows training P1–P99. Dashed lines show training extrema.",
    )
    for ax, k, cap in zip(
        axs.flat,
        [F, R, T, Y],
        [
            "Front foot velocity (m/s)",
            "Rear foot velocity (m/s)",
            "Rear − front touchdown time (ms)",
            "Measured level (dBA)",
        ],
    ):
        band(ax, k)
        for s, g in [("Train", tr), ("RL", G["RL"]), ("Controller", G["Controller"])]:
            ax.step(
                np.sort(g[k]),
                np.arange(1, len(g) + 1) / len(g),
                where="post",
                label=labels[s],
                color=palette[s],
            )
        ax.set(xlabel=cap, ylim=(0, 1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[0, 0].legend(loc="upper left", fontsize=9)
    save(f, "01_distributions")
    for left, suffix in [("RL", ""), ("Forward", "_forward")]:
        f, axs = layout(
            1,
            2,
            11.4,
            6.45,
            "02    Measured vs. predicted sound level",
            "A-weighted 0–80 ms total with reconstructed background   /   Dark and light bands show ±1 and ±2 dB. Rings mark extrapolation.",
        )
        lo = np.floor(d[[Y, Z]].min().min() - 1)
        hi = np.ceil(d[[Y, Z]].max().max() + 1)
        for ax, s in zip(axs, [left, "Controller"]):
            g = G[s]
            r = metrics.loc[s]
            x = np.array([lo, hi])
            for w, col in [(2, "#edf1f4"), (1, "#d6e0e7")]:
                ax.fill_between(x, x - w, x + w, color=col)
            ax.plot(x, x, color=dark, ls="--", lw=1)
            ax.scatter(g[Y], g[Z], s=12, c=palette[s], alpha=0.38 if s == "Controller" else 0.75, lw=0)
            u = g[g.region == "Extrapolation"]
            ax.scatter(u[Y], u[Z], s=25, facecolors="none", edgecolors=dark, lw=0.6)
            ax.set(
                xlim=(lo, hi),
                ylim=(lo, hi),
                aspect="equal",
                xlabel="Measured sound level (dBA)",
                ylabel="Predicted sound level (dBA)",
                title=labels[s] + " walking",
            )
            ax.text(
                0.035,
                0.965,
                f"MAE  {r.mae:.2f} dB     RMSE  {r.rmse:.2f} dB\nR²  {r.r2:.2f}     ρ  {r.rho:.2f}\nBias  {r.bias:+.2f} dB     N  {int(r.n):,}",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
            )
        save(f, "02_scatter" + suffix)
    for variable, tag, desc in [(M, "", "Mean"), (F, "_front", "Front foot"), (R, "_rear", "Rear foot")]:
        f, axs = layout(
            4,
            1,
            11.7,
            10.3,
            "03    Error by touchdown velocity",
            "Training P1–P99 shaded, min/max dashed. Lines show bin estimates with 95% recording bootstrap intervals. Points show events.",
            sharex=True,
        )
        f.subplots_adjust(hspace=0.19, left=0.11)
        for ax, k, cap in zip(
            axs,
            ["bias", "mae", "under3", "n"],
            ["Error (dB)", "Absolute error (dB)", "Under by >3 dB", "Pairs per bin"],
        ):
            band(ax, variable)
            if k == "bias":
                ax.axhline(0, c=dark, ls=":", lw=1)
            for s, offset in zip(sets, [-0.019, 0.019]):
                g = G[s]
                u = bins[(bins.scope == s) & (bins.axis == variable)]
                col = palette[s]
                x = (u.left + u.right) / 2
                if k == "n":
                    ax.bar(x + offset, u.n, width=0.035, color=col)
                    for j, n in zip(x + offset, u.n):
                        if n:
                            ax.text(
                                j, n + 2, str(int(n)), fontsize=7, color=col, ha="center", va="bottom"
                            )
                    ax.set_yscale("symlog", linthresh=2)
                    ax.set_ylim(0, max(3000, u.n.max() * 3))
                    continue
                if k != "under3":
                    ax.scatter(
                        g[variable],
                        g.error_db if k == "bias" else g.absolute_error_db,
                        c=col,
                        s=6,
                        lw=0,
                        alpha=0.16,
                    )
                ax.plot(x, u[k], ".-", color=col, label=labels[s], ms=8)
                ax.fill_between(x, u[k + "_lo"], u[k + "_hi"], color=col, alpha=0.16)
            ax.set_ylabel(cap)
        axs[0].legend(ncol=2, loc="lower left")
        axs[2].yaxis.set_major_formatter(PercentFormatter(1))
        axs[-1].set(
            xlabel=desc + " effective touchdown velocity (m/s)",
            xticks=np.arange(0, d[variable].max() + 0.11, 0.1),
        )
        save(f, "03_velocity" + tag)

    def timeseries(ax, rid):
        g = d[d[RID] == rid].sort_values("time_s")
        r = rec.loc[rid]
        ax.plot(g.time_s, g[Y], "o-", color=dark, label="Measured", ms=3, lw=1.3)
        ax.plot(g.time_s, g[Z], "o-", color=blue, label="Predicted", ms=3, lw=1.3)
        ax.set(xlabel="Time since recording start (s)", ylabel="Sound level (dBA)")
        ax.set_title(f"{labels[r.split]}   /   {rid}", loc="left", fontsize=10)
        ax.set_title(
            f"MAE {r.mae:.2f} dB   RMSE {r.rmse:.2f} dB   ρ {r.rho:.2f}", loc="right", fontsize=9
        )
        ax.margins(y=0.23)

    reps = json.loads((out / "representative_recordings.json").read_text())
    f, axs = layout(
        2,
        1,
        12,
        7,
        "04    Representative recording traces",
        "Closest to the median recording MAE in each group. Lines connect discrete touchdown pairs.",
    )
    for ax, s in zip(axs, sets):
        timeseries(ax, reps[s][RID])
    f.legend(
        *axs[0].get_legend_handles_labels(), ncol=2, loc="upper right", bbox_to_anchor=(0.975, 0.98)
    )
    save(f, "04_traces")
    for rid in rec.index:
        f, ax = plt.subplots(figsize=(12, 3.8), layout="constrained")
        timeseries(ax, rid)
        ax.legend(loc="best", ncol=2)
        save(f, "recordings/" + rid.replace("/", "__"))
    f, axs = layout(
        2,
        2,
        11.7,
        7.9,
        "05    Matching forward walking events",
        "Physical match uses speed, both foot velocities, timing and diagonal. Differences are Controller minus RL. Intervals use rematching.",
    )
    pairs = read("matched_event_pairs")
    matched = read("matched_condition_metrics")
    p = pairs[pairs.match == "physical"]
    for ax, k, cap in zip(axs[0], [Y, Z], ["Measured", "Predicted"]):
        for prefix, s in zip(["rl_", "controller_"], ["Forward", "Controller"]):
            v = (p[prefix + F] + p[prefix + R]) / 2
            ax.scatter(v, p[prefix + k], s=24, c=palette[s], label=labels[s], alpha=0.8)
        ax.set(
            xlabel="Mean effective touchdown velocity (m/s)",
            ylabel=cap + " level (dBA)",
            ylim=(
                p[["rl_" + Y, "controller_" + Y, "rl_" + Z, "controller_" + Z]].min().min() - 1,
                p[["rl_" + Y, "controller_" + Y, "rl_" + Z, "controller_" + Z]].max().max() + 1,
            ),
        )
        ax.legend(loc="upper left", fontsize=8)
    ax = axs[1, 0]
    for j, s in enumerate(["Forward", "Controller"]):
        ax.bar(
            np.arange(3) + 0.32 * (j - 0.5),
            [metrics.loc[s].bias, *matched[["bias_rl", "bias_controller"][j]]],
            width=0.31,
            color=palette[s],
        )
    ax.set(
        xticks=range(3),
        xticklabels=["All forward", *["%s (%d)" % (r.match.title(), r.n) for r in matched.itertuples()]],
        ylabel="Bias (dB)",
    )
    ax = axs[1, 1]
    ax.axhline(0, lw=0.8, c=dark)
    for i, (k, col) in enumerate(
        [("delta_measured", dark), ("delta_predicted", blue), ("delta_residual", orange)]
    ):
        u = matched[k]
        ax.errorbar(
            np.arange(2) + 0.17 * (i - 1),
            u,
            yerr=[u - matched[k + "_lo"], matched[k + "_hi"] - u],
            fmt="o",
            color=col,
            capsize=4,
            label=k[6:].title(),
        )
    ax.set(
        xticks=[0, 1],
        xticklabels=["Speed", "Physical"],
        ylabel="Mean difference (dB)",
        xlim=(-0.45, 1.45),
    )
    ax.legend(loc="lower left", fontsize=8)
    save(f, "05_matching")
    bal = read("matching_balance")
    f, axs = layout(
        1,
        2,
        11.5,
        4.6,
        "05b    Balance of matching variables",
        "Standardized mean difference uses the pre-match scale. Zero indicates equal sample means.",
    )
    for ax, lab in zip(axs, ["speed", "physical"]):
        ax.axvline(0, color=dark, ls="--", lw=1)
        for stage, c in [("before", gray), ("after", blue)]:
            u = bal[(bal.match == lab) & (bal.stage == stage)]
            ax.scatter(u.smd, range(4), color=c, label=stage.title())
        ax.set(
            yticks=range(4),
            yticklabels=["Speed", "Front", "Rear", "Timing"],
            xlim=(-1.6, 2.2),
            title=lab.title(),
            xlabel="Standardized difference",
            ylim=(-0.6, 3.4),
        )
    axs[1].legend(loc="upper right")
    save(f, "05_balance")
    ci = read("bootstrap_confidence_intervals")
    f, axs = layout(
        2,
        4,
        13,
        6.6,
        "06    Predictive performance",
        "95% percentile intervals from 5,000 whole-recording resamples. Forward is the straight-walking subset of held-out RL.",
    )
    f.subplots_adjust(wspace=0.34, hspace=0.5, left=0.07)
    for ax, k, cap in zip(
        axs.flat,
        ["mae", "rmse", "r2", "bias", "rho", "centered_rho", "macro_rho", "accuracy"],
        [
            "MAE (dB)",
            "RMSE (dB)",
            "R²",
            "Bias (dB)",
            "Global ρ",
            "Centered ρ",
            "Macro ρ",
            "Ranking accuracy",
        ],
    ):
        for i, s in enumerate(GROUPS):
            row = ci[(ci.scope == s) & (ci.metric == k)].iloc[0]
            ax.errorbar(
                i,
                row.value,
                yerr=[[row.value - row.lo], [row.hi - row.value]],
                fmt="o",
                capsize=4,
                color=palette[s],
            )
        ax.set(xticks=range(3), xticklabels=["RL", "Forward", "Ctrl"], xlim=(-0.5, 2.5), title=cap)
        if k in ("bias", "r2"):
            ax.axhline(0, lw=0.8, c=gray)
        if k in ("rho", "centered_rho", "macro_rho", "accuracy"):
            ax.set_ylim(0, 1)
    save(f, "06_metrics")
    rk = read("ranking_metrics")
    risk = read("underprediction_metrics")
    f, axs = layout(
        2,
        2,
        11.5,
        7.9,
        "07    Reliability as a noise cost",
        "Solid lines and bars show the predictor. Dashed lines and outlined bars include the floor and uncertainty penalty.",
    )
    for j, s in enumerate(sets):
        col = palette[s]
        g = G[s]
        for z, ls in [(Z, "-"), (C, "--")]:
            u = rk[(rk.scope == s) & (rk.region == "all") & (rk.score == z)]
            axs[0, 0].plot(
                u.min_db, u.accuracy, "o" + ls, c=col, ms=4, label=labels[s] if z == Z else None
            )
            v = (
                g.assign(bucket=np.floor(g[M] * 10) / 10, under=g[Y] - g[z] > 3)
                .groupby("bucket")
                .under.mean()
            )
            axs[0, 1].plot(v.index + 0.05, v.values, "o" + ls, c=col, ms=4)
            val = (
                risk[(risk.scope == s) & (risk.variant == z)].set_index("region").loc[levels].false_quiet
            )
            axs[1, 1].bar(
                np.arange(3) + 0.19 * (2 * j + (z == C) - 1.5),
                val,
                width=0.17,
                edgecolor=col,
                facecolor=col if z == Z else "none",
                lw=1.5,
            )
        axs[1, 0].scatter(g.ensemble_std_db, g.absolute_error_db, c=col, alpha=0.27, s=10, lw=0)
    axs[0, 0].set(
        xlabel="Minimum measured difference (dB)",
        ylabel="Ranking accuracy",
        xticks=range(4),
        ylim=(0.45, 1),
    )
    axs[0, 0].legend()
    axs[0, 1].set(xlabel="Mean effective touchdown velocity (m/s)", ylabel="Underprediction >3 dB")
    axs[1, 0].set(xlabel="Across-seed SD of pair level (dB)", ylabel="Absolute error (dB)")
    axs[1, 1].set(xticks=range(3), xticklabels=levels, ylabel="False quiet / all events")
    for ax in [axs[0, 0], axs[0, 1], axs[1, 1]]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(f, "07_reliability")
    u = read("training_support_metrics").query("axis=='region'")
    f, axs = layout(
        2,
        2,
        11,
        7.5,
        "08    Error and ranking by training support",
        "Event counts appear above or below each bar. RL tail and extrapolation estimates rely on very few observations.",
    )
    for ax, k, cap in zip(
        axs.flat,
        ["mae", "bias", "abs_p95", "accuracy"],
        ["MAE (dB)", "Bias (dB)", "P95 absolute error (dB)", "Ranking accuracy"],
    ):
        ax.axhline(0, lw=0.8, c=gray)
        for j, s in enumerate(sets):
            g = u[u.scope == s].set_index("level").loc[levels]
            bars = ax.bar(
                np.arange(3) + 0.34 * (j - 0.5), g[k], width=0.33, label=labels[s], color=palette[s]
            )
            ax.bar_label(bars, labels=[f"n={int(n)}" for n in g.n], fontsize=8, padding=3)
        ax.set(xticks=range(3), xticklabels=levels, ylabel=cap)
        ax.margins(y=0.24)
    axs[0, 0].legend(loc="upper left", fontsize=8)
    save(f, "08_support")
