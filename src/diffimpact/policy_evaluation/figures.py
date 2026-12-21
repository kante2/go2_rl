"""Plot observed evaluation outputs only. All exports are vector PDF/SVG and 300 dpi PNG."""

import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde
import numpy as np
import pandas as pd
from common import SECTIONS, WALKING_MOTIONS, write_json
from evaluate import recording_scores, scores

BLUE = "#2474D2"
ORANGE = "#E87526"
NAVY = "#182A40"
COLORS = {"RL": BLUE, "Controller": ORANGE}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.edgecolor": "#9daab9",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "grid.color": "#8195a8",
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "legend.frameon": False,
        "axes.titleweight": "semibold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
SECTION_LABEL = {"RL": "Held-out RL walking", "Controller": "Conventional controller test"}
XL = "Measured sound level (dBA)"
YL = "Predicted sound level (dBA)"
ERR = "Prediction error (dB)"


def canvas(r=1, c=1, w=6.0, h=4.0):
    return plt.subplots(r, c, figsize=(w, h), squeeze=False, constrained_layout=True)


def save(fig, dest, name):
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(dest / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def short(rid):
    folder, trial = rid.split("/", 1)
    return (
        folder.removeprefix("real_sim_") + " / " + trial
        if not folder.startswith("1104")
        else trial
    )


def limits(frames):
    y = np.concatenate([g[c] for g in frames for c in ("measured_dba", "predicted_dba")])
    err = np.concatenate([g.error_db for g in frames])
    return (math.floor(y.min()) - 1, math.ceil(y.max()) + 1), math.ceil(np.abs(err).max()) + 1


def scatter(ax, g, lim):
    color = COLORS[g.policy.iloc[0]]
    x = np.array(lim)
    for radius, shade in [(2, "#edf1f6"), (1, "#dce5f0")]:
        ax.fill_between(x, x - radius, x + radius, color=shade, lw=0, label=f"±{radius} dB")
    ax.plot(x, x, "--", color=NAVY, lw=0.9, label="Identity")
    ax.scatter(
        g.measured_dba, g.predicted_dba, color=color, s=9, alpha=0.52, linewidths=0, rasterized=True
    )
    s = scores(g.measured_dba, g.predicted_dba)
    ax.text(
        0.035,
        0.97,
        f"MAE {s['mae_db']:.2f} dB   RMSE {s['rmse_db']:.2f} dB\nR² {s['r2']:.2f}   n = {len(g):,}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
    )
    ax.set(
        xlabel=XL, ylabel=YL, xlim=lim, ylim=lim, aspect="equal", title=SECTION_LABEL[g.policy.iloc[0]]
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, ncol=3)


def trace(ax, g, ylim, compact=False):
    g = g.sort_values("time_s")
    s = scores(g.measured_dba, g.predicted_dba)
    for c, label, color, mark in [
        ("measured_dba", "Measured", BLUE, "o"),
        ("predicted_dba", "Predicted", ORANGE, "s"),
    ]:
        ax.plot(
            g.time_s,
            g[c],
            color=color,
            marker=mark,
            ms=2 if compact else 3,
            lw=0.9 if compact else 1.3,
            label=label,
        )
    ax.set(ylim=ylim, xlabel="Recording time (s)", ylabel="Sound level (dBA)")
    prefix = short(g.recording_id.iloc[0])
    ax.set_title(
        f"{prefix}\nRMSE {s['rmse_db']:.2f} dB   r {s['pearson_r']:.2f}   n = {len(g)}",
        fontsize=8 if compact else 10,
        loc="left",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if not compact:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)


def density(ax, values, color, edges, label=None):
    ax.hist(values, bins=edges, density=True, color=color, alpha=0.22, label=label, edgecolor="none")
    if len(values) > 1 and np.ptp(values) > 1e-9:
        x = np.linspace(edges[0], edges[-1], 220)
        ax.plot(x, gaussian_kde(values)(x), color=color, lw=1.4)


def section(out, policy, g, yl, er, rec_lim=None, density_limit=None):
    dest = out / SECTIONS[policy] / "figures"
    recordings = list(g.groupby("recording_id"))
    for rid, h in recordings:
        fig, axs = canvas(w=7, h=3.5)
        trace(axs[0, 0], h, yl)
        save(fig, dest / "recordings", rid.replace("/", "__"))
    cols = min(3, len(recordings))
    rows = math.ceil(len(recordings) / cols)
    fig, axs = canvas(rows, cols, w=4.4 * cols, h=2.35 * rows + 0.4)
    for ax, (_, h) in zip(axs.flat, recordings):
        trace(ax, h, yl, True)
    for ax in list(axs.flat)[len(recordings) :]:
        ax.remove()
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.suptitle(SECTION_LABEL[policy] + "  |  Measured and predicted touchdown levels")
    fig.legend(handles, labels, loc="outside lower center", fontsize=8, ncol=2)
    save(fig, dest, "01_timeseries")
    fig, axs = canvas(w=5.3, h=5.1)
    scatter(axs[0, 0], g, yl)
    save(fig, dest, "02_scatter")
    fig, axs = canvas()
    ax = axs[0, 0]
    e = g.error_db
    density(ax, e, COLORS[policy], np.linspace(-er, er, 34))
    if density_limit is not None:
        ax.set_ylim(0, density_limit)
    ax.axvline(0, color=NAVY, ls="--", lw=1)
    ax.set(
        xlabel=ERR,
        ylabel="Probability density (1/dB)",
        xlim=(-er, er),
        title=f"{SECTION_LABEL[policy]}  |  Error distribution",
    )
    ax.text(
        0.025,
        0.97,
        f"Mean {e.mean():+.2f} dB   SD {e.std():.2f} dB\nWithin ±1 dB {100*(e.abs()<=1).mean():.1f}%"
        f"   ±2 dB {100*(e.abs()<=2).mean():.1f}%",
        transform=ax.transAxes,
        va="top",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none"),
    )
    save(fig, dest, "03_error_distribution")
    fig, axs = canvas()
    ax = axs[0, 0]
    ax.scatter(g.predicted_dba, e, s=10, color=COLORS[policy], alpha=0.44, lw=0, rasterized=True)
    trend = e.groupby(2 * np.floor(g.predicted_dba / 2)).mean()
    ax.plot(trend.index + 1, trend, color=NAVY, marker="o", ms=4, lw=1.1, label="Mean in 2 dB bins")
    ax.axhline(0, color=NAVY, ls="--", lw=1)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center")
    ax.set(
        xlabel=YL, ylabel=ERR, ylim=(-er, er), xlim=yl, title=SECTION_LABEL[policy] + "  |  Residuals"
    )
    save(fig, dest, "04_residuals")
    rec = recording_scores(g)
    for i, (name, df) in enumerate(
        [
            ("recording", rec),
            (
                "motion",
                pd.read_csv(out / SECTIONS[policy] / "motion_metrics.csv").query(
                    "aggregation=='pooled_pairs'"
                ),
            ),
        ]
    ):
        fig, axs = canvas(1, 4, w=12, h=max(2.8, len(df) * 0.27 + 1.1))
        ypos = np.arange(len(df))
        for ax, k, title in zip(
            axs.flat,
            ["mae_db", "rmse_db", "pearson_r", "spearman_rho"],
            ["MAE (dB)", "RMSE (dB)", "Pearson r", "Spearman ρ"],
        ):
            ax.scatter(df[k], ypos, c=COLORS[policy], s=21)
            for y in ypos[df[k].isna()]:
                ax.text(
                    0.04,
                    y,
                    "N/A",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=COLORS[policy],
                    fontsize=8,
                )
            ax.set_xlabel(title)
            ax.set_yticks(ypos)
            ax.set_yticklabels([])
            ax.set_ylim(len(df) - 0.4, -0.6)
            if k.endswith("_db"):
                ax.set_xlim(0, rec_lim if rec_lim else math.ceil(df[k].max() + 0.1))
            else:
                ax.set_xlim(-1.05, 1.05)
                ax.axvline(0, color=NAVY, lw=0.6)
        labels = [short(v) for v in df.recording_id] if i == 0 else df.motion
        axs.flat[0].set_yticklabels([f"{v}  (n={n})" for v, n in zip(labels, df.n_pairs)], fontsize=8)
        fig.suptitle(SECTION_LABEL[policy] + f"  |  Performance by {name}")
        save(fig, dest, f"0{5+i}_{name}_performance")


def dist_panel(ax, frames, feature, label):
    vals = [g[feature].dropna().to_numpy() for g in frames]
    all_v = np.concatenate(vals)
    edges = np.histogram_bin_edges(all_v, bins=30)
    for policy, v in zip(SECTIONS, vals):
        if len(v):
            density(ax, v, COLORS[policy], edges, SECTION_LABEL[policy])
    ax.set(xlabel=label, ylabel="Probability density")


def training_plot(out):
    dest = out / "training"
    df = pd.read_csv(dest / "training_history.csv")
    fig, axs = canvas(1, 2, w=8.6, h=3.4)
    for ax, stage, label in zip(
        axs.flat, ("free", "feat"), ("Impact identification", "Feature prediction")
    ):
        for s, g in df[df.stage == stage].groupby("seed"):
            ax.plot(g.step, g.loss, label=f"Seed {s}", lw=1.2)
        ax.set(xlabel="Optimizer step", ylabel="Training loss", title=label)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, dest, "training_curve")


def comparison(out, frames, yl):
    dest = out / "comparison/figures"
    a, b = frames
    fig, axs = canvas(1, 3, w=12, h=3.4)
    for ax, f, l in zip(
        axs.flat,
        ("touchdown_speed_mps", "relative_timing_ms", "measured_dba"),
        ("Effective touchdown speed (m/s)", "Rear − front touchdown time (ms)", XL),
    ):
        dist_panel(ax, frames, f, l)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, dest, "A_input_distribution_shift")
    shift = pd.read_csv(out / SECTIONS["Controller"] / "distribution_shift.csv")
    feats = shift[["feature", "unit"]].drop_duplicates().to_records(index=False)
    for n in range(0, len(feats), 6):
        fig, axs = canvas(2, 3, w=11.5, h=6.1)
        for ax, (f, unit) in zip(axs.flat, feats[n : n + 6]):
            dist_panel(ax, frames, f, f.replace("_", " ") + f" ({unit})")
        for ax in list(axs.flat)[len(feats[n : n + 6]) :]:
            ax.remove()
        fig.legend(
            *axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8
        )
        save(fig, out / SECTIONS["Controller"] / "figures", f"07_distributions_{n//6+1}")
    cats = pd.read_csv(out / SECTIONS["Controller"] / "categorical_shift.csv")
    fig, axs = canvas(2, 3, w=12, h=5.8)
    for ax, (f, h) in zip(axs.flat, cats.groupby("feature")):
        t = h.pivot(index="category", columns="policy", values="fraction")
        x = np.arange(len(t))
        for j, pol in enumerate(SECTIONS):
            ax.bar(x + (j - 0.5) * 0.32, t[pol], 0.32, color=COLORS[pol], label=pol)
        ax.set(
            xticks=x,
            xticklabels=t.index,
            ylabel="Event fraction",
            ylim=(0, 1.1),
            title=f.replace("_", " ").capitalize(),
        )
    axs.flat[-1].remove()
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out / SECTIONS["Controller"] / "figures", "08_categorical_frequencies")
    fig, axs = canvas(1, 2, w=10, h=4.8)
    for ax, g in zip(axs.flat, frames):
        scatter(ax, g, yl)
    save(fig, dest, "B_cross_policy_prediction")
    rs = [
        recording_scores(g).assign(
            speed=lambda d: d.recording_id.map(g.groupby("recording_id").actual_speed_mps.median())
        )
        for g in frames
    ]
    candidates = rs[0].merge(rs[1], on="motion", suffixes=("_rl", "_ctrl"))
    if candidates.empty:
        selected = [r.iloc[(r.mae_db - r.mae_db.median()).abs().argmin()].recording_id for r in rs]
        rule = "No shared motion; nearest group median MAE independently"
    else:
        candidates["speed_gap"] = (candidates.speed_rl - candidates.speed_ctrl).abs()
        candidates["distance"] = sum(
            (candidates["mae_db_" + s] - r.mae_db.median()).abs()
            / max(r.mae_db.quantile(0.75) - r.mae_db.quantile(0.25), 0.01)
            for r, s in zip(rs, ("rl", "ctrl"))
        )
        within = candidates[candidates.speed_gap <= 0.10]
        row = (
            (within if len(within) else candidates)
            .sort_values(["distance", "speed_gap", "recording_id_rl", "recording_id_ctrl"])
            .iloc[0]
        )
        selected = [row.recording_id_rl, row.recording_id_ctrl]
        rule = "Shared motion; prefer median speed within 0.10 m/s; minimize sum of group IQR-scaled distances to median recording MAE"
    details = []
    for rid, table in zip(selected, rs):
        trial = table.set_index("recording_id").loc[rid]
        details.append(
            dict(
                recording=rid,
                motion=trial.motion,
                median_speed_mps=float(trial.speed),
                mae_db=float(trial.mae_db),
                group_median_mae_db=float(table.mae_db.median()),
            )
        )
    write_json(
        out / "comparison/representative_recordings.json",
        dict(rule=rule, recordings=selected, details=details),
    )
    fig, axs = canvas(2, 1, w=9, h=6.0)
    for ax, g, rid in zip(axs.flat, frames, selected):
        trace(ax, g[g.recording_id == rid], yl)
        ax.set_title(SECTION_LABEL[g.policy.iloc[0]] + "   |   " + ax.get_title(loc="left"), loc="left", fontsize=10)
    save(fig, dest, "C_representative_timeseries")
    perf = pd.read_csv(out / "comparison/performance_comparison.csv")
    fig, axs = canvas(2, 2, w=10, h=6.2)
    for ax, keys, labels, unit in zip(
        axs.flat,
        [
            ["mae_db", "rmse_db"],
            ["pearson_r", "spearman_rho"],
            ["r2"],
            ["within_1db_pct", "within_2db_pct", "within_3db_pct"],
        ],
        [["MAE", "RMSE"], ["Pearson", "Spearman"], ["R²"], ["±1 dB", "±2 dB", "±3 dB"]],
        ["Error (dB)", "Correlation", "Coefficient of determination", "Coverage (%)"],
    ):
        x = np.arange(len(keys))
        for j, pol in enumerate(SECTIONS):
            h = perf[perf.policy == pol].set_index("metric").loc[keys]
            pos = x + (j - 0.5) * 0.31
            ax.bar(pos, h.value, 0.30, color=COLORS[pol], label=pol, alpha=0.88)
            ax.vlines(pos, h.low95, h.high95, color=NAVY, lw=1)
            for xx, r in zip(pos, h.itertuples()):
                ax.plot([xx - 0.025, xx + 0.025], [r.low95] * 2, color=NAVY, lw=1)
                ax.plot([xx - 0.025, xx + 0.025], [r.high95] * 2, color=NAVY, lw=1)
                ax.annotate(
                    f"{r.value:.1f}" if unit == "Coverage (%)" else f"{r.value:.2f}",
                    (xx, r.high95),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.axhline(0, lw=0.6, color=NAVY)
        ax.set(xticks=x, xticklabels=labels, ylabel=unit)
        ax.margins(y=0.23)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("Held-out performance with 95% recording-bootstrap intervals")
    save(fig, dest, "D_quantitative_performance")
    fig, axs = canvas(1, 4, w=13, h=3.6)
    motions = list(dict.fromkeys([*WALKING_MOTIONS, *a.motion.unique(), *b.motion.unique()]))
    for ax, key, label in zip(
        axs.flat,
        ["mae_db", "rmse_db", "pearson_r", "spearman_rho"],
        ["MAE (dB)", "RMSE (dB)", "Pearson r", "Spearman ρ"],
    ):
        for j, (policy, g) in enumerate(zip(SECTIONS, frames)):
            for i, m in enumerate(motions):
                h = g[g.motion == m]
                y = i + (j - 0.5) * 0.30
                if len(h):
                    v = scores(h.measured_dba, h.predicted_dba)[key]
                    ax.scatter(v, y, color=COLORS[policy], s=22, label=policy if i == 0 else None)
                    ax.annotate(
                        f"n={len(h)}",
                        (v, y),
                        xytext=(4, 0),
                        textcoords="offset points",
                        fontsize=7,
                        va="center",
                    )
                else:
                    ax.text(
                        0.05,
                        y,
                        "N/A",
                        color=COLORS[policy],
                        fontsize=8,
                        transform=ax.get_yaxis_transform(),
                        va="center",
                    )
        ax.set(
            yticks=range(len(motions)),
            yticklabels=motions if ax == axs.flat[0] else [],
            xlabel=label,
            ylim=(len(motions) - 0.5, -0.55),
        )
        if key.endswith("_db"):
            ax.set_xlim(0, max(1, ax.get_xlim()[1]) * 1.48)
        else:
            ax.set_xlim(-1.05, 1.4)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    fig.suptitle("Prediction performance by recording motion")
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8)
    save(fig, dest, "E_motion_generalization")


def render(out):
    frames = [pd.read_csv(out / s / "event_predictions.csv") for s in SECTIONS.values()]
    yl, er = limits(frames)
    peak = math.ceil(max(recording_scores(g).rmse_db.max() for g in frames))
    bins = np.linspace(-er, er, 34)
    grid = np.linspace(-er, er, 220)
    density_peaks = [np.histogram(g.error_db, bins=bins, density=True)[0].max() for g in frames]
    density_peaks.extend(
        gaussian_kde(g.error_db)(grid).max() for g in frames if g.error_db.nunique() > 1
    )
    for pol, g in zip(SECTIONS, frames):
        section(out, pol, g, yl, er, peak, 1.15 * max(density_peaks))
    comparison(out, frames, yl)
    if (out / "training/training_history.csv").exists():
        training_plot(out)
