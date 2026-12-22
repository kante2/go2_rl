"""Slide-sized plots with the comparison folder's two policy colors."""

from data import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.ticker import MaxNLocator

COL = {"RL": "#2474D2", "Controller": "#E87526"}
N = "#182A40"
FILES = [
    "A_input_distribution_shift",
    "B_cross_policy_prediction",
    "C_representative_timeseries",
    "D_quantitative_performance",
    "E_motion_generalization",
]
NAMES = {
    "M0": "Frozen DiffImpact",
    "M1": "Effective mass",
    "M2": "Work and power",
    "M3": "Horizontal speed",
    "M4": "Combined features",
    "M5": "Time windows",
    "M6R": "Time windows + reloading",
    "M6V": "Time windows + body motion",
    "M6": "Combined time-window model",
}
LIM = (55, 77)
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": "#a7b7c9",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#d7e1ec",
        "grid.linewidth": 0.65,
        "axes.titleweight": "bold",
        "axes.labelcolor": N,
        "xtick.color": N,
        "ytick.color": N,
        "text.color": N,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "diffimpact",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def canvas(n, k, w, h, title):
    fig, axes = plt.subplots(n, k, squeeze=False, figsize=(w, h), layout="constrained")
    fig.suptitle(title, fontsize=16, weight="bold")
    return fig, axes


def save(fig, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def panel(a, h, policy, title, compact=False):
    c = COL[policy]
    x = np.array(LIM)
    for r, shade in [(2, "#edf1f6"), (1, "#dce5f0")]:
        a.fill_between(x, x - r, x + r, color=shade, lw=0, label=f"±{r} dB")
    a.plot(x, x, "--", color=N, lw=1, label="Identity")
    a.scatter(
        h[Y],
        h[Z],
        s=10 if not compact else 6,
        color=c,
        alpha=0.57 if policy == "RL" else 0.42,
        linewidths=0,
    )
    t = metrics(h)
    vals = f"MAE {t['mae_db']:.2f} dB    RMSE {t['rmse_db']:.2f} dB\nR² {t['r2']:.2f}    ρ {t['spearman_rho']:.2f}    n = {len(h):,}"
    a.text(
        0.035,
        0.965,
        vals,
        transform=a.transAxes,
        va="top",
        fontsize=9 if compact else 11,
        bbox=dict(facecolor="white", alpha=0.89, edgecolor="none", pad=3),
    )
    a.set(
        aspect="equal",
        xlim=LIM,
        ylim=LIM,
        title=title,
        xticks=[55, 60, 65, 70, 75],
        yticks=[55, 60, 65, 70, 75],
    )
    a.set_xlabel("Measured sound level (dBA)")
    a.set_ylabel("Predicted sound level (dBA)")


def scatter(d, m, out):
    fig, ax = canvas(1, 2, 12, 6.6, f"Measured vs. predicted sound level   /   {m} · {NAMES[m]}")
    for a, k in zip(ax.flat, LABELS):
        panel(a, d[d.policy == k], k, LABELS[k])
        a.legend(loc="lower right", fontsize=9, ncol=3, columnspacing=0.85, handlelength=1.8)
    save(fig, out, FILES[1])


def overview(d, out):
    fig, axs = canvas(2, 3, 15, 10.2, "Measured vs. predicted sound level   /   same held-out events")
    for i, k in enumerate(LABELS):
        for j, m in enumerate(["M0", "M4", "M6"]):
            h = selected(d[d.policy == k], m)
            a = axs[i, j]
            panel(a, h, k, f"{m}   ·   {LABELS[k]}", True)
            if j:
                a.set_ylabel("")
            if i == 0:
                a.set_xlabel("")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=10)
    save(fig, out, "M0_M4_M6_measured_vs_predicted")


def timeseries(d, m, out, rep):
    fig, ax = canvas(2, 1, 12, 7.4, f"Measured vs. predicted by touchdown   /   {m} · {NAMES[m]}")
    for a, k in zip(ax.flat, LABELS):
        h = d[d[RID] == rep.set_index("policy").loc[k, RID]].sort_values("time_s")
        for col, l, color, marker in [
            (Y, "Measured", COL["RL"], "o"),
            (Z, "Predicted", COL["Controller"], "s"),
        ]:
            a.plot(h.time_s, h[col], lw=1.3, ms=3, marker=marker, label=l, color=color)
        s = metrics(h)
        a.set_title(
            f"{LABELS[k]}   /   {h[RID].iloc[0]}     ·     MAE {s['mae_db']:.2f} dB     n = {len(h)}",
            loc="left",
            fontsize=11.5,
        )
        a.set(ylim=LIM, xlabel="Recording time (s)", ylabel="Sound level (dBA)")
        a.legend(loc="upper right", ncol=2, fontsize=10)
    save(fig, out, FILES[2])


def distribution(d, out):
    fig, ax = canvas(1, 3, 14, 4.3, "Walking conditions and measured sound levels")
    for a, k, l in zip(
        ax.flat,
        ["touchdown_speed_mps", "relative_timing_ms", Y],
        [
            "Effective touchdown speed (m/s)",
            "Rear − front touchdown time (ms)",
            "Measured sound level (dBA)",
        ],
    ):
        bins = np.histogram_bin_edges(d[k], bins=30)
        xx = np.linspace(bins[0], bins[-1], 300)
        for policy in LABELS:
            v = d.loc[d.policy == policy, k].values
            a.hist(
                v,
                bins=bins,
                color=COL[policy],
                alpha=0.24,
                density=True,
                label=LABELS[policy],
                edgecolor="none",
            )
            a.plot(xx, gaussian_kde(v)(xx), color=COL[policy], lw=1.6)
        a.set(xlabel=l, ylabel="Probability density")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, FILES[0])


def performance(t, m, out):
    fig, axs = canvas(2, 2, 12, 7.4, f"{m} · {NAMES[m]}   /   95% recording-bootstrap intervals")
    for a, keys, ticks, unit in zip(
        axs.flat,
        [
            ["mae_db", "rmse_db"],
            ["pearson_r", "spearman_rho"],
            ["r2"],
            [f"within_{k}db_pct" for k in [1, 2, 3]],
        ],
        [["MAE", "RMSE"], ["Pearson", "Spearman"], ["R²"], ["±1 dB", "±2 dB", "±3 dB"]],
        ["Error (dB)", "Correlation", "Coefficient of determination", "Coverage (%)"],
    ):
        x = np.arange(len(keys))
        for j, k in enumerate(LABELS):
            h = t[t.policy == k].set_index("metric").loc[keys]
            xx = x + (j - 0.5) * 0.32
            a.bar(xx, h.value, width=0.30, color=COL[k], alpha=0.88, label=LABELS[k])
            a.vlines(xx, h.low95, h.high95, color=N, lw=1.1)
            for v, r in zip(xx, h.itertuples()):
                for y in [r.low95, r.high95]:
                    a.plot([v - 0.024, v + 0.024], [y, y], c=N, lw=1)
                a.annotate(
                    f"{r.value:.1f}" if unit == "Coverage (%)" else f"{r.value:.2f}",
                    (v, max(0, r.high95)),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                )
        a.axhline(0, color=N, lw=0.7)
        a.set(xticks=x, xticklabels=ticks, ylabel=unit)
        a.margins(y=0.22)
        a.yaxis.set_major_locator(MaxNLocator(6))
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, FILES[3])


def motion(t, m, out):
    fig, axs = canvas(1, 4, 14.6, 4.25, f"Performance by recorded motion   /   {m} · {NAMES[m]}")
    moves = ["Forward", "Lateral", "Rotation"]
    for j, (a, k, l) in enumerate(
        zip(
            axs.flat,
            ["mae_db", "rmse_db", "pearson_r", "spearman_rho"],
            ["MAE (dB)", "RMSE (dB)", "Pearson r", "Spearman ρ"],
        )
    ):
        for i, move in enumerate(moves):
            for ix, policy in enumerate(LABELS):
                y = i + (ix - 0.5) * 0.34
                h = t[(t.policy == policy) & (t.motion == move)]
                if len(h):
                    v = h[k].iloc[0]
                    a.scatter(v, y, color=COL[policy], s=45, label=LABELS[policy] if i == 0 else None)
                    a.annotate(
                        f"n={h.n_pairs.iloc[0]:,}",
                        (v, y),
                        xytext=(5, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=9,
                    )
                else:
                    a.text(
                        0.05,
                        y,
                        "N/A",
                        transform=a.get_yaxis_transform(),
                        color=COL[policy],
                        fontsize=9,
                        va="center",
                    )
        a.set(yticks=range(3), yticklabels=moves if not j else [], ylim=(2.5, -0.5), xlabel=l)
        if j < 2:
            a.set_xlim(0, max(t[k]) * 1.4)
        else:
            a.set_xlim(-1.05, 1.55)
            a.set_xticks([-1, -0.5, 0, 0.5, 1])
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, FILES[4])
