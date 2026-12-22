"""Publication plots, one data source for PNG and PDF."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from ablation import OUT, MODELS, Y, RID, DIAG, D1, D2

COL = ["#526579", "#8770b0", "#248383", "#cf6029", "#175caf"]
C = dict(zip(MODELS, COL))
C[Y] = "#142538"
LABEL = ["M0   Frozen", "M1   Mass", "M2   Work + power", "M3   Horizontal speed", "M4   Combined"]
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#abb7c7",
        "axes.titleweight": "bold",
        "text.color": "#172a3e",
        "axes.labelcolor": "#253f53",
        "xtick.color": "#425467",
        "ytick.color": "#425467",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)


def frame(r, c, size, title, **kw):
    fig, a = plt.subplots(r, c, figsize=size, layout="constrained", **kw)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for ax in a.flat:
        ax.grid(color="#e3e9f0", lw=0.65)
    return fig, a


def save(fig, out, name):
    for ext in ["png", "pdf"]:
        fig.savefig(out / "figures" / (name + "." + ext), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def compare(out):
    d = pd.read_csv(out / "paired_deltas.csv")
    fig, axes = frame(
        2,
        2,
        (10.7, 6.4),
        "Change from frozen DiffImpact  /  paired 95% recording intervals",
        sharey=True,
    )
    for ax, (scope, metric, title, factor) in zip(
        axes.flat,
        [
            ("RL", "mae", "Held-out RL   ·   MAE (dB)", 1),
            ("Controller", "mae", "Controller   ·   MAE (dB)", 1),
            ("Controller", "under5", "Controller   ·   >5 dB underprediction (pp)", 100),
            ("Controller", "centered_rho", "Controller   ·   centered Spearman ρ", 1),
        ],
    ):
        h = d[(d.scope == scope) & (d.metric == metric)].set_index("model")
        ax.set_title(title, pad=11, fontsize=11)
        ax.axvline(0, color="#344664", lw=1)
        for i, m in enumerate(list(MODELS)[1:]):
            r = h.loc[m]
            ax.plot(np.array([r.lo, r.hi]) * factor, [i, i], lw=2.5, c=C[m])
            ax.scatter(r.delta * factor, i, c=C[m], s=65, edgecolors="white", zorder=3)
            ax.text(
                0.97,
                i,
                f"{r.delta*factor:+.3f}" if factor == 1 else f"{r.delta*factor:+.2f}",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                color=C[m],
                weight="bold",
            )
        x, y = ax.get_xlim()
        ax.set(xlim=(x, y + (y - x) * 0.4), ylim=(3.5, -0.5), yticks=range(4), yticklabels=LABEL[1:])
    save(fig, out, "01_paired_effects")


def scatter(out, d):
    fig, axes = frame(
        2, 2, (10.3, 9.5), "Sound levels  /  first contact to 80 ms", sharex=True, sharey=True
    )
    s = pd.read_csv(out / "summary.csv").set_index(["scope", "model"])
    e = d[d.split != "Train"][[Y, "M0", "M4"]]
    x = np.arange(np.floor(e.min().min()) - 1, np.ceil(e.max().max()) + 2)
    for i, m in enumerate(["M0", "M4"]):
        for j, (scope, name) in enumerate([("RL", "Held-out RL"), ("Controller", "Controller")]):
            a = axes[i, j]
            g = d[d.split == scope]
            r = s.loc[scope, m]
            a.fill_between(x, x - 2, x + 2, color="#e5edf4", label="±2 dB")
            a.fill_between(x, x - 1, x + 1, color="#bfd0dc", label="±1 dB")
            a.plot(x, x, "--", lw=1, color="#344454")
            a.scatter(g[Y], g[m], s=11, color=C[m], alpha=0.52 if j == 0 else 0.25, edgecolors="none")
            a.set(xlim=x[[0, -1]], ylim=x[[0, -1]], aspect="equal", title=f"{name}   /   {m}")
            a.text(
                0.04,
                0.96,
                f"MAE {r.mae:.2f}     RMSE {r.rmse:.2f} dB\nR² {r.r2:.2f}     ρ {r.rho:.2f}     N {len(g):,}",
                va="top",
                transform=a.transAxes,
            )
            if i == 0 and j == 0:
                a.legend(loc="lower right", frameon=False)
            if i:
                a.set_xlabel("Measured (dBA)")
            if not j:
                a.set_ylabel("Predicted (dBA)")
    save(fig, out, "02_levels")


def diagonal(out):
    q = pd.read_csv(out / "diagonal_contrasts.csv")
    fig, axes = frame(1, 2, (11, 4.5), "Controller  /  the diagonal gap remains unresolved")
    a, b = axes
    cmd = [0.2, 0.4, 0.6, 0.8, 1.0]
    for m in [Y, "M0", "M3", "M4"]:
        h = q[q.model == m].set_index("scope").loc[[f"C{k:.1f}" for k in cmd]]
        a.plot(cmd, h.contrast, "o-", c=C[m], lw=1.8, label="Measured" if m == Y else m, ms=5)
        if m == Y:
            a.fill_between(cmd, h.lo.values, h.hi.values, color=C[m], alpha=0.1)
    a.axhline(0, color="#778697", lw=0.7)
    a.set(
        xticks=cmd,
        xlabel="Forward command (m/s)",
        ylabel="FR+RL minus FL+RR (dB)",
        title="Mean of recording contrasts",
    )
    a.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    h = pd.read_csv(out / "diagonal_metrics.csv").query("scope=='Focus'")
    for side, off, col in [(D1, -0.18, "#aa4c2a"), (D2, 0.18, "#147773")]:
        t = h[h.side == side].set_index("model").loc[list(MODELS)]
        b.bar(np.arange(5) + off, t.bias, width=0.34, label=side, color=col)
    b.axhline(0, color="#778697", lw=1)
    b.set(
        xticks=np.arange(5),
        xticklabels=list(MODELS),
        ylabel="Prediction minus measurement (dB)",
        title="Bias at 0.6 and 0.8 m/s",
        ylim=(-7.7, 1.4),
    )
    b.legend(ncol=2, frameon=False, loc="lower center")
    save(fig, out, "03_diagonal_gap")


def velocity(out, d):
    h = pd.read_csv(out / "velocity_bins.csv")
    fig, axes = frame(
        2,
        2,
        (11, 6.3),
        "Prediction error  /  0.1 m/s bins, mean ± one standard deviation",
        sharex=True,
        sharey=True,
    )
    for i, m in enumerate(["M0", "M4"]):
        for j, scope in enumerate(["RL", "Controller"]):
            a = axes[i, j]
            g = d[d.split == scope]
            b = h[(h.scope == scope) & (h.model == m)]
            a.axvspan(h.train_min.iloc[0], h.train_max.iloc[0], color="#e9f1e8", label="RL train range")
            a.axhline(0, c="#415365", lw=1)
            a.scatter(
                0.5 * (g.front_touchdown_speed_mps + g.rear_touchdown_speed_mps),
                g[m + "_error"],
                s=6,
                color=C[m],
                alpha=0.25,
                edgecolors="none",
            )
            a.errorbar(
                b.center,
                b["mean"],
                yerr=np.sqrt(b["var"]),
                fmt="o",
                ms=4,
                lw=1.4,
                c="#ae451e",
                capsize=2,
            )
            a.set_title(("Held-out RL" if not j else scope) + "   /   " + m)
            if not j:
                a.set_ylabel("Error (dB)")
            if i:
                a.set_xlabel("Mean effective touchdown velocity (m/s)")
            if not i and not j:
                a.legend(frameon=False, loc="lower left")
    save(fig, out, "04_velocity")


def examples(out, d):
    ids = pd.read_csv(out / "representatives.csv").set_index("scope")
    fig, axes = frame(3, 1, (11, 8), "Recordings nearest the median M0 MAE")
    for a, scope in zip(axes, ["RL", "Controller", "Focus"]):
        rid = ids.loc[scope, RID]
        g = d[d[RID] == rid].sort_values("time_s")
        for m in [Y, "M0", "M4"]:
            a.plot(
                g.time_s,
                g[m],
                marker="o",
                ms=3,
                lw=1.4,
                color=C[m],
                ls="--" if m == "M0" else "-",
                label="Measured" if m == Y else m,
            )
        a.set_ylabel("Sound level (dBA)")
        a.set_title(f"{scope}   /   {rid}    ·    {len(g)} pairs", loc="left", fontsize=11)
        if scope == "RL":
            a.legend(ncol=3, frameon=False, loc="upper right")
            a.margins(y=0.3)
    axes[-1].set_xlabel("Recording time (s)")
    save(fig, out, "05_examples")


def charts(out):
    (out / "figures").mkdir(exist_ok=True)
    d = pd.read_csv(out / "event_predictions.csv")
    compare(out)
    scatter(out, d)
    diagonal(out)
    velocity(out, d)
    examples(out, d)


if __name__ == "__main__":
    charts(OUT)
