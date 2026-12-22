from extract5 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = "#b84720"
B = "#007970"
N = "#243e5a"
U = "#3b67b0"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#a8b7c7",
        "text.color": N,
        "axes.labelcolor": N,
        "axes.titleweight": "bold",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)


def frame(n, k, size, title):
    fig, ax = plt.subplots(n, k, figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=15, weight="bold")
    for v in ax.flat:
        v.grid(c="#e0e8ef", lw=0.65)
    return fig, ax


def save(fig, out, name):
    for ext in ["pdf", "png"]:
        fig.savefig(out / "figures" / (name + "." + ext), dpi=300, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def charts(out):
    (out / "figures").mkdir(exist_ok=True)

    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    t = read("sweep").query('scope=="Focus" & metric=="L25_50"')
    q = t.set_index(["grid", "threshold"]).loc[
        [
            ("held200", 40),
            ("ticks200", 40),
            ("native", 40),
            ("bridge10", 40),
            ("bridge20", 40),
            ("bridge40", 40),
            ("held200", 0),
        ]
    ]
    labels = [
        "Original 200 Hz",
        "Integer ticks",
        "Native",
        "Native + 10 ms",
        "Native + 20 ms",
        "Native + 40 ms",
        "200 Hz, no minimum",
    ]
    fig, (a, b) = frame(
        1, 2, (11.5, 5.2), "Short interruptions change pair counts more than the sound gap"
    )
    for k, col, pad, l in [("fr_rl", A, -0.18, D1), ("fl_rr", B, 0.18, D2)]:
        bars = a.barh(np.arange(len(q)) + pad, q[k], height=0.33, color=col, label=l)
        a.bar_label(bars, padding=3, fontsize=8)
    a.set(
        yticks=range(len(q)),
        yticklabels=labels,
        ylim=(6.6, -1.2),
        xlim=(0, 720),
        xlabel="Detected diagonal pairs",
    )
    a.legend(loc="upper left", ncol=2, frameon=False)
    for j, r in enumerate(q.itertuples()):
        b.plot([r.lo, r.hi], [j, j], c=N, lw=2)
        b.scatter(r.delta, j, c=N, s=46, zorder=3)
        b.text(9.35, j, f"{r.delta:.2f}", ha="right", va="center")
    b.set(
        yticks=range(len(q)),
        yticklabels=[],
        ylim=a.get_ylim(),
        xlim=(0, 9.6),
        xlabel="FR+RL minus FL+RR at 25–50 ms (dB)",
    )
    a.set_title("0.6 and 0.8 m/s commands")
    b.set_title("Mean gap and 95% recording interval")
    save(fig, out, "01_detection")
    fig, (a, b) = frame(1, 2, (11, 4.6), "Front-foot timing   /   selection and command speed")
    f = read("front_summary").query("metric=='L25_50'")
    h = f.query("scope=='Focus'").set_index("selection").loc[["paired", "single", "all", "near"]]
    for j, r in enumerate(h.itertuples()):
        a.plot([r.lo, r.hi], [j, j], c=N, lw=2)
        a.scatter(r.delta, j, c=A, s=53, zorder=3)
        a.text(9.3, j, f"{r.delta:.2f}", va="center", ha="right")
    a.set(
        yticks=range(4),
        yticklabels=["Paired only", "Singles only", "All fronts", "Adjacent fronts"],
        ylim=(3.5, -0.5),
        xlim=(0, 9.6),
        xlabel="FR minus FL at 25–50 ms (dB)",
        title="0.6 and 0.8 m/s commands",
    )
    speeds = [0.2, 0.4, 0.6, 0.8, 1.0]
    for k, c, l in [("paired", N, "Paired only"), ("all", B, "All fronts")]:
        d = f[f.selection == k].set_index("scope").loc[[f"C{w:.1f}" for w in speeds]]
        b.plot(speeds, d.delta, "o-", color=c, label=l, lw=2)
        b.fill_between(speeds, d.lo.values, d.hi.values, color=c, alpha=0.10)
    b.set(
        xticks=speeds,
        xlabel="Forward command (m/s)",
        ylabel="FR minus FL (dB)",
        title="All controller commands",
    )
    b.legend(frameon=False, loc="upper left")
    save(fig, out, "02_selection")
    d = read("focus_profiles")
    fig, axes = frame(
        3, 2, (11.4, 8.2), "First contact   /   acoustic and sensor profiles at 0.6 and 0.8 m/s"
    )
    for j, (leg, name) in enumerate([("RL", D1), ("RR", D2)]):
        for i, (k, l) in enumerate(
            [
                ("level", "Sound level (dBA)"),
                ("rear", "Rear load (sensor units)"),
                ("acc", "Acceleration norm (m/s²)"),
            ]
        ):
            a = axes[i, j]
            a.axvspan(25, 50, color="#efe8cd", alpha=0.65)
            for short, c, tag in [(False, N, "≥40 ms"), (True, A, "<40 ms")]:
                h = d[(d.leg == leg) & (d.short == short)]
                a.plot(h.ms + 2.5, h[k], "o-", color=c, ms=3, lw=2, label=tag)
            a.set(
                xlim=(0, 80),
                ylim=(
                    d[k].min() - 0.12 * d[k].max() + (0.10 * d[k].max() if not i else 0),
                    d[k].max() * 1.04,
                ),
            )
            if not j:
                a.set_ylabel(l)
            if not i:
                a.set_title(name + "   /   first rear pulse")
                a.legend(loc="upper right", fontsize=8, frameon=False)
            if i == 2:
                a.set_xlabel("Time from first contact (ms)")
    save(fig, out, "03_profiles")
    h = read("path_sensitivity").query("scope=='Focus'").set_index("feature")
    fig, (a, b) = frame(1, 2, (11, 4.6), "Sensitivity checks   /   distance and detection thresholds")
    for k, c, l in [("front", A, "Front only"), ("pair", N, "Equal power"), ("rear", B, "Rear only")]:
        v = h.loc[[tag + "_" + k for tag in ["right", "center", "left"]]]
        a.plot([-0.1, 0, 0.1], v.delta, "o-", c=c, label=l)
    a.axhline(0, color="#737f8d", lw=0.8)
    a.set(
        xticks=[-0.1, 0, 0.1],
        xlabel="Assumed lateral mic offset (m, left positive)",
        ylabel="FR+RL minus FL+RR (dB)",
        title="Distance alone, three source assumptions",
        ylim=(-1.95, 1.5),
    )
    a.legend(loc="lower center", ncol=3, frameon=False, fontsize=8)
    for k, c, l in [
        ("held200", A, "Original 200 Hz"),
        ("ticks200", N, "Integer ticks"),
        ("native", B, "Native"),
    ]:
        h = t[t.grid == k].sort_values("threshold")
        b.plot(h.threshold, h.fr_rl + h.fl_rr, "o-", color=c, label=l)
    b.set(
        xticks=[0, 10, 20, 30, 40],
        xlabel="Minimum stance duration (ms)",
        ylabel="Number of diagonal pairs",
        title="Detected pairs at 0.6 and 0.8 m/s",
    )
    b.legend(loc="lower left", frameon=False)
    save(fig, out, "04_sensitivity")


if __name__ == "__main__":
    charts(OUT)
