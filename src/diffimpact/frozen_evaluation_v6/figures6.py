"""Figures for the mirrored work study."""

from inputs6 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

A = "#be4623"
B = "#007571"
N = "#213850"
U = "#3963a1"
names = ["Landing front", "Landing rear", "Other front", "Other rear"]
labels = [a + "  /  " + j for a in names for j in JOINTS]
sides = [(D1, A), (D2, B)]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#b5c2ca",
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.labelcolor": N,
        "text.color": N,
        "pdf.fonttype": 42,
    }
)


def save(out, fig, k):
    for ext in ["png", "pdf"]:
        fig.savefig(out / "figures" / (k + "." + ext), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def frame(n, k, size, title, **kw):
    fig, ax = plt.subplots(n, k, figsize=size, layout="constrained", **kw)
    fig.suptitle(title, fontsize=15, weight="bold")
    for v in ax.flat:
        v.grid(c="#e3eaf0", lw=0.65)
    return fig, ax


def timeplot(ax, q, k, channel):
    ax.axvspan(25, 50, color="#f5e9ce", alpha=0.85)
    ax.axvline(0, color=N, lw=0.9, ls="--")
    for side, c in sides:
        t = q[(q.metric == k) & (q.channel == channel) & (q.side == side)]
        ax.plot(t.start_ms + 2.5, t.value, lw=1.9, c=c, label=side)
    ax.set(xlim=(-50, 100), xticks=np.arange(-50, 101, 25))


def charts(out):
    def read(k):
        return pd.read_csv(out / (k + ".csv"))

    (out / "figures").mkdir(exist_ok=True)
    q = read("matched_profiles")
    fig, axes = frame(
        2, 2, (11.3, 6.5), "Matched landings   /   sound and absolute joint power", sharex=True
    )
    for a, channel, title in zip(
        axes.flat,
        ["audio", "total", "landing_front", "landing_rear"],
        ["Measured sound", "All 12 joints", "Landing front leg", "Landing rear leg"],
    ):
        timeplot(a, q, "sound" if channel == "audio" else "abs_power", channel)
        a.set(title=title, ylabel="Sound level (dBA)" if channel == "audio" else "Absolute power (W)")
    axes[0, 0].legend(loc="upper left", frameon=False)
    for a in axes[-1]:
        a.set_xlabel("Time from first touchdown (ms)")
    save(out, fig, "01_profiles")

    d = (
        read("contrasts")
        .query("window=='25_50' & scope=='Focus' & subset=='matched'")
        .set_index("feature")
    )
    fig, axes = frame(
        1, 2, (11.4, 6.2), "FR+RL minus mirrored FL+RR   /   25–50 ms, 123 comparisons", sharey=True
    )
    for ax, k, title in zip(
        axes, ["work", "jump"], ["Absolute mechanical work (mJ)", "Largest 5 ms torque change (N·m)"]
    ):
        f = 1000 if k == "work" else 1
        ax.axvline(0, color=N, lw=0.8)
        for i, name in enumerate(col(k)):
            r = d.loc[name]
            c = A if r.delta > 0 else B
            ax.plot([r.lo * f, r.hi * f], [i, i], c=c, lw=2)
            ax.scatter(
                r.delta * f,
                i,
                s=50,
                facecolors=c if r.p_max < 0.05 else "white",
                edgecolors=c,
                lw=1.6,
                zorder=3,
            )
        for y in [2.5, 5.5, 8.5]:
            ax.axhline(y, c="#95a7b2", lw=0.8)
        ax.set(
            yticks=range(12),
            yticklabels=labels,
            ylim=(11.6, -0.6),
            xlabel="Difference and 95% recording interval",
            title=title,
        )
    save(out, fig, "02_joint_differences")

    fig, axes = frame(
        3, 4, (15, 8.4), "Mirrored landing profiles   /   three joint axes per leg", sharex=True
    )
    # Use joint-specific line styles with one legend for each row.
    for i, (k, unit) in enumerate(
        [
            ("torque", "Torque (N·m)"),
            ("omega", "Angular velocity (rad/s)"),
            ("power", "Signed power (W)"),
        ]
    ):
        for j, (role, name) in enumerate(zip(ROLES, names)):
            ax = axes[i, j]
            ax.axvspan(25, 50, color="#f5e9ce")
            ax.axvline(0, c=N, lw=0.8)
            for joint, ls in zip(JOINTS, [":", "--", "-"]):
                for side, c in sides:
                    h = q[(q.metric == k) & (q.channel == role + "_" + joint) & (q.side == side)]
                    ax.plot(h.start_ms + 2.5, h.value, c=c, ls=ls, lw=1.6)
            ax.set(xlim=(-50, 100), xticks=[-50, 0, 25, 50, 100])
            if not i:
                ax.set_title(name)
            if not j:
                ax.set_ylabel(unit)
            if i == 2:
                ax.set_xlabel("Time (ms)")
    handles = [Line2D([], [], c=c, label=l) for l, c in sides] + [
        Line2D([], [], ls=l, c=N, label=k) for l, k in zip([":", "--", "-"], JOINTS)
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.055), frameon=False, ncol=5)
    save(out, fig, "03_joint_profiles")

    fig, axes = frame(
        1, 2, (12, 6.7), "Rank associations   /   25–50 ms mechanical features", sharey=True
    )
    for ax, tab, title in zip(
        axes,
        [read("within_associations").query("subset=='all'"), read("matched_associations")],
        ["Within recording and diagonal", "Within recording, matched differences"],
    ):
        t = tab[tab.scope == "Focus"].set_index(["feature", "target"])
        mat = np.array(
            [
                [
                    t.loc[(k + "__" + j, y), "rho"]
                    for k in ["work", "jump"]
                    for y in ["L25_50", "residual_db"]
                ]
                for j in LABELS
            ]
        )
        ax.grid(False)
        ax.imshow(mat, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                f"{v:+.2f}",
                ha="center",
                va="center",
                color=N if abs(v) < 0.26 else "white",
                fontsize=9,
            )
        ax.set(
            yticks=range(12),
            yticklabels=labels,
            xticks=range(4),
            xticklabels=["Work\nSound", "Work\nResidual", "Δ torque\nSound", "Δ torque\nResidual"],
            title=title,
        )
        ax.axvline(1.5, c="white", lw=2)
        for i in [2.5, 5.5, 8.5]:
            ax.axhline(i, c="white", lw=2)
    save(out, fig, "04_associations")

    fig, (a, b) = frame(1, 2, (11.8, 4.6), "Work distribution and prediction residuals")
    w = read("exploratory_means").query("feature=='rear_share' & window!='0_80'")
    for k, c, l in [("left", A, D1), ("right", B, D2)]:
        a.plot(np.arange(5), w[k] * 100, c=c, marker="o", label=l, lw=2)
    a.set(
        xticks=range(5),
        xticklabels=["−50–0", "0–25", "25–50", "50–80", "80–100"],
        title="Rear share of landing-pair work",
        xlabel="Time window (ms)",
        ylabel="Mean event share (%)",
        ylim=(38, 86),
    )
    a.legend(frameon=False)
    e = read("exploratory_correlations").query(
        "target=='residual_db' & method=='within' & window=='25_50'"
    )
    for k, c, off, label in [
        ("jump__landing_rear_hip", U, -0.12, "Rear hip torque change"),
        ("rear_share", B, 0.12, "Rear work share"),
    ]:
        u = e[e.feature == k].set_index("scope").loc[["Focus", "Other", "RL"]]
        for j, r in enumerate(u.itertuples()):
            b.plot([r.lo, r.hi], [j + off] * 2, c=c, lw=2)
            b.scatter(r.rho, j + off, c=c, s=50, zorder=3, label=label if not j else None)
    b.axvline(0, c=N, lw=0.8)
    b.legend(frameon=False, loc="lower left", fontsize=9)
    b.set(
        yticks=[0, 1, 2],
        yticklabels=["Focus", "Other commands", "Held-out RL"],
        ylim=(2.94, -0.6),
        xlabel="Partial rank correlation",
        title="Association with M0 residual",
    )
    save(out, fig, "05_transfer")


if __name__ == "__main__":
    charts(OUT)
