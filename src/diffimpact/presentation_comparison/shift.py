"""Descriptive gap reduction against M0, paired across models, recording resampling by domain."""

from data import *
from charts import plt, N, COL, save
from scipy.stats import spearmanr


def summarize(d):
    rng = np.random.default_rng(1026)

    def estimates(g):
        y = g[Y].to_numpy()[:, None]
        e = g[ALL].values - y
        sums = pd.DataFrame(abs(e)).groupby(g[RID].to_numpy()).sum()
        counts = g.groupby(RID).size().reindex(sums.index)
        n = len(sums)
        w = rng.multinomial(n, np.ones(n) / n, size=5000)
        return abs(e).mean(0), (w @ sums.values) / (w @ counts.values)[:, None]

    c = d[d.policy == "Controller"]
    r = d[d.policy == "RL"]
    a, bd = estimates(r)
    # Same cluster ordering as the release, with independent draws by domain.
    f, bf = estimates(r[r.motion == "Forward"])
    b, bc = estimates(c)
    out = []
    for ref, q, z in [("RL", a, bd), ("Forward", f, bf)]:
        gap = b - q
        diff = gap[0] - gap
        draw = bc - z
        sim = draw[:, 0:1] - draw
        for j, m in enumerate(ALL):
            er = c[m] - c[Y]
            ae = abs(er).groupby(c[RID]).mean()
            base = abs(c.M0 - c[Y]).groupby(c[RID]).mean()
            centered = c[[Y, m]] - c.groupby(RID)[[Y, m]].transform("mean")
            lo, hi = np.percentile(sim[:, j], [2.5, 97.5])
            out.append(
                dict(
                    reference=ref,
                    model=m,
                    rl_mae=q[j],
                    controller_mae=b[j],
                    gap_db=gap[j],
                    gap_reduction_db=diff[j],
                    gap_reduction_pct=100 * diff[j] / gap[0],
                    reduction_low95=lo,
                    reduction_high95=hi,
                    controller_improvement_pct=100 * (b[0] - b[j]) / b[0],
                    controller_improved_recordings=int((ae < base).sum()),
                    controller_under5_pct=100 * (er < -5).mean(),
                    controller_r2=1 - np.mean(er**2) / np.var(c[Y]),
                    controller_centered_rho=spearmanr(centered).statistic,
                )
            )
    return pd.DataFrame(out)


def plot(table, out):
    q = table[table.reference == "RL"].set_index("model").loc[["M0", "M3", "M4", "M6"]]
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 6.1), gridspec_kw={"width_ratios": [1.27, 1]})
    fig.subplots_adjust(left=0.145, right=0.976, top=0.773, bottom=0.245, wspace=0.14)
    fig.text(
        0.031,
        0.923,
        "Cross-gait prediction   /   MAE gap versus held-out RL",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.031,
        0.861,
        "Same 155 RL and 2,107 controller events across models. Positive reduction means a narrower gap.",
        fontsize=12,
    )
    a, b = axs
    for ax in axs:
        ax.set_ylim(3.55, -0.55)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for i, r in enumerate(q.itertuples()):
        a.plot([r.rl_mae, r.controller_mae], [i, i], lw=3, color="#b2c2d2")
        for k, v, off in [("RL", r.rl_mae, -0.09), ("Controller", r.controller_mae, 0.09)]:
            a.scatter(
                v,
                i,
                color=COL[k],
                s=100,
                edgecolors="white",
                zorder=3,
                label=LABELS[k] if i == 0 else None,
            )
            a.text(
                v + off,
                i,
                f"{v:.3f}",
                ha="right" if off < 0 else "left",
                va="center",
                color=COL[k],
                weight="bold",
                fontsize=10,
            )
        a.text(
            (r.rl_mae + r.controller_mae) / 2, i - 0.15, f"{r.gap_db:.3f} dB", ha="center", fontsize=10
        )
        if i == 0:
            b.text(0.025, i, "Reference", va="center", color="#677889")
        else:
            b.plot([r.reduction_low95, r.reduction_high95], [i, i], color="#156e66", lw=2)
            b.scatter(r.gap_reduction_db, i, color="#156e66", s=68, zorder=3)
            b.text(
                0.79,
                i,
                f"{r.gap_reduction_pct:.1f}%",
                va="center",
                ha="right",
                weight="bold",
                color="#156e66",
            )
    a.set(
        yticks=np.arange(4),
        yticklabels=["M0   Frozen", "M3   Speed", "M4   Combined", "M6   Time windows"],
        xlim=(0.32, 3.38),
        xlabel="Mean absolute error (dB)",
    )
    b.set(
        yticks=[],
        xlim=(-0.035, 0.82),
        xticks=[0, 0.15, 0.30, 0.45, 0.60],
        xlabel="Gap reduction vs. M0 (dB), 95% interval",
    )
    b.axvline(0, color=N, lw=0.9)
    a.set_title("Controller MAE − RL MAE", fontsize=13, pad=12)
    b.set_title("Reduction in the MAE gap", fontsize=13, pad=12)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=2)
    fig.text(
        0.5,
        0.038,
        "Exploratory comparison   ·   5,000 recording bootstrap draws   ·   M6 has slightly higher RL MAE than M0",
        ha="center",
        fontsize=10,
    )
    save(fig, out, "mae_gap_reduction")


if __name__ == "__main__":
    t = summarize(pd.read_csv(DEST / "all_models.csv"))
    t.to_csv(DEST / "mae_gap_reduction.csv", index=False)
    plot(t, DEST / "figures")
