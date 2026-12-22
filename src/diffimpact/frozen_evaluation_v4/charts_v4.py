from study import *
from charts_v3 import frame, save, plt

navy = "#213b53"
green = "#077d73"
red = "#c24e24"
blue = "#3262af"


def charts(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    (out / "figures").mkdir(exist_ok=True)
    d = read("event_predictions")
    p = read("matched_pairs")
    p = p[(p.scale == 1) & p[RID].isin(scopes(d)["Focus"][RID])]
    s = read("matched_summary").query("scope=='Focus' & scale==1 & scenario=='main'").set_index("metric")
    fig, (a, b) = frame(1, 2, (11.5, 4.8), "Matched diagonal contrasts   /   0.6 and 0.8 m/s commands")
    sel = s.loc[["context_-50_0", *W, "context_80_150"]]
    for i, r in enumerate(sel.itertuples()):
        a.bar(i, r.delta, color=red if i == 2 else navy, width=0.63)
        a.plot([i, i], [r.lo, r.hi], c="#64819b", lw=2.3)
        a.text(i, r.hi + 0.23, f"{r.delta:.2f}", ha="center", fontsize=10)
    a.axhline(0, color=navy, lw=0.7)
    a.set(
        xticks=range(5),
        xticklabels=["−50–0", "0–25", "25–50", "50–80", "80–150"],
        xlabel="Time from first touchdown (ms)",
        ylabel="FR+RL minus FL+RR (dB)",
        title="Measured gap by time window",
        ylim=(-1.5, 10),
    )
    u = p.groupby(RID)[["L25_50", "M6_L25_50"]].mean().sort_values("L25_50")
    for i, (x, y) in enumerate(u.values):
        b.plot([i + 1, i + 1], [x, y], c="#b9c5d2", lw=1.5)
    for k, c, l in [("L25_50", red, "Measured"), ("M6_L25_50", green, "M6")]:
        b.scatter(range(1, len(u) + 1), u[k], label=l, c=c, zorder=3, s=40)
    b.set(
        xticks=range(1, 13),
        xlabel="Recording, sorted by measured gap",
        ylabel="FR+RL minus FL+RR (dB)",
        title="25–50 ms   /   123 matched comparisons",
        ylim=(-1, 11),
    )
    b.legend(loc="center left", frameon=False)
    save(fig, out, "01_matched_gap")
    fig, (a, b) = frame(
        1, 2, (11.5, 4.8), "Controller   /   error and ranking move in opposite directions"
    )
    q = read("summary").query("scope=='Controller'").set_index("model").loc[MODELS]
    for ax, k, t, f in [
        (a, "mae", "MAE (dB)   ·   lower is better", 1),
        (b, "accuracy", "Within-recording order correct (%)   ·   higher is better", 100),
    ]:
        e = read("intervals").query("scope=='Controller' & metric==@k").set_index("model").loc[MODELS]
        for i, m in enumerate(MODELS):
            r = e.loc[m]
            c = red if m == "M6" else green if m == "M4" else navy
            ax.plot([r.lo * f, r.hi * f], [i, i], lw=2, c=c)
            ax.scatter(r.value * f, i, c=c, s=50, zorder=3)
            ax.text(
                0.98,
                i,
                f"{r.value*f:.3f}" if f == 1 else f"{r.value*f:.2f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                color=c,
                weight="bold",
            )
        x, y = ax.get_xlim()
        ax.set(
            yticks=range(len(q)),
            yticklabels=MODELS,
            ylim=(6.5, -0.5),
            xlim=(x, y + (y - x) * 0.22),
            xlabel="Estimate and 95% recording interval",
        )
        ax.set_title(t, fontsize=10.5)
    save(fig, out, "02_model_comparison")
    fig, (a, b) = frame(1, 2, (11.4, 4.6), "Sensitivity to timing and sensor measurements")
    q = read("time_sensitivity")
    for k, c in [("Focus", red), ("Controller", blue)]:
        h = q[q.scope == k]
        a.plot(range(len(h)), h.delta, "o-", c=c, label=k)
        a.fill_between(np.arange(len(h)), h.lo.values, h.hi.values, color=c, alpha=0.12)
    a.set(
        xticks=range(6),
        xticklabels=["0.4", "1", "2", "5", "10", "40"],
        xlabel="Maximum time separation (s)",
        ylabel="FR+RL minus FL+RR (dB)",
        title="25–50 ms gap after re-matching",
        ylim=(0, 10),
    )
    a.legend(loc="lower right", frameon=False)
    q = read("matched_associations").query("scale==1")
    for k, c, off in [("Focus", red, -0.1), ("Controller", blue, 0.1)]:
        h = q[q.scope == k].set_index("feature").loc[S]
        for i, r in enumerate(h.itertuples()):
            b.plot([r.lo, r.hi], [i + off] * 2, c=c, lw=2)
            b.scatter(r.rho, i + off, c=c, s=38, zorder=3, label=k if i == 0 else None)
    b.axvline(0, color=navy, lw=0.7)
    b.set(
        yticks=range(4),
        yticklabels=["Front recovery", "Rear recovery", "Acceleration", "Angular rate"],
        xlabel="Within-recording rank correlation",
        title="Sensor gap vs. sound gap",
        ylim=(4.3, -0.5),
    )
    b.legend(frameon=False, loc="lower center", ncol=2, fontsize=9)
    save(fig, out, "03_sensitivity")
    fig, axes = frame(2, 2, (10, 7.5), "Simulation transfer   /   30 paired recording medians")
    t = read("transfer_recordings")
    for ax, k, name in zip(
        axes.flat,
        [S[2], S[3], "M5_gain_db", "M6_gain_db"],
        [
            "Acceleration RMS (m/s²)",
            "Angular rate RMS (rad/s)",
            "M5 impact gain (dB)",
            "M6 impact gain (dB)",
        ],
    ):
        x = t["real_" + k]
        y = t["sim_" + k]
        span = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(span, span, "--", lw=1, c=navy)
        ax.scatter(x, y, color=green, s=32, alpha=0.8)
        ax.set(
            xlabel="Real",
            ylabel="Simulation",
            title=f"{name}    ρ = {metrics.corr(x.values,y.values,True):.2f}",
            aspect="equal",
        )
    save(fig, out, "04_transfer")


if __name__ == "__main__":
    charts(OUT)
