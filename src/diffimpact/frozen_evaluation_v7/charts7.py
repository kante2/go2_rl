"""Separate pure transfer and adaptation results. Never combine predictions across designs."""

from cohort7 import *

sys.path.insert(0, str(HERE.parent / "presentation_comparison"))
import charts as slides
import data as slide_data
from charts import plt, canvas, save, N
from evaluate7 import DESIGNS

C = {
    "M0": "#52647b",
    "M3": "#94733a",
    "M9": "#036eaa",
    "M10": "#007761",
    "MLP": "#a14c7f",
    "MD_MLP": "#a14c7f",
}
slides.NAMES.update(
    M9="RL training only · Residual + Group DRO", M10="Mixed training · Held-out recordings"
)


def comparison(out, design, d, m):
    folder = out / ("comparison" if m == "M9" else "mixed_comparison")
    fig = folder / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    h = slide_data.selected(d, m)
    assert h[slide_data.Z].between(*slides.LIM).all() and h[Y].between(*slides.LIM).all()
    h.to_csv(folder / "measured_vs_predicted.csv", index=False)
    rep = []
    for scope, g in h.groupby("policy"):
        g.to_csv(
            folder
            / (
                "rl_walking_measured_vs_predicted.csv"
                if scope == "RL"
                else "controller_test_measured_vs_predicted.csv"
            ),
            index=False,
        )
        b = abs(g.M0 - g[Y]) if "M0" in g else abs(d.loc[g.index, "M0"] - g[Y])
        rec = b.groupby(g[RID]).mean()
        rid = (rec - rec.median()).abs().idxmin()
        if scope == "RL" or design == "rl_only":
            rid = pd.read_csv(FILES[4]).set_index("scope").loc[scope, RID]
        assert abs(rec[rid] - rec.median()) <= (rec - rec.median()).abs().min() + 1e-8
        rep.append(dict(policy=scope, recording_id=rid, median_base_mae=rec.median(), base_mae=rec[rid]))
    r = pd.DataFrame(rep)
    r.to_csv(folder / "representatives.csv", index=False)
    h[h[RID].isin(r[RID])].to_csv(folder / "representative_timeseries.csv", index=False)
    t = pd.DataFrame([j for k in slides.LABELS for j in slide_data.intervals(h[h.policy == k])])
    t.to_csv(folder / "performance_comparison.csv", index=False)
    motion = pd.DataFrame(
        [
            dict(policy=p, motion=k, **slide_data.metrics(g))
            for (p, k), g in h.groupby(["policy", "motion"])
        ]
    )
    motion.to_csv(folder / "motion_metrics.csv", index=False)
    slides.distribution(h, fig)
    slides.scatter(h, m, fig)
    slides.timeseries(h, m, fig, r)
    slides.performance(t, m, fig)
    slides.motion(motion, m, fig)


def effects(out, folder):
    d = pd.read_csv(out / "paired_deltas.csv")
    t = d[(d.design == "rl_only") & (d.reference == "M0")]
    fig, axes = canvas(
        1, 3, 14, 5.5, "RL training only   /   change from frozen DiffImpact and 95% recording intervals"
    )
    order = ["MLP", "MLP_DRO", "M7", "M8_ERM", "M8", "M9"]
    for j, (scope, key, title, f) in enumerate(
        [
            ("RL", "mae", "Held-out RL MAE (dB)", 1),
            ("Controller", "mae", "Controller MAE (dB)", 1),
            ("Controller", "under5", "Controller >5 dB underprediction (pp)", 100),
        ]
    ):
        a = axes[0, j]
        tab = t[(t.scope == scope) & (t.metric == key)].set_index("model")
        for i, m in enumerate(order):
            q = tab.loc[m]
            c = C.get(m, N)
            a.plot(np.array([q.lo, q.hi]) * f, [i, i], color=c, lw=2.4)
            a.scatter(q.delta * f, i, c=c, edgecolors="white", s=66, zorder=3)
            a.text(
                0.98,
                i,
                f"{q.delta*f:+.2f}",
                color=c,
                transform=a.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=10,
            )
        a.axvline(0, color=N, lw=1)
        l, r = a.get_xlim()
        a.set(
            yticks=np.arange(len(order)),
            yticklabels=[k.replace("_", " ") for k in order] if j == 0 else [],
            xlim=(l, r + 0.30 * (r - l)),
            ylim=(5.5, -0.5),
            xlabel="← Lower is better",
        )
        a.set_title(title, fontsize=11.5)
    save(fig, folder, "01_transfer_effects")


def panels(out, folder):
    a = pd.read_csv(out / "mixed_loco_events.csv")
    fig, axes = canvas(
        1, 3, 15.5, 5.8, "Controller walking   /   same 2,107 events, different training data"
    )
    for ax, m, l in zip(
        axes[0],
        ["M0", "M9", "M10"],
        ["M0  ·  Frozen", "M9  ·  RL only", "M10  ·  Mixed, speed held out"],
    ):
        h = a.assign(predicted_dba=a[m])
        assert h.predicted_dba.between(*slides.LIM).all()
        slides.panel(ax, h, "Controller", l, compact=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, folder, "02_controller_predictions")

    sub = pd.read_csv(out / "subgroups.csv")
    sub = sub[
        (sub.design == "mixed_loco") & (sub.scope == "Controller") & (sub.variable == "cmd")
    ].copy()
    sub["speed"] = sub.group.astype(float)
    fig, axes = canvas(
        1, 2, 12, 5.3, "Controller by command   /   M10 and MD-MLP exclude that controller speed"
    )
    for ax, metric, title in zip(
        axes[0], ["mae", "bias"], ["MAE (dB)", "Prediction minus measurement (dB)"]
    ):
        for m, mark in [("M0", "o"), ("M9", "s"), ("M10", "D"), ("MD_MLP", "^")]:
            g = sub[sub.model == m].sort_values("speed")
            ax.plot(
                g.speed,
                g[metric],
                marker=mark,
                ls="--" if m == "MD_MLP" else "-",
                color=C[m],
                lw=2,
                label=m.replace("_", "-"),
            )
        if metric == "bias":
            ax.axhline(0, color=N, lw=0.9)
        ax.set(xticks=P["commands"], xlabel="Commanded forward speed (m/s)", ylabel=title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, folder, "03_speed_holdout")
    s = pd.read_csv(out / "summary.csv").query("scope=='Controller'")
    fig, axes = canvas(1, 2, 12.8, 5.5, "Adaptation study   /   common test events within each panel")
    order = ["M0", "M3", "M7", "M9", "M10", "MD_MLP"]
    for ax, design, title in zip(
        axes[0],
        ["mixed_fixed", "mixed_loco"],
        ["5 held-out recordings  ·  370 pairs", "Five held-out speed folds  ·  2,107 pairs"],
    ):
        t = s[s.design == design].set_index("model").loc[order]
        bars = ax.barh(range(len(t)), t.mae, color=[C.get(k, "#7c899f") for k in order], height=0.61)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
        ax.set(
            yticks=range(len(t)),
            yticklabels=[m.replace("_", "-") for m in order],
            ylim=(5.6, -0.6),
            xlim=(0, 3.55),
            xlabel="Controller MAE (dB)",
        )
        ax.set_title(title, fontsize=12)
        ax.axhline(3.5, color=N, ls="--", lw=0.8)
    save(fig, folder, "04_adaptation")


def charts(out):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    effects(out, folder)
    panels(out, folder)
    for k, m in [("rl_only", "M9"), ("mixed_fixed", "M10")]:
        comparison(out, k, pd.read_csv(out / (k + "_events.csv")), m)


if __name__ == "__main__":
    charts(OUT)
