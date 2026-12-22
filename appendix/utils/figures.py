"""Render every panel directly from persisted metrics. Each panel also has its own data table."""

from utils.stats import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from functools import partial

BLUE, ORANGE, INK, TEAL, GRAY = "#2474D2", "#E87526", "#182A40", "#008372", "#748397"
REAL, SIM = "#F47230", "#00A888"
COL = {
    "RL": BLUE,
    "Controller": ORANGE,
    "Baseline": "#238ED2",
    "QuietPaw": "#489E32",
    "QPace": "#DF5277",
    "M0": GRAY,
    "M12": TEAL,
    "PE": "#1c559d",
    "Real": REAL,
    "MuJoCo": SIM,
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#adb9c8",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e3e8ee",
        "grid.linewidth": 0.7,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "legend.fontsize": 10,
        "axes.labelpad": 6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "lines.linewidth": 2.1,
    }
)


def legend(ax, n=3, **kw):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=n,
        columnspacing=1.3,
        handlelength=1.6,
        borderaxespad=0.1,
        **kw,
    )


def bars(ax, labels, series, colors, ylabel, errors=None):
    ax.grid(axis="x", visible=False)
    w = 0.8 / len(series)
    for j, ((name, y), c) in enumerate(zip(series.items(), colors)):
        x = np.arange(len(labels)) + (j - (len(series) - 1) / 2) * w
        ax.bar(x, y, w * 0.93, color=c, label=name)
        if errors is not None:
            low, high = errors[j]
            ax.vlines(x, low, high, color=INK, lw=1.2)
            for v in (low, high):
                ax.hlines(v, x - 0.05, x + 0.05, color=INK, lw=1.2)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        legend(ax)
    if ax.get_ylim()[0] < 0:
        ax.axhline(0, color=INK, lw=0.8)


def parity(ax, limits):
    ax.plot(limits, limits, ls="--", lw=1.4, color=GRAY, zorder=0)
    ax.set(
        xlim=limits,
        ylim=limits,
        aspect="equal",
        xlabel="Measured level (dBA)",
        ylabel="Predicted level (dBA)",
    )


def render(i, items, combos):
    out = directory(i) / "figures"
    out.mkdir(exist_ok=True)
    specs = {key: (title, data, func) for key, title, data, func in items}
    for fname, keys in [(key, [key]) for key in specs] + combos:
        tables = []
        fig, axs = plt.subplots(
            1, len(keys), figsize=(6.35 * len(keys), 4.65), layout="constrained", squeeze=False
        )
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12, wspace=0.08)
        for ax, key in zip(axs.flat, keys):
            title, d, draw = specs[key]
            assert not d.empty
            tables.append(d.assign(panel=key))
            draw(ax, d)
            for line in ax.lines:
                if line.get_transform() == ax.transData:
                    for arr, lims in [
                        (line.get_ydata(), ax.get_ylim()),
                        (line.get_xdata(), ax.get_xlim()),
                    ]:
                        vals = np.asarray(arr, dtype=float)
                        assert not ((vals < min(lims) - 1e-7) | (vals > max(lims) + 1e-7)).any(), (
                            key,
                            lims,
                            vals,
                        )
            ax.set_title(title, pad=33 if ax.get_legend() else 12, fontsize=13)
        plotted = pd.concat(tables, ignore_index=True)
        plotted.to_csv(out / (fname + ".csv"), index=False)
        check = pd.read_csv(out / (fname + ".csv"), float_precision="round_trip")
        numeric = plotted.select_dtypes(include="number").columns
        np.testing.assert_allclose(
            plotted[numeric].values, check[numeric].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        assert list(check.panel) == list(plotted.panel)
        for suffix in ("", "_ppt"):
            if suffix:
                for ax in axs.flat:
                    ax.set_title("")
            for ext in ["png", "svg", "pdf"]:
                fig.savefig(out / (fname + suffix + "." + ext), dpi=300)
        plt.close(fig)


def ranking_plot(ax, d, gap):
    g = d[d.source == "Real"]
    labs = [
        ("Cross-\npolicy" if s == "Cross-policy" else s)
        + ("\nN/A" if not n else f"\n{int(n)} pairs" if n != 1 else "\n1 pair")
        for s, n in zip(g.condition, g.total)
    ]
    bars(
        ax,
        labs,
        {s + " inputs": d[d.source == s].accuracy_pct for s in ["Real", "MuJoCo"]},
        [REAL, SIM],
        "Ranking accuracy (%)",
    )
    ax.set(
        ylim=(0, 105),
        yticks=range(0, 101, 20),
        xlabel="Absolute measured difference (dB)" if gap else "Comparison condition",
    )
    if gap:
        ax.text(0.2, 3, "0%", ha="center", color=TEAL, fontsize=10)


def matrix(ax, g):
    labels = dict(zip(g.i, g.a)) | dict(zip(g.j, g.b))
    m = np.full((6, 6), np.nan)
    colors = [COL[g.source.iloc[0]], "#354863", "#CCD3DC"]
    for z in g.itertuples():
        m[z.i, z.j] = m[z.j, z.i] = ["Correct", "Incorrect", "Tie"].index(z.outcome)
    ax.grid(False)
    ax.imshow(m, cmap=ListedColormap(colors), vmin=0, vmax=2)
    for fn in (ax.set_xticks, ax.set_yticks):
        fn(range(6), [labels[k] for k in range(6)])
    ax.set(xlabel=g.source.iloc[0] + " inputs  ·  15 unique pairs", ylabel="Recording")
    legend(
        ax, handles=[Patch(color=c, label=s) for s, c in zip(["Correct", "Incorrect", "Tie"], colors)]
    )


def one():
    d = read(1, "ranking")
    p = read(1, "pairs")
    items = [
        (
            "A_condition",
            "Recording ranking by condition",
            d[d.kind == "condition"],
            partial(ranking_plot, gap=False),
        ),
        (
            "B_difference",
            "Ranking by measured separation",
            d[d.kind == "gap"],
            partial(ranking_plot, gap=True),
        ),
    ]
    for s in ["Real", "MuJoCo"]:
        items.append(("C_" + s, s + " pairwise decisions", p[p.source == s], matrix))
    render(
        1,
        items,
        [("AB_ranking", ["A_condition", "B_difference"]), ("C_matrix", ["C_Real", "C_MuJoCo"])],
    )


def rec_plot(ax, g):
    bars(
        ax,
        [f"{z.label}\nn={z.n}" for z in g.itertuples()],
        {"Pearson": g.pearson, "Spearman": g.spearman},
        [BLUE, TEAL],
        "Correlation",
    )
    ax.set(ylim=(-1, 1), xlabel="Forward (F), lateral (L), rotation (R)")


def center_plot(ax, d):
    for (s, g), c in zip(d.groupby("motion"), [BLUE, ORANGE, TEAL]):
        ax.scatter(g.x, g.y, s=19, alpha=0.76, color=c, label=f"{s} ({len(g)})")
    parity(ax, (-6, 6))
    ax.set(xlabel="Centered measurement (dB)", ylabel="Centered prediction (dB)")
    legend(ax)


def time_plot(ax, g):
    ax.plot(g.index_td, g.measured_dba, "o-", ms=4, color=REAL, label="Measured")
    ax.plot(g.index_td, g.predicted_dba, "o-", ms=4, color=COL[g.model.iloc[0]], label=g.model.iloc[0])
    ax.set_ylim(56.5, 66)
    ax.set(
        xlabel=f"Touchdown set index  ·  {g.motion.iloc[0]}  ·  n={len(g)}",
        ylabel="A-weighted level (dBA)",
    )
    legend(ax)


def motion_plot(ax, d, metric):
    models = ["M0", "M12", "PE"]
    groups = [d[d.model == m].sort_values("motion") for m in models]
    labs = [
        f"{r.motion}\n{r.n} / {s.n}" for r, s in zip(groups[0].itertuples(), groups[-1].itertuples())
    ]
    bars(
        ax,
        labs,
        {m: g[metric] for m, g in zip(models, groups)},
        [COL[m] for m in models],
        "MAE (dB)" if metric == "mae" else "Spearman correlation",
    )
    ax.set_xlabel("Sets per motion  ·  M0 & M12 / PE")
    if metric != "mae":
        ax.set_ylim(-0.35, 1)


def pooling(ax, g):
    bars(
        ax,
        [f"{m}\nn={t.n.iloc[0]}" for m, t in g.groupby("model")],
        {
            a: g[g.aggregation == a].sort_values("model").spearman
            for a in ["Pooled", "Macro", "Centered"]
        },
        [BLUE, GRAY, TEAL],
        "Spearman correlation",
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel(g.policy.iloc[0] + " walking")


def two():
    items = []
    combos = []
    for m in ["M0", "M12", "PE"]:
        for code, metric, title, fn in [
            ("A", "recordings", "Correlation by recording", rec_plot),
            ("B", "events", "Within-recording variation", center_plot),
            ("C", "representatives", "Median-MAE example", time_plot),
        ]:
            d = read(2, metric)
            items.append(
                (code + "_" + m, m + "  ·  " + title, d[(d.model == m) & (d.policy == "RL")], fn)
            )
        combos.append(("BC_" + m, ["B_" + m, "C_" + m]))
    d = read(2, "performance")
    for k in ["mae", "spearman"]:
        items.append(
            (
                "D_" + k,
                "Held-out RL by motion",
                d.query("motion!='All' and aggregation=='Pooled' and policy=='RL'"),
                partial(motion_plot, metric=k),
            )
        )
    for p in ["RL", "Controller"]:
        items.append(
            (
                "E_" + p,
                p + "  ·  pooled and within recordings",
                d[(d.motion == "All") & (d.policy == p)],
                pooling,
            )
        )
    render(
        2,
        items,
        combos + [("D_motion", ["D_mae", "D_spearman"]), ("E_pooling", ["E_RL", "E_Controller"])],
    )


def cal(ax, d, mode):
    colors = [GRAY, TEAL, BLUE, ORANGE]
    if mode == "C":
        bars(ax, d.method, {"MAE": d.mae, "RMSE": d.rmse}, [SIM, GRAY], "Prediction error (dB)")
        ax.set_xlabel("Method  ·  6 validation recordings")
        return
    for j, ((m, g), c) in enumerate(zip(d.groupby("method", sort=False), colors)):
        if mode == "A":
            ax.scatter(g.gt_median, g.predicted, s=42, c=c, label=m, alpha=0.85)
            parity(ax, (57, 65))
        elif mode == "B":
            ax.scatter(j + np.linspace(-0.14, 0.14, len(g)), g.error, c=c, s=35, alpha=0.86)
            ax.hlines(g.error.median(), j - 0.26, j + 0.26, color=INK, lw=2)
        else:
            ax.scatter(
                np.arange(len(g)) + 0.16 * (j - 1.5),
                g.error,
                s=39,
                label=m,
                color=c,
                marker=["o", "s", "^", "D"][j],
            )
    if mode != "B":
        legend(ax, n=4)
    if mode != "A":
        labs = d.method.unique() if mode == "B" else g.label
        ax.set_xticks(range(len(labs)), labs)
        ax.axhline(0, color=INK, lw=0.9)
        ax.set(
            ylabel="Prediction − measurement (dB)",
            ylim=(-2.05, 2.05),
            xlabel="Method  ·  6 recordings" if mode == "B" else "Validation recording  ·  n=6",
        )
    else:
        ax.set_xlabel("Measured median (dBA)  ·  n=6")


def three():
    d = read(3, "residuals")
    items = []
    for key, title in zip(
        "ABCD",
        [
            "Calibration on held-out medians",
            "Residuals and medians",
            "Error after calibration",
            "Residuals by recording",
        ],
    ):
        g = (
            read(3, "calibration")
            if key == "C"
            else d[d.method.isin(["Original", "Mean"])] if key == "A" else d
        )
        items.append((key, title, g, partial(cal, mode=key)))
    render(3, items, [("AC_calibration", ["A", "C"]), ("BD_residuals", ["B", "D"])])


def risk_panel(ax, d, key):
    m, p = d.model.iloc[0], d.policy.iloc[0]
    c = COL[p]
    n = int(d.n.iloc[0]) if key == "C" else int(d.n.sum()) if key in ["B", "E"] else len(d)
    tag = f"{m}  ·  {p}  ·  n={n:,}"
    if key == "A":
        ax.scatter(d.sigma_db, d.absolute_error_db, s=15, alpha=0.34, color=c, edgecolors="none")
        trend = d.groupby("quartile")[["sigma_db", "absolute_error_db"]].mean()
        ax.plot(trend.sigma_db, trend.absolute_error_db, "o-", color=INK, ms=6, label="Quartile means")
        ax.set(xlabel="Set-level standard deviation (dB)", ylabel="Absolute error (dB)")
        legend(
            ax,
            handles=[
                Line2D([], [], color=c, marker="o", ls="", label=tag),
                Line2D([], [], color=INK, marker="o", label="Quartile means"),
            ],
        )
    elif key == "B":
        labs = [f"Q{z.quartile}\nn={z.n}" for z in d.itertuples()]
        bars(
            ax,
            labs,
            {"MAE": d.mae, "Mean shortfall": d.under_db},
            [c, "#96a8ba"],
            "Error (dB)",
            [(d.mae_low, d.mae_high), (d.under_low, d.under_high)],
        )
        ax.set_xlabel(f"{m}  ·  {p}  ·  uncertainty quartile")
        ax.set_ylim(0, max(2.2 if p == "RL" else 5, d.mae_high.max() * 1.06))
    elif key == "C":
        ax.fill_between(d.coverage, d.low, d.high, color=GRAY, alpha=0.22)
        for k, label, col in [
            ("random_mean", "Random", GRAY),
            ("uncertainty", "Uncertainty", c),
            ("oracle", "Oracle", INK),
        ]:
            ax.plot(d.coverage, d[k], label=label, color=col, ls="--" if k == "oracle" else "-")
        ax.set(
            xlim=(0, 100), ylim=(0, None), xlabel="Coverage (%)  ·  " + tag, ylabel="Retained MAE (dB)"
        )
        legend(ax)
    elif key == "D":
        for p, g in d.groupby("policy", sort=False):
            ax.hist(
                g.sigma_db,
                bins=np.linspace(0, d.sigma_db.max() * 1.01, 25),
                weights=np.full(len(g), 100 / len(g)),
                histtype="step",
                lw=2.3,
                color=COL[p],
                label=f"{p} ({len(g):,})",
            )
        ax.set(xlabel=f"{m} set-level standard deviation (dB)", ylabel="Share of touchdown sets (%)")
        legend(ax)
    elif key == "E":
        z = d.sort_values(["policy", "region"], ascending=[False, True])
        x = np.arange(4)
        ax.grid(axis="x", visible=False)
        ax.bar(x, z.mae, color=[COL[p] for p in z.policy], width=0.68)
        ax.vlines(x, z.mae_low, z.mae_high, color=INK, lw=1.5)
        ax.set_xticks(x, [f"{a.policy}\n{a.region} ({a.n:,})" for a in z.itertuples()])
        ax.set(
            ylabel="MAE (dB)",
            xlabel=m + ("  ·  PE training bounds" if m == "PE" else "  ·  deployment feature bounds"),
            ylim=(0, max(4.1, z.mae_high.max() * 1.06)),
        )
    else:
        for p, g in d.groupby("policy"):
            ax.scatter(
                g.touchdown_speed_mps,
                g.sigma_db,
                s=16,
                alpha=0.48,
                color=COL[p],
                edgecolors="none",
                label=f"{p} ({len(g):,})",
            )
        ax.set(xlabel="Mean touchdown speed (m/s)", ylabel=f"{m} set-level standard deviation (dB)")
        legend(ax)


def four():
    items = []
    combos = []
    for m in ["M0", "M12", "PE"]:
        for code, name, title in zip(
            "ABCDEF",
            ["events", "quartiles", "coverage", "events", "support", "events"],
            [
                "Uncertainty and absolute error",
                "Error by uncertainty quartile",
                "Risk and coverage",
                "Ensemble spread",
                "Error inside and outside training bounds",
                "Spread and touchdown speed",
            ],
        ):
            d = read(4, name)
            d = d[d.model == m]
            if code == "E":
                d = d[d.region != "All"]
            keys = []
            for p in ["RL", "Controller"] if code in "ABC" else [None]:
                key = code + "_" + m + ("_" + p if p else "")
                keys.append(key)
                items.append(
                    (
                        key,
                        m + "  ·  " + title,
                        d if not p else d[d.policy == p],
                        partial(risk_panel, key=code),
                    )
                )
            if len(keys) == 2:
                combos.append((code + "_" + m, keys))
        combos.append(("EF_" + m, ["E_" + m, "F_" + m]))
    render(4, items, combos)


def penalty(ax, d, key):
    for p in ["RL", "Controller"]:
        g = d[d.policy == p]
        if key == "C":
            pos = np.arange(len(KS)) + (-0.18 if p == "RL" else 0.18)
            bp = ax.boxplot(
                [g.loc[g.k == k, "impact_dbfs"] for k in KS],
                positions=pos,
                widths=0.31,
                whis=(0, 100),
                patch_artist=True,
                manage_ticks=False,
                medianprops=dict(color=INK, lw=1.8),
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(COL[p])
                patch.set_edgecolor("none")
            bp["boxes"][0].set_label(f"{p} ({len(g)//len(KS):,})")
            ax.set_xticks(np.arange(len(KS)), KS)
            ax.set_ylabel("Impact cost (dB re FS²)")
        else:
            ax.plot(g.k, g[key], "o-", color=COL[p], label=f"{p} ({int(g.n.iloc[0]):,})")
            ax.set_xticks(KS, [str(k) for k in KS])
        if key != "C":
            ax.set_ylim(0, 1.08 * d[key].max())
    ax.set_xlabel("Uncertainty weight k")
    legend(ax)


def five():
    items = []
    for code, k, title, y in zip(
        "ABCD",
        ["mean_penalty_db", "under2_pct", "C", "changed_pct"],
        [
            "Increment over the floor-only cost",
            "Underestimation of total sound",
            "Cost distribution by weight",
            "Reversals in landing preference",
        ],
        [
            "Mean set penalty (dB)",
            "Shortfall > 2 dB (%)",
            "Impact cost (dB re FS²)",
            "Reversed within-recording pairs (%)",
        ],
    ):

        def draw(ax, g, key=k, label=y):
            penalty(ax, g, key)
            ax.set_ylabel(label)

        items.append((code, title, read(5, "events" if code == "C" else "sensitivity"), draw))
    render(5, items, [("AB_tradeoff", ["A", "B"]), ("CD_cost", ["C", "D"])])


def transfer(ax, d, key):
    if key in "ACD":
        for p, g in d.groupby("policy"):
            label = f"{p} ({len(g):,})"
            if key == "D":
                ax.hist(
                    g.touchdown_speed_mps,
                    bins=np.linspace(0, 1.4, 27),
                    weights=np.full(len(g), 100 / len(g)),
                    histtype="step",
                    lw=2.2,
                    color=COL[p],
                    label=label,
                )
                ax.set(xlabel="Mean touchdown speed (m/s)", ylabel="Share of touchdown sets (%)")
            else:
                x, y = (
                    (g.measured_dba, g.predicted_dba)
                    if key == "A"
                    else (g.actual_speed_mps, g.error_db)
                )
                ax.scatter(x, y, s=15, c=COL[p], alpha=0.48, edgecolors="none", label=label)
        if key == "A":
            parity(ax, (54, 68) if "QPace" in set(d.policy) else (54, 77))
        if key == "C":
            ax.axhline(0, color=INK, lw=1)
            ax.set(
                xlabel="Walking speed from leg odometry (m/s)",
                ylabel="Prediction − measurement (dB)",
                ylim=(-14, 10),
            )
        legend(ax)
    elif key == "B":
        models = ["M0", "M12", "PE"]
        labs = [f"{m}\n{d[(d.model==m)&(d.policy=='RL')].n.iloc[0]} / 2,107" for m in models]
        bars(
            ax,
            labs,
            {p: d[d.policy == p].set_index("model").loc[models].mae for p in ["RL", "Controller"]},
            [BLUE, ORANGE],
            "MAE (dB)",
        )
        ax.set_xlabel("Model  ·  RL / Controller sets")
    elif key == "E":
        labs = [f"{r.model}\n{r.rl_n} / {r.controller_n:,}" for r in d.itertuples()]
        bars(ax, labs, {"MAE": d.mae, "RMSE": d.rmse}, [BLUE, GRAY], "Controller − RL error (dB)")
        ax.set_xlabel("Model  ·  RL / Controller sets")
    else:
        models = d.policy.unique()
        for p, g in d.groupby("policy"):
            x = g.lower + 0.05
            ax.plot(x, g.measured, "o-", color=COL[p], ms=6, label=f"{p} ({g.n.sum():,})")
            ax.plot(x, g.predicted, "x--", color=COL[p], ms=7)
        sizes = d.pivot(index="lower", columns="policy", values="n")[list(models)]
        ax.set_xticks(
            sizes.index + 0.05,
            [f"{s+.05:.2f}\n" + "/".join(map(str, row)) for s, row in sizes.iterrows()],
            fontsize=9,
        )
        ax.set(xlabel="Walking speed bin center (m/s)", ylabel="Median level (dBA)")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncol=len(models),
            columnspacing=1,
            handlelength=1.4,
        )
        ax.set_xlabel("Speed (m/s) & counts  ·  solid = observed, dashed = predicted", fontsize=10)
        ax.set_ylim((54, 60) if "QPace" in models else (55, 73))


def six():
    items = []
    combos = []
    for code, k, title in zip(
        "ABCDEF",
        ["events", "performance", "events", "events", "gap", "matched_bins"],
        [
            "Measured and predicted sound",
            "Error by walking policy",
            "Error by estimated walking speed",
            "Contact speed by policy",
            "Generalization gap",
            "Forward walking at matched speeds",
        ],
    ):
        d = read(6, k)
        if "scope" in d:
            d = d[d.scope == "All"]
        keys = []
        for m in ["M0", "M12", "PE"] if code in "ACDF" else [None]:
            for cohort in ["Primary", "External"] if code in "AF" and m != "PE" else ["Primary"]:
                g = d[d.cohort == cohort]
                if m:
                    g = g[g.model == m]
                key = code + ("_" + m if m else "") + ("_external" if cohort == "External" else "")
                keys.append(key)
                items.append((key, (m + "  ·  " if m else "") + title, g, partial(transfer, key=code)))
        if code in "ACDF":
            combos.append((code + "_comparison", [code + "_M0", code + "_M12"]))
    render(
        6,
        items,
        combos
        + [("BE_gap", ["B", "E"]), ("F_external_comparison", ["F_M0_external", "F_M12_external"])],
    )
