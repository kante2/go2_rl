"""Generate presentation figures on identical paired events."""

from train8 import *
import subprocess
from charts7 import slides, slide_data, canvas, plt, save, N
from matplotlib.ticker import PercentFormatter

colors = {"M0": "#748397", "M9": "#1c559d", "M12": "#008372", "M15": "#c85d27", "MLP": "#8f507f"}


def color(m):
    return colors.get(m, "#73869a")


def changes(out, folder):
    data = pd.read_csv(out / "paired_deltas.csv")
    data = data[(data.scope == "Controller") & (data.reference == "M9")]
    order = ["MLP", "M7", *NEW]
    fig, axs = canvas(
        1, 3, 13.6, 5.2, "Controller walking   /   Difference from M9 with 95% recording intervals"
    )
    for ax, (k, label, scale) in zip(
        axs.flat,
        [
            ("mae", "MAE (dB)  ·  lower is better", 1),
            ("under5", "Underprediction > 5 dB (pp)  ·  lower", 100),
            ("acc_3db", "Ranking accuracy (pp)  ·  higher", 100),
        ],
    ):
        h = data[data.metric == k].set_index("model").loc[order]
        ax.axvline(0, color=N, ls="--", lw=1)
        ax.grid(axis="y", visible=False)
        for i, (m, r) in enumerate(h.iterrows()):
            ax.plot([scale * r.lo, scale * r.hi], [i, i], lw=2.4, color=color(m))
            ax.plot(scale * r.delta, i, "o", ms=7, color=color(m))
        ax.set_yticks(range(len(order)), [m + (" *" if m == "M12" else "") for m in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_title(label, fontsize=11.6, pad=12)
        ax.margins(x=0.10)
    fig.supxlabel(
        "* M12 selected by RL cross-validation     ·     pp = percentage points     ·     Ranking compares events at least 3 dB apart within a recording",
        fontsize=10,
    )
    save(fig, folder, "01_changes_vs_M9")


def speeds(out, folder):
    h = pd.read_csv(out / "subgroups.csv").query("variable=='cmd'").copy()
    h["speed"] = h.group.astype(float)
    fig, axs = canvas(1, 2, 12, 5.25, "Controller walking   /   Error by commanded speed")
    for ax, (k, title) in zip(
        axs.flat, [("mae", "Mean absolute error (dB)"), ("bias", "Prediction minus measurement (dB)")]
    ):
        for m, marker in zip(["M0", "M9", "M12", "M15"], ["o", "s", "D", "^"]):
            d = h[h.model == m].sort_values("speed")
            ax.plot(d.speed, d[k], marker=marker, color=color(m), label=m, lw=2, ms=6)
        ax.set_xticks(d.speed)
        ax.set_xlabel("Commanded speed (m/s)")
        ax.set_title(title, pad=9, fontsize=12)
        ax.axhline(0, lw=0.9, color=N)
        if k == "mae":
            ax.set_ylim(bottom=0)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, folder, "02_command_speed")


def tails(out, folder):
    h = (
        pd.read_csv(out / "sensitivity.csv")
        .set_index("model")
        .loc[["M0", "M9", "M11", "M12", "M13", "M14", "M15", "MLP"]]
    )
    fig, axs = canvas(
        1, 2, 12, 5.8, "Controller walking   /   Large errors and ranking within recordings"
    )
    ax = axs[0, 0]
    y = np.arange(len(h))
    ax.barh(y, h.under5_n, label="Under by > 5 dB", color="#315b88")
    ax.barh(y, h.over5_n, left=h.under5_n, label="Over by > 5 dB", color="#e88442")
    for j, r in enumerate(h.itertuples()):
        ax.text(r.abs5_n + 6, j, f"{r.under5_n} + {r.over5_n}", va="center", fontsize=10)
    ax.set(xlim=(0, 475), xlabel="Touchdown pairs out of 2,107")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=10)
    a = axs[0, 1]
    z = pd.read_csv(out / "ranking.csv").query("scope=='Controller'")
    for i, (t, mark, c) in enumerate([(0, "o", "#76889f"), (2, "D", "#488ecc"), (3, "s", "#008372")]):
        q = z[z.min_diff_db == t].set_index("model").loc[h.index]
        a.scatter(
            q.accuracy,
            y + (i - 1) * 0.21,
            s=35,
            marker=mark,
            color=c,
            label=["All", "≥ 2 dB", "≥ 3 dB"][i],
        )
    a.set(xlim=(0.55, 0.86), xlabel="Share of comparisons ranked correctly")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=10)
    for ax in axs.flat:
        ax.grid(axis="y", visible=False)
        ax.set_yticks(y, h.index)
        ax.set_ylim(len(y) - 0.5, -0.5)
    save(fig, folder, "03_large_errors_and_ranking")


def speed_error(out, d, folder):
    tr = train_data()[SPEED]
    fig, axs = canvas(
        1,
        2,
        12,
        5.25,
        "Signed error by effective touchdown speed   /   Mean ± one standard deviation",
    )
    edges = np.arange(0.2, 1.51, 0.1)
    rows = []
    for ax, m in zip(axs.flat, ["M9", "M12"]):
        ax.axvspan(tr.min(), tr.max(), color="#eaf1f5", label="RL training range")
        ax.axhline(0, color=N, lw=1, ls="--")
        for pol, c in slides.COL.items():
            g = d[d.policy == pol]
            ax.scatter(g[SPEED], g[m] - g[Y], s=6, alpha=0.16, color=c, lw=0)
            table = g.groupby(pd.cut(g[SPEED], edges, right=False), observed=True)[m + "_error"].agg(
                ["size", "mean", "std", "var"]
            )
            assert table["size"].sum() == len(g)
            x = np.array([k.mid for k in table.index])
            for interval, r in table.iterrows():
                rows.append(
                    dict(model=m, policy=pol, left=interval.left, right=interval.right, **r.to_dict())
                )
            ax.errorbar(
                x + (0.006 if pol == "Controller" else -0.006),
                table["mean"],
                yerr=table["std"],
                color=c,
                marker="o",
                ms=4,
                capsize=3,
                label=pol,
            )
        ax.set(
            xlabel="Effective touchdown speed (m/s)",
            ylabel="Prediction error (dB)",
            title=m,
            xlim=(0.18, 1.42),
        )
    lo = min(a.get_ylim()[0] for a in axs.flat)
    hi = max(a.get_ylim()[1] for a in axs.flat)
    for ax in axs.flat:
        ax.set_ylim(lo, hi)
    save_table = pd.DataFrame(rows)
    save_table.to_csv(out / "velocity_bins.csv", index=False)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, folder, "04_touchdown_velocity")


def figures(out):
    folder = out / "figures"
    d = pd.read_csv(out / "event_predictions.csv")
    sel = json.loads((out / "selection.json").read_text())
    m = sel["primary"]
    assert m == "M12"
    slides.NAMES.update(M12="RL-only training · Kinetic residual", M15="RL-only training · Combined")
    # Reuse the Ver.7 slide layout with the RL-only cohort and M0 median representatives.
    comparison_primary(out, d, m)
    changes(out, folder)
    speeds(out, folder)
    tails(out, folder)
    speed_error(out, d, folder)
    for model in [x for x in ALL if x != m]:
        slides.NAMES.setdefault(model, "RL-only training")
        z = slide_data.selected(d, model)
        assert z[slide_data.Z].between(*slides.LIM).all()
        fig, axes = canvas(
            1, 2, 12, 6.6, f"Measured vs. predicted sound level   /   {model} · RL-only training"
        )
        for a, k in zip(axes.flat, slides.LABELS):
            slides.panel(a, z[z.policy == k], k, slides.LABELS[k])
            a.legend(loc="lower right", fontsize=9, ncol=3, columnspacing=0.85, handlelength=1.8)
        save(fig, out / "models", f"{model}_measured_vs_predicted")
    files = [
        out / "comparison/figures/B_cross_policy_prediction.pdf",
        *sorted(folder.glob("*.pdf")),
        out / "models/M15_measured_vs_predicted.pdf",
        out / "comparison/figures/C_representative_timeseries.pdf",
        out / "comparison/figures/D_quantitative_performance.pdf",
        out / "comparison/figures/E_motion_generalization.pdf",
        out / "comparison/figures/A_input_distribution_shift.pdf",
    ]
    subprocess.run(["pdfunite", *files, out / "presentation.pdf"], check=True)


def comparison_primary(out, d, m):
    import charts7

    # charts7 writes the mixed directory for any label other than M9. Isolate the destination.
    import tempfile

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        charts7.comparison(root, "rl_only", d, m)
        shutil.copytree(root / "mixed_comparison", out / "comparison", dirs_exist_ok=True)


if __name__ == "__main__":
    figures(OUT)
