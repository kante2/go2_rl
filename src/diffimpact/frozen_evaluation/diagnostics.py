"""Post-hoc descriptive checks. These never change the predictor or event selection."""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from inputs import P, RID, F, R, T, M, git
from estimates import groups, score, Y, Z
from charts import blue, orange, dark, gray


def explore(d, out):
    diags = []
    within = []
    stats = []
    rng = np.random.default_rng(P["seed"])
    for name, g in groups(d).items():
        for key, u in g.groupby("foot_identity"):
            for tag, h in [("All", u), *list(u.groupby("region"))]:
                diags.append(
                    dict(
                        scope=name,
                        diagonal=key,
                        region=tag,
                        mean_measured=h[Y].mean(),
                        mean_predicted=h[Z].mean(),
                        mean_speed=h[M].mean(),
                        **score(h)
                    )
                )
        pivot = g.pivot_table(
            index=RID, columns="foot_identity", values=["error_db", Y, Z], aggfunc="mean"
        )
        res = pd.DataFrame(index=pivot.index)
        for k in ["error_db", Y, Z]:
            res[k] = pivot[k]["FR+RL"] - pivot[k]["FL+RR"]
        res["scope"] = name
        within.append(res.reset_index())
        for k in ["error_db", Y, Z]:
            a = res[k].dropna().values
            lo, hi = np.percentile(rng.choice(a, (P["bootstrap"], len(a))).mean(1), [2.5, 97.5])
            stats.append(
                dict(scope=name, metric=k, n=len(a), negative=(a < 0).sum(), mean=a.mean(), lo=lo, hi=hi)
            )
    pd.DataFrame(diags).to_csv(out / "diagonal_metrics.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "diagonal_intervals.csv", index=False)
    pd.concat(within).to_csv(out / "within_recording_diagonal_differences.csv", index=False)
    p = pd.read_csv(out / "matched_event_pairs.csv")
    p.groupby(["match", "rl_foot_identity"])[
        ["delta_measured", "delta_predicted", "delta_residual"]
    ].agg(["size", "mean"]).to_csv(out / "matched_diagonals.csv")
    qc = pd.read_csv(out / "synchronization_diagnostics.csv")
    meta = pd.read_csv(out / "dataset_manifest.csv")
    qc = qc.merge(meta[[RID, "split", "n_pairs"]])
    qc.groupby("split")[
        [
            "n_detected",
            "groups",
            "n_pairs",
            "rejected_groups",
            "reversed_or_equal",
            "missing_values",
            "pcm_saturated",
        ]
    ].sum().to_csv(out / "event_coverage.csv")
    rec = pd.read_csv(
        io.BytesIO(
            git(
                "show",
                P["reference_commit"]
                + ":plots/prediction/results/diffimpact_recontact_ablation/data/recontact_events.csv",
            )
        )
    )
    linked = rec.merge(
        d[["recording_id", "split", "pair_index", "touchdown_timestamp_s", "error_db"]],
        on=[RID, "pair_index"],
    )
    assert np.max(abs(linked.pair_onset_s - linked.touchdown_timestamp_s)) < 1e-5
    linked.groupby(["split", "status"]).size().rename("foot_slots_in_previous_ablation").to_csv(
        out / "prior_recontact_coverage.csv"
    )
    d[d.confirmed_recontact].to_csv(out / "confirmed_recontacts.csv", index=False)
    g = d[d.split == "Controller"]
    by = (
        g.groupby([RID, "foot_identity"])
        .agg(
            n=(Y, "size"),
            measured=(Y, "mean"),
            predicted=(Z, "mean"),
            bias=("error_db", "mean"),
            speed=(M, "mean"),
        )
        .reset_index()
    )
    by.to_csv(out / "controller_diagonals.csv", index=False)
    by = by.merge(meta[[RID, "command_speed"]], on=RID).sort_values(["command_speed", RID])
    fig, axs = plt.subplots(2, 1, figsize=(11.6, 6.8), sharex=True)
    fig.subplots_adjust(left=0.1, top=0.84, bottom=0.18, hspace=0.18, right=0.97)
    fig.suptitle(
        "09    Controller residuals by diagonal", x=0.1, y=0.97, fontsize=15, ha="left", weight="bold"
    )
    fig.text(
        0.1,
        0.897,
        "Exploratory analysis  /  Each point is a recording mean. T and E denote the original train and test folders, both external here.",
        fontsize=9,
    )
    for diag, col in [("FR+RL", orange), ("FL+RR", blue)]:
        q = by[by.foot_identity == diag]
        x = np.arange(len(q))
        axs[0].plot(x, q.bias, "o", color=col, label=diag)
        axs[1].plot(x, q.n, "o", color=col)
    axs[0].axhline(0, c=dark, ls="--", lw=1)
    axs[0].legend(ncol=2, loc="lower left")
    axs[0].set_ylabel("Mean error (dB)")
    axs[1].set_ylabel("Touchdown pairs")
    axs[1].set_xticks(
        x,
        [("T " if "train/" in r else "E ") + r.split("/")[1] for r in q[RID]],
        rotation=50,
        ha="right",
        fontsize=8,
    )
    for ax in axs:
        for j in np.flatnonzero(np.diff(q.command_speed.values) != 0):
            ax.axvline(j + 0.5, color=gray, ls=":", lw=1)
    for fmt in ["png", "pdf"]:
        fig.savefig(out / "figures" / ("09_diagonals." + fmt), dpi=300)
    plt.close(fig)
