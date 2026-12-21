"""Plot the recontact predictions with the five policy-evaluation layouts."""

import json

import numpy as np
import pandas as pd

from common import SECTIONS, WALKING_MOTIONS
from evaluate import boot, scores
from figures import (
    COLORS, NAVY, SECTION_LABEL, XL, canvas, dist_panel, limits, save, scatter, short, trace,
)


STEMS = (
    "A_input_distribution_shift",
    "B_cross_policy_prediction",
    "C_representative_timeseries",
    "D_quantitative_performance",
    "E_motion_generalization",
)


def prediction_frames(reference, out):
    events = pd.read_csv(out / "data/event_predictions_ab.csv")
    keys = ["policy", "recording_id", "pair_index"]
    original = pd.concat(pd.read_csv(reference / sub / "event_predictions.csv") for sub in SECTIONS.values())
    paired = original.merge(
        events[keys + ["measured_full_dba", "a_full_dba", "b_full_dba", "recontact_count"]],
        on=keys, how="outer", validate="one_to_one", indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("Ablation and reference contain different touchdown pairs")
    np.testing.assert_allclose(paired.a_full_dba, paired.predicted_dba, rtol=0, atol=1e-6)
    np.testing.assert_allclose(paired.measured_full_dba, paired.measured_dba, rtol=0, atol=1e-6)
    unchanged = paired[paired.recontact_count == 0]
    np.testing.assert_array_equal(unchanged.a_full_dba, unchanged.b_full_dba)
    paired["predicted_dba"] = paired.b_full_dba
    paired["error_db"] = paired.predicted_dba - paired.measured_dba
    return [paired[paired.policy == policy] for policy in SECTIONS]


def performance(frames, dest):
    fig, axes = canvas(2, 2, w=10, h=6.2)
    panels = [
        (["mae_db", "rmse_db"], ["MAE", "RMSE"], "Error (dB)"),
        (["pearson_r", "spearman_rho"], ["Pearson", "Spearman"], "Correlation"),
        (["r2"], ["R²"], "Coefficient of determination"),
        (["within_1db_pct", "within_2db_pct", "within_3db_pct"], ["±1 dB", "±2 dB", "±3 dB"], "Coverage (%)"),
    ]
    for j, (policy, group) in enumerate(zip(SECTIONS, frames)):
        point = scores(group.measured_dba, group.predicted_dba)
        interval = boot(group).quantile([0.025, 0.975])
        for ax, (metrics, labels, unit) in zip(axes.flat, panels):
            x = np.arange(len(metrics))
            pos = x + (j - 0.5) * 0.31
            ax.bar(pos, [point[m] for m in metrics], 0.30, color=COLORS[policy], label=policy, alpha=0.88)
            low, high = interval[metrics].to_numpy()
            ax.vlines(pos, low, high, color=NAVY, lw=1)
            ax.hlines(low, pos - 0.025, pos + 0.025, color=NAVY, lw=1)
            ax.hlines(high, pos - 0.025, pos + 0.025, color=NAVY, lw=1)
            ax.set(xticks=x, xticklabels=labels, ylabel=unit)
    for ax in axes.flat:
        ax.axhline(0, lw=0.6, color=NAVY)
        ax.margins(y=0.23)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("Held-out performance with 95% recording-bootstrap intervals")
    save(fig, dest, STEMS[3])


def motion_performance(frames, dest):
    fig, axes = canvas(1, 4, w=13, h=3.6)
    motions = list(dict.fromkeys([*WALKING_MOTIONS, *(m for g in frames for m in g.motion.unique())]))
    panels = [("mae_db", "MAE (dB)"), ("rmse_db", "RMSE (dB)"),
              ("pearson_r", "Pearson r"), ("spearman_rho", "Spearman ρ")]
    for j, (policy, group) in enumerate(zip(SECTIONS, frames)):
        by_motion = group.groupby("motion")
        rows = pd.DataFrame({motion: scores(g.measured_dba, g.predicted_dba)
                             for motion, g in by_motion}).T.reindex(motions)
        y = np.arange(len(motions)) + (j - 0.5) * 0.30
        for ax, (metric, _) in zip(axes.flat, panels):
            ax.scatter(rows[metric].astype(float), y, color=COLORS[policy], s=22, label=policy)
    for ax, (metric, label) in zip(axes.flat, panels):
        ax.set(yticks=range(len(motions)), yticklabels=motions if ax == axes.flat[0] else [],
               xlabel=label, ylim=(len(motions) - 0.5, -0.55))
        if metric.endswith("_db"):
            ax.set_xlim(0, max(1, ax.get_xlim()[1]) * 1.48)
        else:
            ax.set_xlim(-1.05, 1.4)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    fig.suptitle("Prediction performance by recording motion")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8)
    save(fig, dest, STEMS[4])


def render(reference, out):
    frames = prediction_frames(reference, out)
    dest = out / "comparison/figures"
    level_limits, _ = limits(frames)

    fig, axes = canvas(1, 3, w=12, h=3.4)
    for ax, feature, label in zip(
        axes.flat, ["touchdown_speed_mps", "relative_timing_ms", "measured_dba"],
        ["Effective touchdown speed (m/s)", "Rear − front touchdown time (ms)", XL],
    ):
        dist_panel(ax, frames, feature, label)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, dest, STEMS[0])

    fig, axes = canvas(1, 2, w=10, h=4.8)
    for ax, group in zip(axes.flat, frames):
        scatter(ax, group, level_limits)
    save(fig, dest, STEMS[1])

    selected = json.loads((reference / "comparison/representative_recordings.json").read_text())["recordings"]
    fig, axes = canvas(2, 1, w=9, h=6)
    for ax, group, recording in zip(axes.flat, frames, selected, strict=True):
        sample = group[group.recording_id == recording]
        if sample.empty:
            raise ValueError(f"Missing representative recording {recording}")
        trace(ax, sample, level_limits)
        ax.set_title(f"{SECTION_LABEL[sample.policy.iloc[0]]}   |   {short(recording)}",
                     loc="left", fontsize=10)
    save(fig, dest, STEMS[2])

    performance(frames, dest)
    motion_performance(frames, dest)
    print(f"Wrote {len(STEMS)} comparison figures in PNG, PDF and SVG to {dest}")
