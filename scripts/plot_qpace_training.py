"""QPace 학습 run 의 소음 제약 그래프 (그래프 문구는 영어).

  qpace_1_training.png : noise vs target, Lagrange multiplier, constraint satisfaction, return, tracking, contacts
  qpace_2_eval.png     : run 폴더의 eval_<iter>.csv 들 (evaluate.py) — 목표 dB 별 실제 소음과 추종 오차, 속도별

사용 예:
  python scripts/plot_qpace_training.py logs/rsl_rl/go2_qpace/2026-11-30_09-24-55_qpace_advscale_full
기본 출력: plots/<run 폴더 이름>/qpace_*.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from plot_training_curves import GRID, SERIES, STAGE_BG, SURFACE, TEXT, TEXT_MUTED, ema, load_params, stages, style_axis

plt.rcParams["font.family"] = "DejaVu Sans"
EVAL_COLORS = ("#9c9c9c", SERIES[0], SERIES[1])  # 이전 체크포인트는 회색, 최신 2개는 범주 1, 2번


def load_scalars(run_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
  ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
  ea.Reload()
  out = {}
  for tag in ea.Tags()["scalars"]:
    events = ea.Scalars(tag)
    out[tag] = (np.array([e.step for e in events]), np.array([e.value for e in events], dtype=float))
  return out


def first_step(scalars, tag, predicate):
  if tag not in scalars:
    return None
  steps, values = scalars[tag]
  hit = np.nonzero(predicate(values))[0]
  return int(steps[hit[0]]) if len(hit) else None


def events(scalars, env, agent, last_iter):
  """학습 커리큘럼 시점: 소음 제약 시작, λ 상한 도달, 목표 ramp 끝, 속도 단계."""
  out = []
  cap = scalars.get("Loss/lambda_cap")
  if cap is not None:
    s = first_step(scalars, "Loss/lambda_cap", lambda v: v > 0)
    if s is not None:
      out.append((s, "noise on"))
    s = first_step(scalars, "Loss/lambda_cap", lambda v: v >= cap[1].max() - 1e-6)
    if s is not None:
      out.append((s, f"λ cap {cap[1].max():g}"))
  if "Loss/target_min_db" in scalars:
    lo = scalars["Loss/target_min_db"][1].min()
    s = first_step(scalars, "Loss/target_min_db", lambda v: v <= lo + 0.05)
    if s is not None:
      out.append((s, f"target {lo:g} dB"))
  for start, _, label in stages(env, agent, last_iter)[1:]:
    out.append((start, label.split(": ")[-1] if label else "vel stage"))
  return sorted(out)


def mark_events(ax, ev, label=False):
  ymax = ax.get_ylim()[1]
  for x, name in ev:
    ax.axvline(x, color=TEXT_MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    if label:
      ax.text(x, ymax, " " + name, rotation=90, va="top", ha="left", fontsize=7, color=TEXT_MUTED)


def line(ax, scalars, tag, color, label, alpha, raw=True, **kw):
  if tag not in scalars:
    return
  steps, values = scalars[tag]
  if raw:
    ax.plot(steps, values, color=color, alpha=0.18, linewidth=0.8)
  ax.plot(steps, ema(values, alpha), color=color, label=label, **{"linewidth": 2.0, **kw})


def end_label(ax, scalars, tag, alpha, unit=""):
  if tag in scalars:
    steps, values = scalars[tag]
    v = ema(values, alpha)[-1]
    ax.annotate(f"{v:.3g}{unit}", (steps[-1], v), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=TEXT, va="center")


def panel(ax, title, desc):
  style_axis(ax)
  ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold", pad=18)
  ax.text(0, 1.02, desc, transform=ax.transAxes, fontsize=7.5, color=TEXT_MUTED, va="bottom")
  ax.set_xlabel("iteration", fontsize=8, color=TEXT_MUTED)


def training_figure(run_dir, scalars, alpha, out):
  env, agent = load_params(run_dir)
  last = int(max(s[0][-1] for s in scalars.values()))
  ev = events(scalars, env, agent, last)
  fig, axes = plt.subplots(3, 2, figsize=(13, 11.5), facecolor=SURFACE)
  fig.subplots_adjust(left=0.07, right=0.94, top=0.9, bottom=0.06, hspace=0.62, wspace=0.2)
  fig.text(0.07, 0.965, f"QPace training — {run_dir.name}", fontsize=14, fontweight="bold", color=TEXT)
  fig.text(0.07, 0.94, "Thin line: raw per-iteration log. Thick line: EMA. Dashed verticals: curriculum events. "
           "Noise in dB re FS² (A-weighted, background excluded): closer to 0 = louder.",
           fontsize=8.5, color=TEXT_MUTED)

  ax = axes[0, 0]
  panel(ax, "Robot noise vs target", "Policy noise level (lower = quieter) against the mean and strictest training target")
  line(ax, scalars, "QPace/robot_power_db", SERIES[0], "robot noise", alpha)
  line(ax, scalars, "QPace/target_db", SERIES[1], "mean target", alpha, raw=False)
  line(ax, scalars, "Loss/target_min_db", TEXT_MUTED, "strictest target", alpha, raw=False, linestyle="--", linewidth=1.2)
  end_label(ax, scalars, "QPace/robot_power_db", alpha, " dB")
  ax.set_ylabel("dB", fontsize=8, color=TEXT_MUTED)
  ax.legend(fontsize=7.5, frameon=False, loc="lower left")
  noise_ax = ax

  ax = axes[0, 1]
  panel(ax, "Lagrange multiplier λ", "Noise weight vs gait (λ = 1: equal). Mean over envs, and its curriculum cap")
  line(ax, scalars, "Loss/lagrange_multiplier", SERIES[0], "λ mean", alpha)
  line(ax, scalars, "Loss/lambda_cap", TEXT_MUTED, "λ cap", alpha, raw=False, linestyle="--", linewidth=1.2)
  end_label(ax, scalars, "Loss/lagrange_multiplier", alpha)
  ax.legend(fontsize=7.5, frameon=False, loc="lower right")

  ax = axes[1, 0]
  panel(ax, "Constraint satisfied", "Fraction of envs whose noise is at or below their own target (higher = better)")
  line(ax, scalars, "Loss/noise_satisfied_frac", SERIES[0], None, alpha)
  end_label(ax, scalars, "Loss/noise_satisfied_frac", alpha)
  ax.set_ylim(0, 1)

  ax = axes[1, 1]
  panel(ax, "Mean episode return", "Gait reward (higher = better). Should hold while noise drops")
  line(ax, scalars, "Train/mean_reward", SERIES[0], None, alpha)
  end_label(ax, scalars, "Train/mean_reward", alpha)

  ax = axes[2, 0]
  panel(ax, "Velocity tracking error", "Mean |v_xy − command| in m/s (lower = better)")
  line(ax, scalars, "QPace/tracking_error_mps", SERIES[0], None, alpha)
  end_label(ax, scalars, "QPace/tracking_error_mps", alpha, " m/s")

  ax = axes[2, 1]
  panel(ax, "Foot contacts per second", "Touchdowns counted by the noise model, per robot")
  line(ax, scalars, "QPace/contacts_per_s", SERIES[0], None, alpha)
  end_label(ax, scalars, "QPace/contacts_per_s", alpha)

  for i, ax in enumerate(axes.flat):
    ax.set_xlim(0, last * 1.04)
    ax.autoscale(axis="y")
    if ax is noise_ax and "QPace/robot_power_db" in scalars:
      # 학습 첫 몇 iteration (넘어지기 전 착지가 적은 구간) 의 큰 음수 때문에 축이 늘어나지 않게 한다.
      steps, v = scalars["QPace/robot_power_db"]
      body = v[steps >= 100]
      lo = min(body.min(), scalars.get("Loss/target_min_db", (None, body))[1].min())
      ax.set_ylim(np.floor(lo) - 1, np.ceil(body.max()) + 1)
    mark_events(ax, ev, label=i < 2)
  path = out / "qpace_1_training.png"
  fig.savefig(path, dpi=150, facecolor=SURFACE)
  plt.close(fig)
  return path


def load_evals(run_dir):
  evals = {}
  for p in run_dir.glob("eval_*.csv"):
    suffix = p.stem.split("_", 1)[1]
    if not suffix.isdigit():  # eval_baseline_*.csv 등은 체크포인트 비교에서 뺀다
      continue
    it = int(suffix)
    with p.open() as f:
      evals[it] = list(csv.DictReader(f))
  return dict(sorted(evals.items()))


def eval_figure(run_dir, evals, out):
  evals = dict(list(evals.items())[-3:])
  speeds = sorted({float(r["target_velocity"]) for rows in evals.values() for r in rows})
  colors = {it: EVAL_COLORS[-len(evals):][k] for k, it in enumerate(evals)}
  fig, axes = plt.subplots(2, len(speeds), figsize=(3.4 * len(speeds) + 1, 7.6), facecolor=SURFACE, squeeze=False)
  fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.1, hspace=0.55, wspace=0.28)
  fig.text(0.07, 0.95, f"QPace evaluation by target — {run_dir.name}", fontsize=14, fontweight="bold", color=TEXT)
  fig.text(0.07, 0.915, "Each point: one target dB at one commanded speed (evaluate.py). Top: achieved robot noise; "
           "the dashed diagonal is noise = target. Bottom: velocity tracking error.", fontsize=8.5, color=TEXT_MUTED)
  handles = []
  for col, v in enumerate(speeds):
    for row, (key, ylabel) in enumerate((("robot_db", "robot noise [dB]"), ("tracking_error", "tracking error [m/s]"))):
      ax = axes[row, col]
      style_axis(ax)
      ax.set_title(f"{v:g} m/s", loc="left", fontsize=10.5, fontweight="bold", color=TEXT)
      for it, rows in evals.items():
        pts = sorted((float(r["target_db"]), float(r[key])) for r in rows if float(r["target_velocity"]) == v)
        if not pts:
          continue
        x, y = zip(*pts)
        h, = ax.plot(x, y, color=colors[it], linewidth=2.0, marker="o", markersize=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"model_{it}")
        if col == 0 and row == 0:
          handles.append(h)
      if row == 0:
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], color=TEXT_MUTED, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
        ax.set_xlim(lo, hi)
      ax.set_xlabel("target [dB]  (left = stricter)", fontsize=8, color=TEXT_MUTED)
      if col == 0:
        ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT_MUTED)
  fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.965), ncol=len(handles), frameon=False, fontsize=9)
  path = out / "qpace_2_eval.png"
  fig.savefig(path, dpi=150, facecolor=SURFACE)
  plt.close(fig)
  return path


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("run_dir", type=Path)
  parser.add_argument("--out", type=Path, default=None, help="기본값: plots/<run 폴더 이름>")
  parser.add_argument("--smooth", type=float, default=0.98, help="EMA 계수 (0이면 평활화 없음)")
  args = parser.parse_args()
  out = args.out or Path("plots") / args.run_dir.name
  out.mkdir(parents=True, exist_ok=True)
  print("saved", training_figure(args.run_dir, load_scalars(args.run_dir), args.smooth, out))
  evals = load_evals(args.run_dir)
  if evals:
    print("saved", eval_figure(args.run_dir, evals, out))
  else:
    print("no eval_<iter>.csv in run dir (skipped evaluation figure)")


if __name__ == "__main__":
  main()
