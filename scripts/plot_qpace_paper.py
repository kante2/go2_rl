"""QPace 논문용 피규어 (한국어, PDF 벡터 + PNG 300 dpi).

  fig1_training     : 학습 곡선 — 로봇 소음과 목표, 라그랑주 승수 λ, 보상, 속도 추종 오차
  fig2_conditioning : 목표 dB → 실제 로봇 소음 (속도별), 기본 보행 소음 기준선
  fig3_baseline     : 기본 보행 vs QPace (기준 목표, 가장 엄격한 목표) — 소음과 추종 오차, 속도별
  fig4_tradeoff     : 소음-추종 오차 트레이드오프 (목표를 바꿀 때의 곡선, 기본 보행은 별표)

입력: run 폴더의 tensorboard 로그와 evaluate.py CSV (eval_<iter>.csv, 기본 보행은 eval_baseline_*.csv).
기본 보행 평가: 같은 run 의 model_0.pt (warm start 직후, 조건 입력 가중치 0 → model_34997 과 같은 행동)를
evaluate.py 로 돌린 결과다.

사용 예:
  python scripts/plot_qpace_paper.py logs/rsl_rl/go2_qpace/<RUN> --model 4500
기본 출력: plots/<run 폴더 이름>/paper/
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from plot_qpace_training import events, load_scalars
from plot_training_curves import ema, load_params

# 논문 스타일: 한글 글꼴을 PDF 에 포함(Type 42), 작은 글자, 얇은 축.
# Noto Sans CJK 는 .ttc 묶음만 설치돼 있어 matplotlib 이 스스로 찾지 못한다 → 직접 등록 (한글 글리프는 JP/KR 동일).
_CJK = [Path(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc") for w in ("Regular", "Bold")]
for _f in _CJK:
  if _f.exists():
    font_manager.fontManager.addfont(str(_f))
_FAMILY = next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith("Noto Sans CJK")), "DejaVu Sans")
plt.rcParams.update({
  "font.family": _FAMILY,
  "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
  "legend.fontsize": 6.8, "axes.unicode_minus": True,
  "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
  "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
  "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.4,
})
SINGLE, DOUBLE = 3.45, 7.16  # IEEE 단일/2단 칼럼 폭 [inch]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e3"
C = ("#257de0", "#f47230", "#00b894", "#f2a600")  # 범주 슬롯 1–4 (고정 순서)
BASE = "#4d4d4d"  # 기본 보행 (범주 색과 구분되는 중립색)


def style(ax):
  ax.grid(True, color=GRID, linewidth=0.5)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color("#9a9a96")
  ax.tick_params(colors=INK)


def tag(ax, letter):
  ax.text(-0.16, 1.04, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")


def save(fig, out, name):
  for ext in ("pdf", "png"):
    fig.savefig(out / f"{name}.{ext}", dpi=300)
  plt.close(fig)
  print("saved", out / f"{name}.pdf")


def read_csv(path):
  with path.open() as f:
    return [{k: (float(v) if k not in ("task", "pareto") else v) for k, v in r.items()} for r in csv.DictReader(f)]


def by_speed(rows, key):
  out = {}
  for r in rows:
    out.setdefault(r["target_velocity"], []).append((r["target_db"], r[key]))
  return {v: sorted(p) for v, p in sorted(out.items())}


# ---------------------------------------------------------------------------------------------- 그림 1
def fig_training(run_dir, out, alpha, until, prev_run=None, resume_label=None):
  s = load_scalars(run_dir)
  env, agent = load_params(run_dir)
  resume_at = None
  if prev_run is not None:
    # 이어 학습한 run: 이전 run 의 재개 시점 앞부분을 붙여 한 곡선으로 그린다.
    resume_at = int(s["Train/mean_reward"][0][0])  # 일부 태그는 별도 카운터라 보상 로그 기준
    prev = load_scalars(prev_run)
    for key, (steps, values) in prev.items():
      if key in s:
        keep = steps < resume_at
        s[key] = (np.concatenate([steps[keep], s[key][0]]), np.concatenate([values[keep], s[key][1]]))
    env, agent = load_params(prev_run)
  last = int(max(v[0][-1] for v in s.values()))
  until = until or last
  ev = [(x, n) for x, n in events(s, env, agent, last) if x <= until and (resume_at is None or x < resume_at)]
  if resume_at is not None:
    ev = [e for e in ev if not e[1].startswith("vx")] + [(resume_at, resume_label or "이어 학습")]
  names = {"noise on": "소음 제약 시작"}
  fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 3.9))
  fig.subplots_adjust(hspace=0.55, wspace=0.28)

  def plot(ax, key, color, label=None, raw=True, **kw):
    steps, v = s[key]
    m = steps <= until
    if raw:
      ax.plot(steps[m], v[m], color=color, alpha=0.2, linewidth=0.5)
    ax.plot(steps[m], ema(v, alpha)[m], color=color, label=label, **kw)

  ax = axes[0, 0]
  plot(ax, "QPace/robot_power_db", C[0], "로봇 소음")
  plot(ax, "QPace/target_db", C[1], "평균 목표", raw=False)
  plot(ax, "Loss/target_min_db", MUTED, "가장 엄격한 목표", raw=False, linestyle="--", linewidth=1.0)
  steps, v = s["QPace/robot_power_db"]
  # 학습 첫 100 iter 와 이어 학습 직후 20 iter (환경이 한꺼번에 초기화되는 구간) 는 축 범위에서 뺀다.
  keep = (steps >= 100) & (steps <= until)
  if resume_at is not None:
    keep &= ~((steps >= resume_at) & (steps < resume_at + 20))
  body = v[keep]
  ax.set_ylim(np.floor(min(body.min(), s["Loss/target_min_db"][1].min())) - 0.5, np.ceil(body.max()) + 4.0)
  ax.set_ylabel("소음 [dB]")
  ax.legend(frameon=False, loc="upper right", handlelength=1.8)
  ax.set_title("로봇 소음과 목표", loc="left")

  ax = axes[0, 1]
  plot(ax, "Loss/lagrange_multiplier", C[0], "λ 평균")
  plot(ax, "Loss/lambda_cap", MUTED, "λ 상한", raw=False, linestyle="--", linewidth=1.0)
  ax.set_ylabel("λ")
  ax.legend(frameon=False, loc="lower right", handlelength=1.8)
  ax.set_title("라그랑주 승수", loc="left")

  ax = axes[1, 0]
  plot(ax, "Train/mean_reward", C[0])
  steps, v = s["Train/mean_reward"]
  ax.set_ylim(np.floor(v[(steps >= 300) & (steps <= until)].min()) - 3, np.ceil(v.max()) + 2)
  ax.set_ylabel("에피소드 보상")
  ax.set_title("보행 보상", loc="left")

  ax = axes[1, 1]
  plot(ax, "QPace/tracking_error_mps", C[0])
  steps, v = s["QPace/tracking_error_mps"]
  ax.set_ylim(0, v[(steps >= 300) & (steps <= until)].max() * 1.6)
  ax.set_ylabel("속도 추종 오차 [m/s]")
  ax.set_title("속도 추종", loc="left")

  for i, ax in enumerate(axes.flat):
    style(ax)
    tag(ax, "abcd"[i])
    ax.set_xlim(0, until)
    ax.set_xlabel("학습 반복 (iteration)")
    for x, name in ev:
      ax.axvline(x, color=MUTED, linewidth=0.5, linestyle=(0, (2, 2)), zorder=1)
  # 커리큘럼 시점은 모든 칸 위쪽에 번호만 적고, 뜻은 캡션에 쓴다 (출력에 번호 목록을 남긴다).
  for ax in axes.flat:
    for k, (x, _) in enumerate(ev):
      ax.text(x, 1.0, f"{k + 1}", transform=ax.get_xaxis_transform(), fontsize=5.8, color=MUTED,
              ha="center", va="bottom")
  save(fig, out, "fig1_training")
  for k, (x, name) in enumerate(ev):
    label = names.get(name, name.replace("λ cap", "λ 상한").replace("target", "목표 하한").replace("vx", "속도 범위 vx"))
    print(f"  그림 1 시점 {k + 1}: iteration {x} — {label}")


# ---------------------------------------------------------------------------------------------- 그림 2
def fig_conditioning(evals, baseline, out, model):
  rows = evals[model]
  noise = by_speed(rows, "robot_db")
  base = {r["target_velocity"]: r["robot_db"] for r in baseline} if baseline else {}
  speeds = list(noise)
  fig, ax = plt.subplots(figsize=(SINGLE, 2.75))
  style(ax)
  lo = min(min(t for t, _ in p) for p in noise.values())
  hi = max(max(t for t, _ in p) for p in noise.values())
  ax.plot([lo - 1, hi + 1], [lo - 1, hi + 1], color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
  ax.text(lo + 1.6, lo + 0.6, "소음 = 목표", fontsize=6.2, color=MUTED, ha="left", va="top")
  for k, v in enumerate(speeds):
    x, y = zip(*noise[v])
    ax.plot(x, y, color=C[k], marker="o", markersize=3.8, markeredgecolor="white", markeredgewidth=0.6,
            label=f"{v:g} m/s")
    if v in base:
      ax.axhline(base[v], color=C[k], linewidth=0.8, linestyle=(0, (5, 2)), alpha=0.9, zorder=1)
  ax.set_xlim(lo - 0.8, hi + 0.8)
  ax.set_xlabel("목표 소음 [dB]  (왼쪽일수록 엄격)")
  ax.set_ylabel("로봇 소음 [dB]")
  handles, labels = ax.get_legend_handles_labels()
  if base:
    handles.append(plt.Line2D([], [], color=BASE, linewidth=0.8, linestyle=(0, (5, 2))))
    labels.append("기본 보행 (같은 색 속도)")
  ax.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
            handlelength=1.8, columnspacing=1.0)
  save(fig, out, "fig2_conditioning")


# ---------------------------------------------------------------------------------------------- 그림 3
def fig_baseline(evals, baseline, out, model, reference_db):
  rows = evals[model]
  targets = sorted({r["target_db"] for r in rows})
  strict = targets[0]
  ref = min(targets, key=lambda t: abs(t - reference_db))
  speeds = sorted({r["target_velocity"] for r in rows})
  pick = lambda t, v, key: next(r[key] for r in rows if r["target_db"] == t and r["target_velocity"] == v)  # noqa: E731
  base = {r["target_velocity"]: r for r in baseline}
  groups = [("기본 보행", BASE, lambda v, key: base[v][key]),
            (f"QPace (목표 {ref:g} dB)", C[0], lambda v, key: pick(ref, v, key)),
            (f"QPace (목표 {strict:g} dB)", C[1], lambda v, key: pick(strict, v, key))]
  fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.45))
  fig.subplots_adjust(wspace=0.25)
  x = np.arange(len(speeds))
  width = 0.26
  for i, (ax, key, ylabel) in enumerate(zip(axes, ("robot_db", "tracking_error"),
                                             ("로봇 소음 [dB]", "속도 추종 오차 [m/s]"))):
    style(ax)
    tag(ax, "ab"[i])
    vals_all = [[f(v, key) for v in speeds] for _, _, f in groups]
    if key == "robot_db":  # 음수 dB 는 막대 대신 바닥(그림 아래 끝)에서 올라오게 그린다.
      floor = np.floor(min(map(min, vals_all))) - 1
    else:
      floor = 0.0
    for g, ((name, color, _), vals) in enumerate(zip(groups, vals_all)):
      pos = x + (g - 1) * width
      ax.bar(pos, np.array(vals) - floor, width * 0.92, bottom=floor, color=color, label=name,
             edgecolor="white", linewidth=0.6)
      for p, val in zip(pos, vals if key == "robot_db" else []):
        ax.text(p, val, f"{val:.1f}" if key == "robot_db" else f"{val:.3f}", ha="center", va="bottom",
                fontsize=5.2, color=INK)
    ax.set_xticks(x, [f"{v:g}" for v in speeds])
    ax.set_xlabel("명령 속도 [m/s]")
    ax.set_ylabel(ylabel)
    if key == "robot_db":
      ax.set_ylim(floor, max(map(max, vals_all)) + 1.2)
    else:
      ax.set_ylim(0, max(map(max, vals_all)) * 1.18)
  axes[0].legend(frameon=False, loc="upper left", ncol=1, handlelength=1.2)
  save(fig, out, "fig3_baseline")


# ---------------------------------------------------------------------------------------------- 그림 4
def fig_tradeoff(evals, baseline, out, model):
  rows = evals[model]
  speeds = sorted({r["target_velocity"] for r in rows})
  base = {r["target_velocity"]: r for r in baseline} if baseline else {}
  fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
  style(ax)
  for k, v in enumerate(speeds):
    pts = sorted((r["target_db"], r["tracking_error"], r["robot_db"]) for r in rows if r["target_velocity"] == v)
    _, te, db = zip(*pts)
    ax.plot(te, db, color=C[k], marker="o", markersize=3.6, markeredgecolor="white", markeredgewidth=0.6,
            label=f"{v:g} m/s")
    if v in base:
      ax.plot(base[v]["tracking_error"], base[v]["robot_db"], marker="*", markersize=8, color=C[k],
              markeredgecolor=INK, markeredgewidth=0.5, linestyle="none")
  handles, labels = ax.get_legend_handles_labels()
  if base:
    handles.append(plt.Line2D([], [], marker="*", markersize=7, color="white", markeredgecolor=INK,
                              markeredgewidth=0.6, linestyle="none"))
    labels.append("기본 보행")
  ax.legend(handles, labels, frameon=False, loc="lower right", handlelength=1.6)
  # 곡선과 같은 방향(목표가 엄격해지면 오른쪽 아래)을 빈 곳에 화살표로 보인다.
  ax.annotate("목표가 엄격할수록", xy=(0.27, 0.66), xytext=(0.15, 0.84), xycoords="axes fraction",
              fontsize=6.2, color=MUTED, ha="center", va="bottom",
              arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.7))
  ax.set_xlabel("속도 추종 오차 [m/s]")
  ax.set_ylabel("로봇 소음 [dB]")
  save(fig, out, "fig4_tradeoff")


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("run_dir", type=Path)
  parser.add_argument("--model", type=int, help="그림 2–4 에 쓸 체크포인트 iteration (기본: 가장 최근 eval_<iter>.csv)")
  parser.add_argument("--until", type=int, help="그림 1 의 x 축 끝 iteration (기본: 전체)")
  parser.add_argument("--prev-run", type=Path, help="이어 학습한 run 이면 이전 run 폴더 (그림 1 에 재개 전 구간을 붙인다)")
  parser.add_argument("--resume-label", help="그림 1 재개 시점 이름, 예: '앵커 1.0 → 0.3'")
  parser.add_argument("--reference-db", type=float, default=-52.2, help="그림 3 의 기준 목표 dB")
  parser.add_argument("--smooth", type=float, default=0.98)
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  out = args.out or Path("plots") / args.run_dir.name / "paper"
  out.mkdir(parents=True, exist_ok=True)
  evals = {}
  for p in args.run_dir.glob("eval_*.csv"):
    if p.stem.split("_", 1)[1].isdigit():
      evals[int(p.stem.split("_", 1)[1])] = read_csv(p)
  baseline_files = sorted(args.run_dir.glob("eval_baseline*.csv"))
  baseline = read_csv(baseline_files[-1]) if baseline_files else []
  fig_training(args.run_dir, out, args.smooth, args.until, args.prev_run, args.resume_label)
  if not evals:
    print("eval_<iter>.csv 없음: 그림 2–4 생략")
    return
  model = args.model if args.model is not None else max(evals)
  fig_conditioning(evals, baseline, out, model)
  if baseline:
    fig_baseline(evals, baseline, out, model, args.reference_db)
  else:
    print("eval_baseline*.csv 없음: 그림 3 생략")
  fig_tradeoff(evals, baseline, out, model)


if __name__ == "__main__":
  main()
