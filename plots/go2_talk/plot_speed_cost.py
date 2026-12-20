"""Plot the logged speed reward & cost, separately from common MuJoCo replays.

Run from the project root with python plots/go2_talk/plot_speed_cost.py --pptx.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_pdf import PdfPages
from plot_rows import (
    CENTERS,
    FINAL,
    RUNS,
    SEPARATORS,
    SPEEDS,
    STAGES,
    add_slide,
    canvas,
    row_name,
)
from plot_talk import COLORS, EVAL, GREY, INK, LOG, MODELS, axes, label

OUT = Path(__file__).resolve().parent / "speed_cost"
TRACK = "Episode_Reward/track_linear_velocity"
LANDING = "Episode_Reward/soft_landing"
NOISE = "Loss/noise_cost"
COST_LABELS = ("착지 페널티 크기", "접촉력·착지 속도 비용", "예측 소음 파워 비율")
LEFTS = (0.231, 0.628)
WIDTH = 0.315
ZOOM = ((0, 500, 1000), (10000, 10400, 10800), (75, 300, 600))
FULL = ((0, 5000, 10000), (10000, 11500, 12999), (0, 3000, 4500, 7500))
BREAKS = (5000, None, 4501)


def load_data():
    logs, replays = [], []
    for i, run in enumerate(RUNS):
        df = pd.read_csv(LOG / f"{run}.csv", index_col="iteration", float_precision="round_trip")
        key = NOISE if i else LANDING
        start = FULL[i][0]
        if not np.array_equal(df.index, np.arange(start, FINAL[i] + 1)):
            raise ValueError(f"Incomplete iteration sequence in {run}")
        if not np.isfinite(df[[TRACK, key]]).all().all() or not df[LANDING].le(0).all():
            raise ValueError(f"Invalid training data in {run}")
        if i and (not df[LANDING].eq(0).all() or not df[NOISE].ge(0).all()):
            raise ValueError(f"Unexpected cost configuration in {run}")
        # Keep the negative source column intact. Only the plotted magnitude changes sign.
        logs.append(df[[TRACK, key]].assign(cost=df[key] if i else -df[key]))
        replay = pd.read_csv(EVAL.parent / f"{run}_replay.csv")
        replay = replay[replay.vx_mps.isin(SPEEDS)].copy()
        if replay.duplicated(["checkpoint", "vx_mps", "env_id"]).any():
            raise ValueError(f"Duplicated replay observations for {run}")
        group = replay.groupby(["checkpoint", "vx_mps"])
        stats = group.agg(
            n=("env_id", "size"),
            tracking=("tracking", "mean"),
            tracking_sd=("tracking", "std"),
            noise_cost=("noise_cost", "mean"),
            noise_cost_sd=("noise_cost", "std"),
            resets=("resets", "sum"),
        )
        if not stats.n.eq((16, 16, 32)[i]).all() or not stats.groupby(level=0).size().eq(len(SPEEDS)).all():
            raise ValueError(f"Unexpected environment counts for {run}")
        if (
            stats.loc[FINAL[i]].resets.sum() != 0
            or not stats[["tracking", "noise_cost"]].apply(lambda x: x.between(0, 1).all()).all()
        ):
            raise ValueError(f"Check replay conditions for {run}")
        replays.append(stats)
    return logs, replays


def train_panel(fig, i, col, series, zoom):
    x, y, color = LEFTS[col], CENTERS[i], COLORS[i]
    ticks = (ZOOM if zoom else FULL)[i]
    lo, hi = ticks[0], ticks[-1]
    ax = axes(fig, (x, y - 0.046, WIDTH, 0.095))
    ax.tick_params(labelsize=12, pad=5)
    cut = BREAKS[i]
    segments = [series] if cut is None else (series.loc[: cut - 1], series.loc[cut:])
    for part in segments:
        raw = part.loc[lo:hi]
        if raw.empty:
            continue
        trend = part.rolling(51, min_periods=1, center=True).mean().loc[lo:hi]
        ax.plot(raw, color=color, alpha=0.17, lw=0.7)
        ax.plot(trend, color=color, lw=2.6)
    event = 300 if i == 2 and zoom else cut
    if event is not None and lo < event < hi:
        ax.axvline(event, color=GREY, lw=1, ls=(0, (3, 3)))
        note = "소음 제약 시작" if zoom else ("명령 범위 확대" if i == 0 else "학습 재개")
        height = 0.14 if (i == 0 and not col) or (i == 2 and zoom and not col) else 0.73
        if i == 2 and not zoom and not col:
            height = 0.12
        ax.text(
            event + 0.025 * (hi - lo), height, note, fontsize=11.5, color=GREY, transform=ax.get_xaxis_transform()
        )
    if col == 0:
        yticks = [(0, 0.45, 0.9), (0, 0.12, 0.24), (0.83, 0.86, 0.89) if zoom else (0, 0.45, 0.9)][i]
    else:
        yticks = [(0, 0.03, 0.06), (0.092, 0.096, 0.100), (1.3, 1.7, 2.1) if zoom else (0.5, 1.8, 3.1)][i]
    ax.set(xlim=(lo, hi), xticks=ticks, yticks=yticks)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    low, high = ax.get_ylim()
    ax.set_ylim(min(yticks[0], low), max(yticks[-1], high))
    first = series.loc[lo : lo + 99].mean()
    last = series.loc[hi - 99 : hi].mean()
    digits = 4 if col == 1 and i < 2 else 3
    title = COST_LABELS[i] if col else ("가중치 1.5" if i == 1 else "가중치 1.0")
    label(fig, x, y + 0.074, title, 13.5, INK, True)
    label(fig, x + WIDTH, y + 0.074, f"{first:.{digits}f} → {last:.{digits}f}", 14.8, color, True, "right")


def training(logs, zoom):
    fig = canvas(
        "학습 로그   /   " + ("초기 구간 확대" if zoom else "전체 기록"),
        "01    /    02" if zoom else "부록 A",
        "속도 추종 보상과 착지·소음 비용의 변화" if zoom else "저장된 전체 구간의 속도 추종 보상과 비용",
        [(0.045, "모델"), (LEFTS[0], "선속도 추종 보상  ↑"), (LEFTS[1], "착지 페널티 크기 또는 소음 비용  ↓")],
        [
            "가로축은 PPO 반복 번호다. 옅은 선은 반복별 값, 진한 선은 51회 이동평균이다. 상단 수치는 표시 구간의 첫 100회와 마지막 100회 평균이다.",
            "기본 보행은 착지 페널티의 절댓값을, QuietPaw와 QPace는 각자의 소음 비용을 표시했다. 보상 가중치와 비용 척도가 달라 행별 추세를 본다.",
        ],
    )
    for i, df in enumerate(logs):
        row_name(fig, i, STAGES[i])
        train_panel(fig, i, 0, df[TRACK], zoom)
        train_panel(fig, i, 1, df.cost, zoom)
    return fig


def final_policies(replays):
    fig = canvas(
        "공통 기준 재평가   /   명령 속도 0.50–1.25 m/s",
        "02    /    02",
        "같은 속도 명령에서 비교한 추종 보상과 착지 비용",
        [(0.045, "최종 정책"), (LEFTS[0], "속도 추종 보상  ↑"), (LEFTS[1], "착지 비용  ↓   ·   소음 대리 지표")],
        [
            "가로축은 명령 속도(m/s)다. 정지 출발 후 10초간 측정했다. 점은 환경 평균, 세로선은 환경 간 표준편차를 나타낸다.",
            "MuJoCo에서 추종 보상 가중치를 1로 통일했다. 착지 비용은 접촉력과 착지 속도로 계산한 0–1 범위의 소음 대리 지표다.",
        ],
    )
    for i, df in enumerate(replays):
        rows = df.loc[FINAL[i]].loc[list(SPEEDS)]
        row_name(fig, i, f"속도당 {int(rows.n.iloc[0])}개 환경")
        for col, key in enumerate(("tracking", "noise_cost")):
            ax = axes(fig, (LEFTS[col], CENTERS[i] - 0.048, WIDTH, 0.126))
            ax.tick_params(labelsize=12.2, pad=6)
            vals, sd = rows[key].to_numpy(), rows[f"{key}_sd"].to_numpy()
            color = COLORS[i]
            ax.errorbar(
                SPEEDS,
                vals,
                yerr=sd,
                fmt="-o",
                color=color,
                ms=7.5,
                mec="white",
                mew=1,
                lw=2.5,
                capsize=4,
                elinewidth=1.3,
                ecolor=color,
            )
            for x, v, err in zip(SPEEDS, vals, sd):
                upper = v < (0.85 if col == 0 else 0.1)
                ax.annotate(
                    f"{v:.3f}",
                    (x, v + err if upper else v - err),
                    xytext=(0, 10 if upper else -10),
                    textcoords="offset points",
                    va="center",
                    ha="center",
                    fontsize=13.4,
                    weight="bold",
                    color=color,
                )
            ax.set(xticks=SPEEDS, xlim=(0.42, 1.33))
            ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.2f}"))
            if col == 0:
                ax.set(ylim=(0.67, 1.01), yticks=(0.7, 0.85, 1.0))
            else:
                ax.set(ylim=(0.062, 0.143), yticks=(0.07, 0.10, 0.13))
    return fig


def checkpoints(replays):
    fig = canvas(
        "공통 기준 재평가   /   학습 시점별 비교",
        "부록 B",
        "학습 시점과 명령 속도에 따른 추종 보상과 착지 비용",
        [(0.045, "정책"), (LEFTS[0], "속도 추종 보상  ↑"), (LEFTS[1], "착지 비용  ↓   ·   소음 대리 지표")],
        [
            "가로축은 저장된 정책의 PPO 반복 번호다. 각 점은 같은 기준으로 10초간 재평가한 평균이며 선은 관측된 시점을 연결한다.",
            "기본 보행 0회는 실패 후 재시작한 구간을 포함한다. 추종 보상이 낮을 때는 움직임이 적어서 착지 비용도 낮을 수 있다.",
        ],
    )
    for i, m in enumerate(replays):
        row_name(fig, i, f"평가 시점 {m.index.get_level_values(0).nunique()}개")
        for col, key in enumerate(("tracking", "noise_cost")):
            ax = axes(fig, (LEFTS[col], CENTERS[i] - 0.049, WIDTH, 0.12))
            ax.tick_params(labelsize=11.8, pad=6)
            for speed, marker, c in zip(SPEEDS, ["o", "s", "^"], ["#6745AD", "#167E92", "#BF5A07"]):
                s = m.xs(speed, level="vx_mps")[key]
                ax.plot(s, color=c, ms=4.5, lw=1.6, marker=marker, label=f"{speed:.2f} m/s")
            ax.set(
                ylim=(-0.03, 1.04) if not col else (0.0, 0.14),
                yticks=(0, 0.5, 1) if not col else (0, 0.06, 0.12),
                xticks=((0, 5000, 10000), (9999, 11500, 12999), (0, 4500, 7500))[i],
            )
            ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax.margins(x=0.01)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.731, 0.947),
        ncol=3,
        frameon=False,
        fontsize=13.5,
        markerscale=1.4,
        columnspacing=1.5,
    )
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pptx", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        f
        for f in ("Noto Sans KR", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic")
        if f in fonts
    )
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "text.color": INK})
    logs, replays = load_data()
    pages = [
        ("01_training", training(logs, True)),
        ("02_by_speed", final_policies(replays)),
        ("03_full", training(logs, False)),
        ("04_checkpoints", checkpoints(replays)),
    ]
    if args.pptx:
        from pptx import Presentation
        from pptx.util import Inches

        deck = Presentation()
        deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
    with PdfPages(OUT / "go2_speed_cost.pdf") as pdf:
        for stem, fig in pages:
            fig.savefig(OUT / f"{stem}.png", dpi=160)
            pdf.savefig(fig)
            if args.pptx:
                add_slide(deck, fig, (1, *SEPARATORS, 0))
            plt.close(fig)
    if args.pptx:
        deck.save(OUT / "go2_speed_cost.pptx")
    pd.concat(replays, keys=MODELS, names=["model", "checkpoint", "command_mps"]).to_csv(
        OUT / "replay_summary.csv", float_format="%.9g", encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
