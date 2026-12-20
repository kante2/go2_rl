"""Build the row-by-model Go2 slides. Run python plots/go2_talk/plot_rows.py --pptx."""

import argparse
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
from plot_talk import (
    COLORS,
    EVAL,
    GREY,
    INK,
    LOG,
    MODELS,
    RULE,
    axes,
    label,
    line,
    origins,
)

OUT = Path(__file__).resolve().parent / "rows"
RUNS = ("baseline", "quietpaw", "qpace")
STAGES = ("처음부터 학습", "자체 정책에서 재개", "기존 보행 정책 활용")
SPEEDS = (0.50, 1.00, 1.25)
FINAL = (10000, 12999, 7500)
CENTERS = (0.632, 0.428, 0.224)
SEPARATORS = (0.734, 0.530, 0.326, 0.122)
REWARD = "Train/mean_reward"
# Shown ranges, tick labels, y ticks, number of decimals in the 100-iteration summaries.
RETURNS = (
    ((0, 500, 1000), (0, 30, 60), 1),
    ((10000, 10400, 10800), (-4, 2, 8), 2),
    ((75, 300, 600), (54, 57, 60), 1),
)
COSTS = (
    ("Episode_Reward/soft_landing", "착지 충격 페널티", (0, 500, 1000), (-0.06, -0.03, 0), 4),
    ("Loss/noise_cost", "착지 충격 비용", (10000, 11500, 12999), (0.092, 0.096, 0.100), 4),
    ("Loss/noise_violation_db", "목표 초과량 (dB)", (3300, 4500, 6000, 7500), (0, 1.5, 3), 2),
)


def read_data():
    logs = [pd.read_csv(LOG / f"{key}.csv", index_col="iteration") for key in RUNS]
    for frame, last in zip(logs, FINAL):
        if frame.index[-1] != last or not frame.index.to_series().diff().dropna().eq(1).all():
            raise ValueError("Training logs must contain uninterrupted runs through the final checkpoint.")
    df = pd.read_csv(EVAL)
    df = df[df.model.isin(range(3))]
    for i, last in enumerate(FINAL):
        rows = df[df.model == i]
        counts = rows.groupby("speed_mps").environment.nunique()
        if not rows.iteration.eq(last).all() or not counts.loc[[*SPEEDS, 1.5]].eq(32).all():
            raise ValueError(f"Unexpected replay settings for {RUNS[i]}")
    if df.duplicated(["model", "speed_mps", "environment"]).any():
        raise ValueError("Duplicate replay environments")
    m = df.groupby(["model", "speed_mps"])[["vx_mps", "xy_error_mps", "power_re_fs2_s"]].mean()
    # Average power in linear units first. An average of dB values would give a different statistic.
    m["db"] = 10 * np.log10(m.pop("power_re_fs2_s"))
    return logs, m.loc[(slice(None), list(SPEEDS)), :].sort_index(), m.xs(1.5, level="speed_mps")


def canvas(section, number, title, headings, foot):
    fig = plt.figure(figsize=(16, 9))
    label(fig, 0.046, 0.949, f"Go2    /    {section}", 14.5, GREY, True)
    label(fig, 0.953, 0.949, number, 14.5, GREY, ha="right")
    label(fig, 0.044, 0.864, title, 28, bold=True)
    for x, text in headings:
        label(fig, x, 0.777, text, 16, GREY, True)
    for k, y in enumerate(SEPARATORS):
        line(fig, 0.045, 0.955, y, INK if k == 0 else RULE, 1.5 if k == 0 else 1)
    for k, txt in enumerate(foot):
        label(fig, 0.046, 0.078 - 0.042 * k, txt, 13.5, GREY)
    return fig


def row_name(fig, i, detail):
    label(fig, 0.045, CENTERS[i] + 0.022, MODELS[i], 21, COLORS[i], True)
    label(fig, 0.046, CENTERS[i] - 0.032, detail, 13.3, GREY)


def trend(fig, frame, i, left, width, cost=False):
    if cost:
        key, name, xt, yt, digits = COSTS[i]
    else:
        xt, yt, digits = RETURNS[i]
        key, name = REWARD, "평균 보상"
    s = frame[key]
    lo, hi = xt[0], xt[-1]
    y = CENTERS[i]
    color = COLORS[i]
    ax = axes(fig, [left, y - 0.046, width, 0.100])
    ax.tick_params(labelsize=11.8, pad=5)
    # Do not smooth through a curriculum change or through the restart.
    splits = (5000, None, 4501)
    cut = splits[i]
    parts = [s] if cut is None else [s.loc[: cut - 1], s.loc[cut:]]
    for part in parts:
        raw = part.loc[lo:hi]
        if raw.empty:
            continue
        ma = part.rolling(51, center=True, min_periods=1).mean().loc[lo:hi]
        ax.plot(raw, lw=0.7, color=color, alpha=0.16)
        ax.plot(ma, lw=2.4, color=color, solid_capstyle="round")
    if i == 2:
        event, text = (4501, "재개") if cost else (300, "소음 제약 시작")
        ax.axvline(event, color=GREY, ls="--", lw=1)
        ax.text(
            event + (hi - lo) * 0.025,
            0.73 if cost else 0.16,
            text,
            fontsize=11.5,
            color=GREY,
            transform=ax.get_xaxis_transform(),
        )
    ax.set(xticks=xt, xlim=(lo, hi), yticks=yt)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.margins(y=0.07)
    bottom, top = ax.get_ylim()
    ax.set_ylim(min(bottom, min(yt)), max(top, max(yt)))
    # For QPace compare the 100 iterations immediately before resumption with the last 100.
    first = 4401 if i == 2 and cost else lo
    a, b = s.loc[first : first + 99].mean(), s.loc[hi - 99 : hi].mean()
    delta = f"{a:.{digits}f} → {b:.{digits}f}".replace("-", "−")
    return name, delta


def training(logs):
    fig = canvas(
        "학습 곡선",
        "02    /    03",
        "모델별 보상과 착지·소음 지표의 변화",
        [(0.045, "학습 방식"), (0.235, "평균 에피소드 보상"), (0.624, "모델별 페널티와 소음 제약")],
        [
            "가로축은 PPO 반복 번호다. 옅은 선은 원본, 진한 선은 51회 이동평균이다. 학습 조건과 지표 단위가 달라 각 그래프의 추세를 비교한다.",
            "수치는 표시 구간의 첫 100회와 마지막 100회 평균이다. QPace의 목표 초과량은 재개 직전 100회와 마지막 100회를 비교했다.",
        ],
    )
    for i, frame in enumerate(logs):
        row_name(fig, i, STAGES[i])
        y = CENTERS[i]
        for left, cost in [(0.235, False), (0.624, True)]:
            name, delta = trend(fig, frame, i, left, 0.316, cost)
            if cost:
                label(fig, left, y + 0.074, name, 13.3, INK, True)
            label(fig, left + 0.316, y + 0.074, delta, 14.3, COLORS[i], True, ha="right")
    return fig


def speed_plot(fig, m, i, x, width, noise=False):
    color, y = COLORS[i], CENTERS[i]
    ax = axes(fig, [x, y - 0.049, width, 0.116])
    ax.tick_params(labelsize=12.5, pad=6)
    xs = np.asarray(SPEEDS)
    values = m.loc[i].loc[list(SPEEDS), "db" if noise else "vx_mps"].to_numpy()
    if noise:
        ax.set(ylim=(-57, -36), yticks=[-55, -48, -41])
    else:
        ax.set(ylim=(0.22, 1.51), yticks=[0.4, 0.8, 1.2])
        ax.plot(xs, xs, color=GREY, lw=1.4, ls=(0, (4, 3)))
    ax.plot(xs, values, lw=2.5, color=color, marker="o", ms=8, mec="white", mew=1)
    for j, (xx, v) in enumerate(zip(xs, values)):
        offset = (0, 12) if noise or j == 0 else (0, -15)
        val = f"{v:.1f}" if noise else f"{v:.2f}"
        ax.annotate(
            val.replace("-", "−"),
            (xx, v),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=13.3,
            weight="bold",
            color=color,
        )
    ax.set(xticks=xs, xlim=(0.43, 1.32))
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.2f}"))


def evaluation(m):
    fig = canvas(
        "공통 조건 평가   /   명령 속도 0.50–1.25 m/s",
        "03    /    03",
        "QuietPaw는 속도 추종 오차가 가장 작고 QPace는 예측 소음이 가장 낮았다",
        [(0.045, "평가 모델"), (0.230, "평균 전진 속도 (m/s)"), (0.626, "예측 소음 파워 (dB)")],
        [
            "각 그래프의 가로축은 명령 속도(m/s)다. 왼쪽 점선은 명령 속도와 전진 속도가 일치하는 경우를 나타낸다.",
            "MuJoCo 평지  ·  속도별 32개 환경  ·  2초 가속 후 10초 평균  ·  QuietPaw 정숙도 0.5  ·  QPace 목표 −52.2 dB  ·  소음은 시뮬레이션 예측값",
        ],
    )
    for i in range(3):
        row_name(fig, i, f"{FINAL[i]:,}회 모델")
        speed_plot(fig, m, i, 0.23, 0.326)
        speed_plot(fig, m, i, 0.626, 0.326, True)
    return fig


def summary(logs, m):
    fig = canvas(
        "학습 및 공통 조건 평가",
        "요약",
        "세 보행 모델의 학습 과정과 속도별 성능",
        [
            (0.045, "모델"),
            (0.223, "평균 에피소드 보상"),
            (0.534, "평가 지표"),
        ],
        [
            "왼쪽은 학습 구간을 확대한 그래프다. 가로축은 PPO 반복 번호이며 진한 선은 51회 이동평균이다. 모델마다 보상 가중치가 다르다.",
            "오른쪽은 MuJoCo에서 속도별 32개 환경을 평가한 결과다. 추종 오차는 평면 속도 벡터의 오차 크기이며 소음은 모델 예측값이다.",
        ],
    )
    xpos = (0.713, 0.815, 0.917)
    for x, speed in zip(xpos, SPEEDS):
        label(fig, x, 0.777, f"{speed:.2f} m/s", 16, GREY, True, "center")
    for i, frame in enumerate(logs):
        y = CENTERS[i]
        row_name(fig, i, STAGES[i])
        _, delta = trend(fig, frame, i, 0.223, 0.249)
        label(fig, 0.223, y + 0.074, "처음과 끝 100회 평균", 12.5, GREY)
        label(fig, 0.472, y + 0.074, delta, 13, COLORS[i], True, "right")
        fields = [("전진 속도", "vx_mps", 2), ("추종 오차", "xy_error_mps", 3), ("예측 소음", "db", 1)]
        for r, (name, tag, decimals) in enumerate(fields):
            yy = y + 0.056 - r * 0.056
            label(fig, 0.534, yy, name + (" (dB)" if r == 2 else " (m/s)"), 13.7, GREY)
            for x, speed in zip(xpos, SPEEDS):
                v = m.loc[(i, speed), tag]
                label(
                    fig,
                    x,
                    yy,
                    f"{v:.{decimals}f}".replace("-", "−"),
                    16.5,
                    COLORS[i] if r == 0 else INK,
                    r == 0,
                    "center",
                )
    return fig


def appendix(high):
    fig = canvas(
        "부록   /   별도 속도 조건",
        "1.50 m/s",
        "1.50 m/s 명령에서는 전진 속도 차이가 컸다",
        [
            (0.045, "평가 모델"),
            (0.250, "평균 전진 속도 (m/s)"),
            (0.600, "추종 오차 (m/s)"),
            (0.786, "예측 소음 (dB)"),
        ],
        [
            "기본 보행과 QPace는 거의 전진하지 않았다. 이 조건에서 낮은 예측 소음을 보행 중 소음 감소로 해석하기 어렵다.",
            "MuJoCo 평지  ·  모델별 32개 환경  ·  2초 가속 후 10초 평균  ·  QuietPaw 정숙도 0.5  ·  QPace 목표 −52.2 dB",
        ],
    )
    for i in range(3):
        y, color = CENTERS[i], COLORS[i]
        row_name(fig, i, f"{FINAL[i]:,}회 모델")
        v = high.loc[i, "vx_mps"]
        label(fig, 0.250, y + 0.03, f"{v:.3f}", 21, color, True)
        fig.patches.extend(
            plt.Rectangle(
                (0.250, y - 0.036),
                0.283 * z / 1.5,
                0.024,
                transform=fig.transFigure,
                facecolor=c,
                edgecolor="none",
            )
            for z, c in [(1.5, RULE), (v, color)]
        )
        label(fig, 0.63, y, f"{high.loc[i, 'xy_error_mps']:.3f}", 20)
        label(fig, 0.82, y, f"{high.loc[i, 'db']:.1f}".replace("-", "−"), 20)
    return fig


def add_slide(deck, fig, cuts):
    """Keep each horizontal strip movable while preserving the exact plot layout."""
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    cuts = [round(cut * 1440) / 1440 for cut in cuts]
    for top, bottom in pairwise(cuts):
        buf = BytesIO()
        bounds = Bbox.from_extents(0, 9 * bottom, 16, 9 * top)
        fig.savefig(buf, dpi=160, bbox_inches=bounds)
        y0, y1 = (round(deck.slide_height * (1 - point)) for point in (top, bottom))
        slide.shapes.add_picture(buf, 0, y0, deck.slide_width, y1 - y0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pptx", action="store_true", help="Export PowerPoint slides using python-pptx.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    families = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        f
        for f in ("Noto Sans KR", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic")
        if f in families
    )
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "text.color": INK})
    logs, m, high = read_data()
    if args.pptx:
        from pptx import Presentation
        from pptx.util import Inches

        def empty_deck():
            deck = Presentation()
            deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
            return deck

        deck = empty_deck()
    with PdfPages(OUT / "go2_rows.pdf") as pdf:
        for name, fig in [("01_origins", origins()), ("02_training", training(logs)), ("03_speed", evaluation(m))]:
            fig.savefig(OUT / f"{name}.png", dpi=160)
            pdf.savefig(fig)
            if args.pptx:
                cuts = (1, 0.673, 0.513, 0.354, 0.208, 0) if name == "01_origins" else (1, *SEPARATORS, 0)
                add_slide(deck, fig, cuts)
            plt.close(fig)
    if args.pptx:
        deck.save(OUT / "go2_rows.pptx")
    for name, fig in [("summary", summary(logs, m)), ("appendix_150", appendix(high))]:
        fig.savefig(OUT / f"{name}.png", dpi=160)
        fig.savefig(OUT / f"{name}.pdf")
        if args.pptx:
            page = empty_deck()
            add_slide(page, fig, (1, *SEPARATORS, 0))
            page.save(OUT / f"{name}.pptx")
        plt.close(fig)
    m.rename(index=dict(enumerate(MODELS)), level="model").to_csv(
        OUT / "speed_050_125.csv", float_format="%.9g", encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
