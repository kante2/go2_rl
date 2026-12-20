"""Create the three 16:9 Go2 talk figures from the existing training and evaluation CSVs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
LOG = OUT.parent / "go2_learning" / "data"
EVAL = OUT.parent / "go2_matlab" / "data" / "endpoints.csv"
INK, GREY, RULE = "#142840", "#50657B", "#D7E1EB"
COLORS = ["#235DA8", "#007B6D", "#BB511A"]
MODELS = ["기본 보행", "QuietPaw", "QPace"]


def label(fig, x, y, s, size=18, color=INK, bold=False, ha="left"):
    fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", ha=ha, va="center")


def line(fig, x1, x2, y, color=RULE, lw=1.2):
    fig.add_artist(Line2D([x1, x2], [y, y], lw=lw, color=color, transform=fig.transFigure))


def slide(index, section, title, foot):
    fig = plt.figure(figsize=(16, 9))
    label(fig, 0.055, 0.931, f"Go2     /     {section}", 15, GREY, True)
    label(fig, 0.946, 0.931, f"{index:02d}    /    03", 15, GREY, ha="right")
    label(fig, 0.053, 0.836, title, 30, bold=True)
    line(fig, 0.055, 0.945, 0.103)
    label(fig, 0.055, 0.055, foot, 14, GREY)
    return fig


def origins():
    fig = slide(
        1,
        "학습 경로",
        "QuietPaw는 처음부터 학습했고 QPace는 기존 보행 정책을 이어받았다",
        "QuietPaw 초기 학습은 체크포인트 설정과 학습 코드로 확인했다. 초기 10,000회의 원본 로그는 이 저장소에 없다.",
    )
    for x, s in zip([0.055, 0.234, 0.530, 0.790], ["모델", "초기 정책", "학습 과정", "보유한 로그 범위"]):
        label(fig, x, 0.716, s, 16, GREY, True)
    line(fig, 0.055, 0.945, 0.673, INK, 1.6)
    rows = [
        ("무작위 초기화", "평지에서 보행 학습", "속도 명령 범위 확대", "5,000회부터", "0–10,000회", "전체 학습"),
        (
            "무작위 초기화",
            "보행과 착지 비용을 함께 학습",
            "자체 정책에서 재개",
            "9,999회 모델로 3,000회 추가",
            "10,000–12,999회",
            "추가 학습 구간",
        ),
        (
            "사전 학습한 보행 정책",
            "model_34997.pt",
            "목표 소음에 맞춰 조정",
            "4,500회 모델에서 재개",
            "0–7,500회",
            "QPace 반복 번호",
        ),
    ]
    for i, (a, b, c, d, e, f) in enumerate(rows):
        y = 0.591 - i * 0.159
        color = COLORS[i]
        label(fig, 0.055, y, MODELS[i], 23, color, True)
        for x, upper, lower in [(0.234, a, b), (0.530, c, d), (0.790, e, f)]:
            label(fig, x, y + 0.023, upper, 18, INK, True)
            label(fig, x, y - 0.029, lower, 15.5, GREY)
        if i != 2:
            line(fig, 0.055, 0.945, y - 0.078)
    label(
        fig,
        0.055,
        0.156,
        "QPace의 0회는 사전 학습된 보행 정책을 불러온 시점이다. 이 정책과 첫 행의 기본 보행 모델은 서로 다른 실험에서 나왔다.",
        16,
        INK,
    )
    return fig


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ABBACC")
    ax.tick_params(length=0, pad=9, labelsize=14, colors=GREY)
    return ax


def training():
    fig = slide(
        2,
        "학습 곡선",
        "기본 보행의 초기 보상과 두 모델의 소음 제약 변화",
        "가로축은 PPO 반복 번호다. 옅은 선은 원본, 진한 선은 51회 이동평균이다. 상단 수치는 각 구간의 100회 평균이다.",
    )
    specs = [
        (
            "baseline",
            "Train/mean_reward",
            "평균 에피소드 보상",
            0,
            1000,
            0,
            901,
            [0, 500, 1000],
            [0, 20, 40, 60],
            (-8, 62),
            1,
            "초기 상승과 수렴 구간을 확대했다.",
        ),
        (
            "quietpaw",
            "Loss/noise_cost",
            "착지 충격 비용",
            10000,
            12999,
            10000,
            12900,
            [10000, 11500, 12999],
            [0.092, 0.096, 0.100],
            (0.090, 0.102),
            4,
            "추가 학습 초반에 비용이 낮아졌다.",
        ),
        (
            "qpace",
            "Loss/noise_violation_db",
            "목표 소음 초과량 (dB)",
            3300,
            7500,
            4401,
            7401,
            [3300, 4500, 6000, 7500],
            [0, 1, 2, 3],
            (0, 3.05),
            2,
            "3,300회부터 목표 소음 범위가 고정됐다.",
        ),
    ]
    for j, (run, tag, name, lo, hi, a, b, xt, yt, ylim, digits, note) in enumerate(specs):
        x = [0.055, 0.366, 0.678][j]
        col = COLORS[j]
        s = pd.read_csv(LOG / f"{run}.csv", index_col="iteration")[tag]
        means = [s.loc[i : i + 99].mean() for i in (a, b)]
        label(fig, x, 0.714, MODELS[j], 20, col, True)
        label(fig, x, 0.651, name, 17.5, INK)
        label(fig, x, 0.566, f"{means[0]:.{digits}f}  →  {means[1]:.{digits}f}", 28, col, True)
        label(fig, x, 0.504, f"{a:,}–{a + 99:,}회   /   {b:,}–{b + 99:,}회", 14, GREY)
        ax = axes(fig, [x + 0.048, 0.241, 0.213, 0.207])
        chunks = [(s.loc[:4500], lo, 4500), (s.loc[4501:], 4501, hi)] if j == 2 else [(s, lo, hi)]
        for chunk, first, last in chunks:
            raw = chunk.loc[first:last]
            trend = chunk.rolling(51, min_periods=1, center=True).mean().loc[first:last]
            ax.plot(raw, c=col, lw=0.65, alpha=0.15)
            ax.plot(trend, c=col, lw=2.6)
        ax.set(xticks=xt, yticks=yt, xlim=(lo, hi), ylim=ylim)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        if j == 2:
            ax.axvline(4501, linestyle="--", lw=1.3, color=GREY)
            ax.text(4720, 2.48, "학습 재개", color=GREY, fontsize=14)
        label(fig, x, 0.145, note, 14, GREY)
    return fig


def evaluation():
    # Mean the physical power across environments before converting to decibels.
    df = pd.read_csv(EVAL)
    df = df[df.model.isin([0, 1, 2])]
    assert df.groupby("model").iteration.unique().apply(list).tolist() == [[10000], [12999], [7500]]
    assert df.groupby(["model", "speed_mps"]).size().eq(32).all()
    m = df.groupby(["model", "speed_mps"]).mean()
    m["predicted_db"] = 10 * np.log10(m["power_re_fs2_s"])
    diff = m.loc[(0, 0.5), "predicted_db"] - m.loc[(2, 0.5), "predicted_db"]
    fig = slide(
        3,
        "공통 조건 평가",
        f"0.5 m/s 명령에서 QPace의 예측 소음은 기본 보행보다 {diff:.1f} dB 낮았다",
        "MuJoCo 평지  ·  속도별 32개 환경  ·  2초 가속 후 10초 평균  ·  QuietPaw 정숙도 0.5  ·  QPace 목표 −52.2 dB  ·  소음은 모델 예측값",
    )
    speeds = m.loc[0].index.to_numpy()
    v = m.loc[(slice(None), 0.5), "vx_mps"].to_numpy()
    label(
        fig,
        0.055,
        0.74,
        f"이때 평균 전진 속도는 기본 보행 {v[0]:.2f}, QPace {v[2]:.2f} m/s로 비슷했다. QuietPaw는 {v[1]:.2f} m/s로 명령 속도에 가장 가까웠다.",
        17,
        GREY,
    )
    label(
        fig,
        0.055,
        0.142,
        "1.5 m/s에서는 기본 보행과 QPace가 거의 전진하지 않았다. 이때의 낮은 소음을 보행 중 소음 감소로 해석하기 어렵다.",
        15,
        GREY,
    )
    for i, (left, key, title, ylim, yt) in enumerate(
        [
            (0.099, "vx_mps", "실제 전진 속도 (m/s)", (-0.1, 1.6), [0, 0.5, 1, 1.5]),
            (0.578, "predicted_db", "예측 소음 파워 (dB)", (-57, -38), [-55, -50, -45, -40]),
        ]
    ):
        label(fig, left - 0.04, 0.573, title, 19, INK, True)
        ax = axes(fig, [left, 0.273, 0.35, 0.245])
        ax.axvspan(0.44, 0.61, color="#EDF2F8")
        for j, (model, col, marker) in enumerate(zip(MODELS, COLORS, ["o", "s", "^"])):
            ax.plot(
                speeds, m.loc[j][key], lw=2.8, color=col, label=model, marker=marker, ms=10, mec="white", mew=1.3
            )
        ax.set(xlim=(0.44, 1.59), ylim=ylim, xticks=speeds, yticks=yt)
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.2f}"))
        ax.set_xlabel("명령 속도 (m/s)", labelpad=8, fontsize=15, color=GREY)
        if not i:
            fig.legend(
                *ax.get_legend_handles_labels(),
                ncol=3,
                frameon=False,
                fontsize=16,
                loc="center",
                bbox_to_anchor=(0.5, 0.659),
                columnspacing=2.7,
            )
    return fig


def save_deck(images):
    """An image per slide preserves Korean labels on machines without the font."""
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    deck.slide_width = Inches(40 / 3)
    deck.slide_height = Inches(7.5)
    for image in images:
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_picture(str(image), 0, 0, deck.slide_width, deck.slide_height)
    deck.save(OUT / "go2_talk.pptx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pptx", action="store_true", help="Also package PNG slides using python-pptx.")
    args = parser.parse_args()
    images = []
    families = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        f
        for f in ("Noto Sans KR", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic")
        if f in families
    )
    plt.rcParams.update({"font.family": family, "pdf.fonttype": 42, "text.color": INK})
    with PdfPages(OUT / "go2_talk.pdf") as deck:
        for draw, stem in zip([origins, training, evaluation], ["01_origins", "02_training", "03_evaluation"]):
            fig = draw()
            deck.savefig(fig)
            images.append(OUT / f"{stem}.png")
            fig.savefig(images[-1], dpi=160)
            plt.close(fig)
    if args.pptx:
        save_deck(images)


if __name__ == "__main__":
    main()
