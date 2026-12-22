"""Prepare publication figures 30–32 from the existing run summaries, without re-estimating any signals."""

import argparse
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "speed_physics"
DEST = HERE / "speed_physics_paper"
DATA = SOURCE / "data" if (SOURCE / "data").exists() else DEST / "data"
MM = 1 / 25.4
INK = "#1d242b"
GRID = "#d8dee2"
LIVE = "#d63e36"
PRED = "#008264"
FORCE = "#2a61ab"
SPEED = "#ce7200"
COST = "#7c509f"
LINE = {
    "mic": (LIVE, "o", "-"),
    "model": (PRED, "s", (0, (5, 2))),
    "force": (FORCE, "^", (0, (2.0, 1.65))),
    "speed": (SPEED, "D", (0, (5, 1.5, 1.2, 1.5))),
    "cost": (COST, "^", (0, (2.2, 1.6))),
}
W = 180.0
H = 86.0
KO = False


def tr(ko, en):
    return ko if KO else en


def setup_font(tmp):
    fpath = os.getenv("KOREAN_FONT")
    if fpath:
        font = TTFont(fpath, fontNumber=0)
    else:
        path, idx = subprocess.check_output(
            ["fc-match", "-f", "%{file}|%{index}", "Noto Sans CJK KR"], text=True
        ).split("|")
        font = TTFont(path, fontNumber=int(idx))
    if "fvar" in font:
        instantiateVariableFont(font, {"wght": 400}, inplace=True, updateFontNames=True)
    if ord("음") not in font.getBestCmap():
        raise ValueError("Set KOREAN_FONT to a Korean font file.")
    cff = "CFF " in font
    path = Path(tmp) / ("KR.otf" if cff else "KR.ttf")
    font.save(path)
    fm.fontManager.addfont(path)
    return fm.FontProperties(fname=path).get_name(), cff


def design(korean, cff):
    family = (
        "Liberation Sans" if any(f.name == "Liberation Sans" for f in fm.fontManager.ttflist) else "DejaVu Sans"
    )
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "font.family": [family, korean] if KO else [family],
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 3 if KO and cff else 42,
            "svg.fonttype": "path",
            "svg.hashsalt": "go2-physics-paper",
            "font.size": 9,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.edgecolor": INK,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 9.2,
        }
    )


@dataclass(frozen=True)
class Panel:
    name: str
    window: str
    label: str
    signals: tuple
    limits: tuple
    step: float
    decimals: int


@dataclass(frozen=True)
class Plate:
    file: str
    title: str
    panels: tuple
    key: tuple


def plates():
    force = tr("최대 접촉력 (N)", "Peak force (N)")
    speed2 = tr("하강 속도 제곱 (m²/s²)", "Squared speed (m²/s²)")
    keys = (("force", tr("접촉력", "Contact force")), ("speed", tr("하강 속도 제곱", "Squared landing speed")))
    key2 = (keys[0], ("speed", tr("하강 속도", "Downward speed")))
    rawforce = (("force_n", "force"),)
    rawspeed = (("down2_m2s2", "speed"),)
    out = [
        Plate(
            "30_speed_vs_physics",
            tr("착지 직후 80 ms의 소음과 QuietPaw 물리량", "Landing noise and QuietPaw inputs over 80 ms"),
            (
                Panel(
                    tr("접촉력 · 착지 후 80 ms", "Contact force, first 80 ms"),
                    "80ms",
                    force,
                    rawforce,
                    (65, 72),
                    1,
                    0,
                ),
                Panel(
                    tr("하강 속도 제곱 · 착지 후 80 ms", "Squared speed, first 80 ms"),
                    "80ms",
                    speed2,
                    rawspeed,
                    (0.02, 0.18),
                    0.04,
                    2,
                ),
            ),
            keys,
        ),
        Plate(
            "30b_touchdown_feet",
            tr("착지한 두 발의 접촉력과 하강 속도", "Contact force and downward speed of the landing feet"),
            (
                Panel(
                    tr("착지한 발의 최대 접촉력", "Peak force at touchdown"),
                    "80ms",
                    force,
                    (("td_force_n", "force"),),
                    (60, 120),
                    10,
                    0,
                ),
                Panel(
                    tr("착지 직전 하강 속도", "Pre-impact speed"),
                    "80ms",
                    tr("하강 속도 (m/s)", "Downward speed (m/s)"),
                    (("td_down_mps", "speed"),),
                    (0.5, 1.2),
                    0.1,
                    1,
                ),
            ),
            key2,
        ),
        Plate(
            "30c_steady_walking",
            tr(
                "정속 직진 구간의 소음과 QuietPaw 물리량",
                "Walking noise and QuietPaw inputs during steady walking",
            ),
            (
                Panel(
                    tr("접촉력 · 정속 직진", "Contact force, steady walking"),
                    "full",
                    force,
                    rawforce,
                    (54, 61),
                    1,
                    0,
                ),
                Panel(
                    tr("하강 속도 제곱 · 정속 직진", "Squared speed, steady walking"),
                    "full",
                    speed2,
                    rawspeed,
                    (0, 0.05),
                    0.01,
                    2,
                ),
            ),
            keys,
        ),
    ]
    for total in (False, True):
        labels = (
            (("cost", tr("QuietPaw 총비용", "QuietPaw cost")),)
            if total
            else (("force", tr("접촉력 항", "Force term")), ("speed", tr("하강 속도 항", "Velocity term")))
        )
        params = []
        for i, w in enumerate(("full", "80ms")):
            title = (
                tr("정속 직진 구간", "Steady walking")
                if i == 0
                else tr("착지 직후 80 ms", "First 80 ms after contact")
            )
            if total:
                params.append(
                    Panel(
                        title,
                        w,
                        tr("QuietPaw 총비용", "QuietPaw cost"),
                        (("cost", "cost"),),
                        (0.16, 0.30),
                        0.02,
                        2,
                    )
                )
            else:
                params.append(
                    Panel(
                        title,
                        w,
                        tr("비용 항", "Cost term"),
                        (("force_term", "force"), ("velocity_term", "speed")),
                        (0, 0.55),
                        0.1,
                        1,
                    )
                )
        name = "32_quietpaw_cost" if total else "31_quietpaw_terms"
        header = (
            tr("전진 속도에 따른 소음과 QuietPaw 총비용", "Sound level and QuietPaw cost vs. forward speed")
            if total
            else tr(
                "전진 속도에 따른 소음과 QuietPaw 비용의 두 항",
                "Sound level and QuietPaw cost components vs. forward speed",
            )
        )
        out.append(Plate(name, header, tuple(params), labels))
    return out


def validated_bands():
    # Check the published values against equal-weight means over the original trials.
    g = pd.read_csv(DATA / "bands.csv").query("n == 5").sort_values(["window", "speed"])
    r = pd.read_csv(DATA / "runs.csv").query("split != 'later'")
    assert len(r) == 30 and len(g) == 6 and r.trial.nunique() == 15
    assert g.loc[g.window == "80ms", "feet"].sum() == 508
    fields = [
        "speed",
        "mic_dba",
        "pred_dba",
        "force_n",
        "down2_m2s2",
        "td_force_n",
        "td_down_mps",
        "force_term",
        "velocity_term",
        "cost",
    ]
    for _, row in g.iterrows():
        runs = r[(r.window == row.window) & (r.band == row.band)]
        assert len(runs) == 5 and runs.split.eq("validation").sum() == 1
        np.testing.assert_allclose(row[fields].to_numpy(float), runs[fields].mean(), atol=1e-9)
        np.testing.assert_allclose(
            row[[k + "_se" for k in fields]].to_numpy(float), runs[fields].sem(), atol=1e-9
        )
    return g


def pen(kind):
    c, m, ls = LINE[kind]
    return {
        "color": c,
        "ls": ls,
        "lw": 1.65,
        "marker": m,
        "markersize": 5.35 if m != "D" else 4.8,
        "markerfacecolor": c if kind == "mic" else "white",
        "markeredgecolor": "white" if kind == "mic" else c,
        "markeredgewidth": 0.65 if kind == "mic" else 1.25,
    }


def trace(ax, g, col, kind):
    x = g.speed.to_numpy()
    y = g[col].to_numpy()
    se = g[col + "_se"].to_numpy()
    ymin, ymax = ax.get_ylim()
    assert (y - se > ymin).all() and (y + se < ymax).all(), (col, y)
    ax.fill_between(x, y - se, y + se, color=LINE[kind][0], alpha=0.145, lw=0, zorder=1)
    ax.plot(x, y, **pen(kind), zorder=3)


def panel(fig, p, idx, box, bands, tag_y, levels):
    g = bands[bands.window == p.window]
    a = fig.add_axes(box)
    b = a.twinx()
    for ax in [a, b]:
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(direction="out", length=2.6, width=0.60, pad=3.2)
    for sp in ["left", "bottom"]:
        a.spines[sp].set_visible(True)
        a.spines[sp].set_color(INK)
    color = LINE[p.signals[0][1]][0] if len(p.signals) == 1 else INK
    b.spines["right"].set_visible(True)
    b.spines["right"].set_color(color)
    b.tick_params(axis="y", colors=color)
    b.set_ylim(*p.limits)
    b.set_yticks(np.arange(p.limits[0], p.limits[1] + 0.05 * p.step, p.step))
    b.yaxis.set_major_formatter(FormatStrFormatter(f"%.{p.decimals}f"))
    b.set_ylabel(p.label, labelpad=4.2, color=color)
    a.set_xlim(0.316, 0.79)
    a.set_xticks(g.speed, [f"{x:.2f}" for x in g.speed])
    a.set_ylim(*levels)
    a.set_yticks(np.arange(2 * np.ceil(levels[0] / 2), levels[1], 2))
    a.grid(axis="y", color=GRID, lw=0.5)
    a.grid(axis="x", color="#e9ebed", lw=0.4)
    a.set_ylabel(tr("소음 레벨 (dBA)", "Sound level (dBA)"), labelpad=3.5)
    a.set_xlabel(tr("전진 속도 (m/s)", "Forward speed (m/s)"), labelpad=3.3)
    fig.text(box[0], tag_y, f"({chr(97 + idx)})", fontsize=10.5, weight="bold", ha="left", va="center")
    fig.text(box[0] + 7.0 / (fig.get_figwidth() * 25.4), tag_y, p.name, fontsize=9.7, ha="left", va="center")
    trace(a, g, "mic_dba", "mic")
    trace(a, g, "pred_dba", "model")
    for col, kind in p.signals:
        trace(b, g, col, kind)


def draw(plate, bands, stacked=False):
    keys = [
        ("mic", tr("마이크 실측", "Measured noise")),
        ("model", tr("QPACE 예측", "QPACE prediction")),
        *plate.key,
    ]
    if stacked:
        width, height = 88, 154
        x0, span = 12, 62
        base = [83, 14]
        legend_y = height - 6.8
    else:
        width, height = W, H
        x0, span = 12.5, 63.5
        base = [14, 14]
        legend_y = height - 5.35
    fig = plt.figure(figsize=(width * MM, height * MM))
    # Within each plate use one dBA scale, including comparisons of two time windows.
    windows = {p.window for p in plate.panels}
    levels = (51, 65) if len(windows) > 1 else ((58, 65) if "80ms" in windows else (52, 61))
    for i, p in enumerate(plate.panels):
        x = x0 + (0 if stacked else i * 90)
        h = 48 if stacked else 53
        panel(
            fig,
            p,
            i,
            [x / width, base[i] / height, span / width, h / height],
            bands,
            (base[i] + h + 5.3) / height,
            levels,
        )
    if stacked and len(keys) == 4:
        keys = [keys[0], keys[2], keys[1], keys[3]]
    fig.legend(
        [Line2D([], [], **pen(k)) for k, n in keys],
        [n for k, n in keys],
        loc="center",
        bbox_to_anchor=(0.5, legend_y / height),
        ncol=2 if stacked else len(keys),
        handlelength=2.35,
        handletextpad=0.55,
        columnspacing=1.5 if not stacked else 1.2,
        labelspacing=0.50,
        fontsize=8.5 if stacked else 9.3,
        borderaxespad=0,
        borderpad=0,
        frameon=False,
    )
    return fig


def captions():
    if KO:
        return [
            "착지 직후 80 ms의 소음과 QuietPaw 입력. (a) 발별 최대 접촉력과 (b) 착지 직전 하강 속도 제곱을 대각 착지 254건에서 계산했다. 네 발에 대해 20 ms 구간 네 개를 평균했으며 새 착지가 없는 발의 속도 입력은 0으로 두었다. 마이크 실측과의 피어슨 상관계수는 접촉력 −0.337, 속도 제곱 0.947, QPACE 예측 0.955였다.",
            "새로 착지한 두 발의 운동과 착지음. 동일한 대각 착지 254건에 대해 (a) 발이 닿은 20 ms 구간의 최대 접촉력과 (b) 착지 직전 하강 속도의 크기를 계산했다. 새로 닿은 두 발에 한정하면 두 물리량 모두 속도에 따라 증가했다. 실측과의 피어슨 상관계수는 접촉력 0.927, 하강 속도 0.953, QPACE 예측 0.955였다.",
            "정속 직진 구간의 소음과 QuietPaw 입력. 각 주행의 모든 20 ms 구간과 네 발에 대해 (a) 최대 접촉력과 (b) 하강 속도 제곱을 평균했다. 전진 속도가 0.51에서 0.75 m/s로 증가할 때 실측은 1.10 dB 증가했고, 최대 접촉력 평균은 58.16에서 57.37 N으로 감소했다. 실측과의 피어슨 상관계수는 접촉력 0.216, 속도 제곱 0.921, QPACE 예측 0.924였다.",
            "실측 소음과 QuietPaw 비용의 두 항. (a) 정속 직진 구간 전체와 (b) 대각 착지 후 80 ms에서 각각 접촉력과 하강 속도를 비용으로 변환했다. 오른쪽 축은 가중치를 적용하기 전의 무차원 비용이다. 실측과의 피어슨 상관계수는 접촉력 항과 속도 항 순으로 (a) −0.0002와 0.905, (b) 0.525와 0.948이었다.",
            "전진 속도에 따른 소음과 QuietPaw 총비용. 오른쪽 축은 접촉력 항과 하강 속도 항에 각각 0.5를 곱해 더한 무차원 비용이다. 실측과의 피어슨 상관계수는 (a) 정속 직진 구간에서 QuietPaw 0.268, QPACE 예측 0.924였고, (b) 대각 착지 후 80 ms에서 각각 0.794와 0.955였다.",
        ]
    return [
        "Sound level and QuietPaw inputs during the first 80 ms after contact. For 254 diagonal footfall pairs, we averaged (a) peak contact force and (b) squared downward speed across four feet and four 20 ms intervals. The speed input was zero for a foot without a new contact. Pearson correlations with measured sound were −0.337 for force, 0.947 for squared speed and 0.955 for the QPACE prediction.",
        "Landing mechanics and sound for the two feet making contact. For the same 254 diagonal footfall pairs, we computed (a) the peak force in the 20 ms interval containing touchdown and (b) downward speed just before touchdown. Both quantities increased with forward speed. Pearson correlations with measured sound were 0.927 for force, 0.953 for downward speed and 0.955 for the QPACE prediction.",
        "Sound level and QuietPaw inputs during steady walking. We averaged (a) peak contact force and (b) squared downward speed over all four feet and all 20 ms intervals. From 0.51 to 0.75 m/s, measured noise rose by 1.10 dB while mean peak force fell from 58.16 to 57.37 N. Pearson correlations with measured sound were 0.216 for force, 0.921 for squared speed and 0.924 for the QPACE prediction.",
        "Sound level and the two QuietPaw cost terms during (a) steady walking and (b) the first 80 ms after contact. The right axis shows the dimensionless force and velocity terms before weighting. Their respective Pearson correlations with measured sound were −0.0002 and 0.905 in (a) and 0.525 and 0.948 in (b).",
        "Sound level and QuietPaw cost versus forward speed. The right axis shows the equally weighted mean of the dimensionless force and velocity terms. Pearson correlations with measured sound for the QuietPaw cost and the QPACE prediction were 0.268 and 0.924 during (a) steady walking and 0.794 and 0.955 during (b) the first 80 ms after contact.",
    ]


def methods():
    return tr(
        "점은 각 속도 구간의 일반 보행 5회 평균이고 음영은 평균의 표준오차(±1 SE)다. 선은 세 평균을 잇는다. 전진 속도는 다리 오도메트리, 접촉력은 관절 토크로 추정했다. 왼쪽 축에는 마이크 실측과 QPACE의 DiffImpact 예측을 dBA로 표시했다. 실측에는 모터 및 주변 소리가 포함되며 모델은 착지음을 예측한다. 상관계수는 15회 주행별 값으로 계산했고, 이 중 12회는 소음 모델 훈련에 쓰였다.",
        "Markers show means of five baseline runs per speed band. Shading denotes ±1 standard error across runs. Lines connect the three means. We estimated forward speed from leg odometry and force from joint torques. The left axis shows microphone measurements and QPACE predictions in dBA. The DiffImpact model predicts impact noise. The microphone also captured motor and ambient noise. Correlations use all 15 run means, including 12 runs used to fit the acoustic model.",
    )


def write_captions(folder, items):
    common = methods()
    entries = [f"# {tr('그림 설명', 'Figure captions')}", common]
    for plate, cap in zip(items, captions(), strict=True):
        entries.extend([f"## {plate.file.split('_')[0]}  {plate.title}", cap])
    (folder / "captions.md").write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    if not KO:
        # Each snippet stands alone. Numbering and cross-references are left to the journal class.
        for stacked in (False, True):
            env = "figure" if stacked else "figure*"
            where = "single_column" if stacked else "vector"
            lines = [
                "% Requires graphicx. Paths are relative to the English figure directory.",
                "% Choose a figure environment and copy its matching PDF into your manuscript.",
            ]
            for plate, cap in zip(items, captions(), strict=True):
                s = cap.replace("−", "$-$")
                lines.extend(
                    [
                        "",
                        r"\begin{" + env + "}[t]",
                        r"  \centering",
                        r"  \includegraphics[width=\linewidth]{" + where + "/" + plate.file + ".pdf}",
                        r"  \caption{"
                        + s
                        + r" Points and bands indicate means and $\pm 1$ SE over five runs per speed. Twelve of the 15 runs contributed to acoustic model training.}",
                        r"  \label{fig:go2-" + plate.file.replace("_", "-") + "}",
                        r"\end{" + env + "}",
                    ]
                )
            (folder / (where + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def slide_line(slide, content, top, height, size, bold=False):
    shape = slide.shapes.add_textbox(Inches(0.16), Inches(top), Inches(40 / 3 - 0.32), Inches(height))
    frame = shape.text_frame
    frame.margin_top = frame.margin_bottom = frame.margin_left = frame.margin_right = 0
    frame.word_wrap = False
    frame.auto_size = None
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = content
    run.font.name = "Malgun Gothic" if KO else "Arial"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string("1D242B" if bold else "44525D")


def power_point(folder, items):
    deck = Presentation()
    deck.slide_width = Inches(40 / 3)
    deck.slide_height = Inches(7.5)
    deck.core_properties.title = tr("Go2 보행 소음과 착지 물리량", "Go2 sound level and landing mechanics")
    for plate, cap in zip(items, captions(), strict=True):
        s = deck.slides.add_slide(deck.slide_layouts[6])
        slide_line(s, plate.title, 0.055, 0.63, 24, True)
        w = 12.90
        s.shapes.add_picture(
            str(folder / (plate.file + ".png")), Inches((40 / 3 - w) / 2), Inches(0.74), width=Inches(w)
        )
        slide_line(
            s,
            tr(
                "속도 구간별 5회 평균 ± 표준오차     ·     일반 보행 15회 중 12회는 소음 모델 훈련에 사용",
                "Mean ± 1 SE across five runs per speed band. The acoustic model was trained on 12 of the 15 runs.",
            ),
            6.98,
            0.32,
            13,
        )
        s.notes_slide.notes_text_frame.text = cap + "\n\n" + methods()
    deck.save(folder / "speed_physics_paper.pptx")


def save_set(tmp, proof=None):
    global KO
    bands = validated_bands()
    k, cff = setup_font(tmp)
    for KO in (False, True):
        design(k, cff)
        items = plates()
        folder = DEST if KO else DEST / "english"
        if proof:
            folder = Path(proof) / ("ko" if KO else "en")
        folder.mkdir(parents=True, exist_ok=True)
        for stacked in (False, True):
            vector = folder / ("single_column" if stacked else "vector")
            vector.mkdir(exist_ok=True)
            idx = "single_column.pdf" if stacked else "speed_physics_paper.pdf"
            with PdfPages(folder / idx, metadata={"Title": "Go2 | Sound level and landing mechanics"}) as pages:
                for plate in items:
                    fig = draw(plate, bands, stacked)
                    fig.canvas.draw()
                    for obj in [
                        *fig.texts,
                        *fig.legends,
                        *[
                            txt
                            for ax in fig.axes
                            for txt in (ax.yaxis.label, ax.xaxis.label)
                            if txt.get_visible()
                        ],
                    ]:
                        bounds = obj.get_window_extent(fig.canvas.get_renderer())
                        if not (
                            bounds.x0 >= 0
                            and bounds.y0 >= 0
                            and bounds.x1 <= fig.bbox.width
                            and bounds.y1 <= fig.bbox.height
                        ):
                            raise ValueError((plate.file, "out of bounds", bounds))
                    if not proof:
                        fig.savefig(vector / (plate.file + ".pdf"))
                        fig.savefig(vector / (plate.file + ".svg"))
                        if not stacked:
                            fig.savefig(folder / (plate.file + ".png"), dpi=600)
                    pages.savefig(fig)
                    plt.close(fig)
        if not proof:
            power_point(folder, items)
            write_captions(folder, items)
    if not proof:
        (DEST / "data").mkdir(exist_ok=True)
        for name in ("bands.csv", "runs.csv", "correlations.csv"):
            if (DEST / "data" / name).resolve() != (DATA / name).resolve():
                shutil.copyfile(DATA / name, DEST / "data" / name)
        with ZipFile(HERE / "go2_speed_physics_paper.zip", "w", compression=ZIP_DEFLATED) as arch:
            arch.write(__file__, Path(__file__).name)
            for file in sorted(DEST.rglob("*")):
                if file.is_file():
                    arch.write(file, file.relative_to(HERE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, help="Render only the two PDF layouts in each language.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        save_set(tmp, args.proof)
