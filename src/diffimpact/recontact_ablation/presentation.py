"""Render the prespecified representative trace and the paired experiment report."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from contacts import read_force

BLUE = "#2167ab"
ORANGE = "#d55e00"
INK = "#203047"
GREEN = "#177760"


def save(fig, dest):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(dest.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def make_figures(out, figure_data, example, rules, summary):
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    row, curves, feet = figure_data
    _, _, t, f = read_force(row)
    origin = example["pair_onset_s"]
    view = (t >= origin - 0.021) & (t <= origin + 0.081)
    foot = example["foot"]
    li = example["leg"]
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(9, 5.7), layout="constrained", sharex=True)
    upper.step(
        (t[view] - origin) * 1000, f[view, li], where="post", color=INK, lw=1.7, label=f"{foot} foot sensor"
    )
    for name, linestyle in (("on", "--"), ("off", ":")):
        upper.axhline(
            rules[name][foot], ls=linestyle, lw=1, color="#888888", label=f"{name.title()} threshold"
        )
    upper.set_ylabel("Foot force (sensor units)")
    upper.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    x = np.arange(100) - 19.5
    lower.plot(x, curves["measured"], color=INK, label="Measured", lw=1.4)
    lower.plot(x, curves["a"], color=BLUE, label="A · original", lw=1.5)
    lower.plot(x, curves["b"], color=ORANGE, label="B · with recontact", ls="--", lw=1.6)
    lower.set(
        xlabel="Time from first touchdown of pair (ms)",
        ylabel="A-weighted level\n(1 ms bins, dBA)",
        xlim=(-20, 80),
    )
    lower.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    markers = [(example["first_contact_ms"], f"{foot} first contact", GREEN, "--")]
    if example["status"] == "confirmed":
        markers.extend(
            [
                ((example["release_s"] - origin) * 1000, "Release", "#926000", ":"),
                (example["pair_offset_ms"], "Recontact", "#902f67", "-."),
            ]
        )
    for ax in (upper, lower):
        ax.grid(axis="y", alpha=0.17)
        for when, label, color, style in markers:
            ax.axvline(when, ls=style, c=color, lw=1.3)
    fig.legend(
        [Line2D([], [], c=c, ls=ls) for _, _, c, ls in markers],
        [lab for _, lab, _, _ in markers],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        f"{row.policy}  ·  {row.recording_id}  ·  pair {example['pair_index']}  ·  {foot}", fontsize=13
    )
    save(fig, out / "figures" / "01_recontact_timeline")

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.1), layout="constrained", sharey=True)
    locations = [
        ("RL", "no_confirmed"),
        ("RL", "confirmed"),
        ("Controller", "no_confirmed"),
        ("Controller", "confirmed"),
    ]
    subset = summary[summary.window == "full"]
    labels = []
    for ax, metric, title in zip(
        axes, ("mae_db", "bias_db"), ("Mean absolute error (dB)", "Mean signed error (dB)")
    ):
        ax.axvline(0, c="#a5adb8", lw=0.8)
        for j, (pol, st) in enumerate(locations):
            r = subset[(subset.policy == pol) & (subset.subset == st) & (subset.metric == metric)].iloc[0]
            if ax is axes[0]:
                tag = "Confirmed" if st == "confirmed" else "No confirmed"
                labels.append(f"{pol} · {tag} (n={r.n_pairs})")
            if r.n_pairs:
                ax.plot([r.a, r.b], [j - 0.10, j + 0.10], c="#a0a7b0", lw=1)
                ax.scatter(r.a, j - 0.10, c=BLUE, marker="o", s=40, zorder=3)
                ax.scatter(r.b, j + 0.10, c=ORANGE, marker="s", s=38, zorder=3)
            else:
                ax.text(
                    0.04, j, "No pairs", transform=ax.get_yaxis_transform(), va="center", color="#697586"
                )
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.19)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks(range(4))
        ax.margins(x=0.14)
    axes[0].set_yticklabels(labels)
    fig.legend(
        [Line2D([], [], marker=m, color=c, ls="") for m, c in (("o", BLUE), ("s", ORANGE))],
        ["A · original", "B · with recontact"],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.suptitle("Paired prediction errors over 0–80 ms")
    save(fig, out / "figures" / "02_paired_errors")


def write_report(out, baseline, contacts, counts, frame, summary, example, loud):
    def fmt(v, d=4):
        return f"{v:.{d}f}" if np.isfinite(v) else "산출 불가"

    def val(policy, subset, window, metric):
        return summary[
            (summary.policy == policy)
            & (summary.subset == subset)
            & (summary.window == window)
            & (summary.metric == metric)
        ].iloc[0]

    def ci(r):
        return f"[{fmt(r.low95)}, {fmt(r.high95)}]" if np.isfinite(r.low95) else "산출 불가"

    def metric_table(cases):
        lines = [
            "| 정책 | 조건 | 구간 | 착지 쌍 / 녹화 | 지표 | A | B | B−A (95% 구간) |",
            "|---|---|---|---:|---|---:|---:|---|",
        ]
        for policy, subset, window, metric in cases:
            r = val(policy, subset, window, metric)
            interval = f"{fmt(r.delta)} {ci(r)}" if np.isfinite(r.delta) else "산출 불가"
            lines.append(
                f"| {policy} | {subset} | {window} | {r.n_pairs} / {r.n_recordings} | {metric} | {fmt(r.a)} | {fmt(r.b)} | {interval} |"
            )
        return lines

    c = contacts[contacts.status == "confirmed"]
    lines = [
        "# DiffImpact 착지 후 재접촉 실험",
        "",
        "## 1. 비교 방법과 기준선",
        "",
        "A는 고정된 기존 세 시드 앙상블이다. B는 같은 발의 재접촉이 센서로 확인된 경우에만 같은 물리식의 충격 파형을 원래 파형에 더했다. "
        "발 ID·발별 지연·접촉 직전 10 ms의 수직 속도·기존 정규화 및 공간 응답을 사용했다. 동일한 배경 잡음 실현값 8개를 공유했다. "
        "시드 안에서는 실현별 dB 평균, 시드 간에는 선형 에너지 평균을 사용했다. 측정과 두 예측에 동일한 잠정 +118 dB를 적용했다.",
        "",
        f"기존 RL 143쌍·Controller 2,107쌍 모두 일대일로 대조했다. 기준 A의 최대 절대 차이는 {baseline.max_abs_difference_db.max():.3g} dB였다. "
        "재접촉을 추가하지 않은 모든 이벤트의 A/B는 세 구간의 총 소음과 충격 비용 모두 수치적으로 동일했다.",
        "",
        "## 2. 센서에서 구분할 수 있었던 재접촉",
        "",
        "원본 LowState 장치 tick 중복을 제거하고 같은 발에서 하중–해제–재하중을 확인했다. 학습 녹화 25개에서만 발별 무부하 수준과 샘플 간격을 정했다. "
        "해제는 최소 4개 표본·6 ms, 하중은 최소 3개 표본·4 ms를 요구했다. 8 ms 초과 수신 공백, 최초 하중 불명확, 짧거나 중단된 전이는 별도 표시했다. "
        "오디오는 판정에 사용하지 않았다. 센서 판정은 접촉의 간접 증거이며 영상 정답과 대조한 검출률은 제공할 수 없다.",
        "",
        "| 정책 | 평가 쌍 | 확인 쌍 / 재접촉 수 | 확인된 녹화 | 불명확 표시 쌍 | 기존 기준점 앞 짧은 접촉 의심 쌍 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pol, g in frame.groupby("policy"):
        h = g[g.recontact_count > 0]
        lines.append(
            f"| {pol} | {len(g)} | {len(h)} / {g.recontact_count.sum()} | {h.recording_id.nunique()} | {g.sensor_ambiguous.sum()} | {g.possible_late_anchor.sum()} |"
        )
    lines += [
        "",
        "‘미확인’은 센서 조건을 만족한 추가 충격이 없었다는 뜻이다. 불명확 사례를 주 비교에서 삭제하지 않았다. "
        "기준점 앞의 짧은 하중 의심은 별도 표시이며 이로 인해 기존 창을 옮기거나 B에 과거 충격을 추가하지 않았다.",
    ]
    if len(c):
        lines += [
            "",
            f"같은 발의 원래 착지부터 재접촉까지 지연은 {c.delay_same_foot_ms.min():.2f}~{c.delay_same_foot_ms.max():.2f} ms "
            f"(중앙값 {c.delay_same_foot_ms.median():.2f} ms)였고, 해제 시작부터 재하중까지는 {c.release_to_reload_ms.min():.2f}~{c.release_to_reload_ms.max():.2f} ms였다. "
            "기존 검출기는 최소 유각 60 ms와 최소 입각 40 ms를 요구한다. 짧은 해제는 독립된 두 번째 착지로 집계되기 어렵다.",
        ]
    lines += [
        "",
        f"원래 200 Hz 검출·그룹화를 35개 녹화에서 재생했다. 원래 착지가 세 개 이상인 그룹은 {counts.three_or_more.sum()}개였다. "
        "복원해 주 비교에 추가한 쌍은 0개다. 짧은 첫 접촉이 그룹화 전부터 탈락했을 가능성은 남는다.",
        "",
        f"대표 파형은 소음 오차를 보지 않고 확인된 Controller 이벤트의 같은 발 지연 중앙값에 가장 가까운 사례로 선정했다. "
        f"{example['recording_id']}, pair {example['pair_index']}, {example['foot']}. 그림의 소음은 전체 클립을 A-가중한 뒤 1 ms 단위 에너지를 표시한 것이다.",
        "",
        "[대표 센서·음향 파형](figures/01_recontact_timeline.png) · [재접촉 이벤트](data/recontact_events.csv) · [녹화별 검출 요약](metrics/sensor_summary.csv)",
        "",
        "## 3. 절대 소음과 후반 구간",
        "",
        "full은 0~80 ms, early는 0~25 ms, late는 25~80 ms다. 모든 시간 구간은 첫 대각 착지 기준이다. "
        "bias는 예측−실측, 음수는 과소예측이다. 동일한 전체 클립에 주파수 영역 A-가중을 적용하므로 구간 경계 근처에는 필터의 영향이 있을 수 있다.",
        "",
    ]
    lines += metric_table(
        [
            (p, "all", "full", k)
            for p in ("RL", "Controller")
            for k in ("mae_db", "rmse_db", "bias_db", "p95_abs_db")
        ]
        + [
            (p, "confirmed", w, k)
            for p in ("Controller", "RL")
            for w in ("early", "late", "full")
            for k in ("mae_db", "bias_db")
        ]
    )
    lines += [
        "",
        f"큰 착지음(loud)은 RL 학습 659쌍 실측값의 95백분위수 {loud:.3f} dBA 이상이다. "
        "조건별 평균 과소예측량은 max(실측−예측, 0), 평균 과대예측량은 max(예측−실측, 0)을 해당 조건 전체에서 평균했다.",
        "",
    ]
    lines += metric_table(
        [
            (p, s, "full", m)
            for p in ("RL", "Controller")
            for s, m in (
                ("loud", "mean_shortfall_db"),
                ("other_level", "mean_excess_db"),
                ("confirmed_loud", "bias_db"),
            )
        ]
    )
    lines += [
        "",
        "확인된 사례 전체의 후반 오차(예측−실측)를 아래에 제시한다. 대표 파형은 이 오차를 보기 전에 정한 규칙으로 선택했다.",
        "",
        "| 녹화 / pair | 실측 전체 dBA | A 후반 오차 dB | B 후반 오차 dB |",
        "|---|---:|---:|---:|",
    ]
    for e in frame[frame.recontact_count > 0].itertuples():
        lines.append(
            f"| {e.recording_id} / {e.pair_index} | {e.measured_full_dba:.2f} | {e.a_late_error_db:+.3f} | {e.b_late_error_db:+.3f} |"
        )
    lines += [
        "",
        "## 4. Acoustic Cost의 녹화 내 순위",
        "",
        "각 녹화의 Spearman ρ를 동일 가중 평균했다. within_record_rho는 배경 포함 총 소음 예측, impact_within_record_rho는 배경 제외 충격 비용과 실측 총 소음의 상관이다. "
        "개별 녹화에서 2쌍 미만이거나 값이 일정하면 상관을 계산할 수 없다.",
        "",
    ]
    lines += metric_table(
        [
            (p, s, "full", k)
            for p in ("RL", "Controller")
            for s in ("all", "confirmed")
            for k in ("within_record_rho", "impact_within_record_rho")
        ]
    )
    r = val("Controller", "confirmed", "late", "mae_db")
    h = val("Controller", "loud", "full", "mean_shortfall_db")
    rank = val("Controller", "all", "full", "impact_within_record_rho")
    lines += [
        "",
        "## 5. 판정과 적용 범위",
        "",
        f"- Controller에서 재접촉이 확인된 착지의 후반 MAE 변화는 {fmt(r.delta)} dB, 큰 착지음 전체의 평균 과소예측량 변화는 {fmt(h.delta)} dB였다. "
        "B−A가 음수이면 해당 오차가 줄었다. 확인된 사례 수와 구간을 함께 고려해야 한다.",
        f"- 후반 절대오차가 줄어든 확인 쌍은 {int((frame.query('recontact_count>0').b_late_error_db.abs()<frame.query('recontact_count>0').a_late_error_db.abs()).sum())}개다. "
        f"확인 쌍의 후반 MAE 차이 95% 구간은 {ci(r)} dB다. 전체 Controller의 MAE는 "
        f"{val('Controller','all','full','mae_db').a:.4f} → {val('Controller','all','full','mae_db').b:.4f} dB로 거의 변하지 않았다.",
        f"- Controller 전체의 충격 비용 순위 상관 변화는 {fmt(rank.delta,6)}였다. 희소한 확인 사례에서 정책 학습에 유의미한 순위 향상을 주장할 근거는 부족하다.",
        "- 기존 Controller 결과를 살펴본 뒤 제안한 가설이다. 센서로 관측된 착지 후 비용 추정에 한정된다. 착지 전 예측, 새 정책에서의 일반화, 실제 정책 소음 저감은 이 실험으로 검증하지 않았다.",
        "",
        "95% 구간은 해당 조건에 기여하는 녹화를 단위로 동시 복원추출한 1,000회 B−A 백분위 구간이다. "
        "단일 녹화의 녹화 단위 신뢰구간은 정의할 수 없다. 세 녹화 수준의 구간도 탐색적으로만 읽어야 한다. LowState tick 간격이 약 2 ms여도 발 센서가 매 tick 독립적으로 갱신됐다는 뜻은 아니다.  "
        "클러스터 수, 순위 계산 가능 녹화 수와 유효 반복 수를 CSV에 기록했다.",
        "",
        "[A/B 오차 비교 그림](figures/02_paired_errors.png) · [착지별 예측](data/event_predictions_ab.csv) · "
        "[지표와 신뢰구간](metrics/paired_metrics.csv) · [녹화별 지표](metrics/recording_metrics.csv)",
    ]
    (out / "evaluation_report_ko.md").write_text("\n".join(lines) + "\n")
