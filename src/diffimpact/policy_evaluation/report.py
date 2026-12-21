"""Korean report generated exclusively from the evaluation artifacts."""

import json
import pandas as pd
from common import SECTIONS, SEED
from evaluate import METRICS


def fmt(x):
    return "N/A" if pd.isna(x) else f"{x:.2f}"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(str(v) for v in r) + " |" for r in rows],
        ]
    )


def report(out):
    comparison = out / "comparison"
    ds = pd.read_csv(out / "dataset/dataset_split.csv")
    excl = pd.read_csv(out / "dataset/excluded_recordings.csv")
    cfg = json.loads((out / "training/training_config.json").read_text())
    gaps = pd.read_csv(comparison / "generalization_gap.csv").set_index("metric")
    perf = pd.read_csv(comparison / "performance_comparison.csv").set_index(["policy", "metric"])
    cond = pd.read_csv(comparison / "matched_condition_metrics.csv").query("aggregation=='pooled_pairs'")
    shift = pd.read_csv(out / SECTIONS["Controller"] / "distribution_shift.csv")
    mac = {}
    events = {}
    rec = {}
    motions = {}
    resid = {}
    for pol, sub in SECTIONS.items():
        d = out / sub
        mac[pol] = pd.read_csv(d / "overall_metrics.csv").set_index("aggregation")
        rec[pol] = pd.read_csv(d / "recording_metrics.csv")
        events[pol] = pd.read_csv(d / "event_predictions.csv")
        motions[pol] = pd.read_csv(d / "motion_metrics.csv").query("aggregation=='pooled_pairs'")
        resid[pol] = pd.read_csv(d / "residual_bins.csv")
    rl = mac["RL"].loc["pooled_pairs"]
    ctrl = mac["Controller"].loc["pooled_pairs"]
    groups = (
        ds.groupby(["split", "motion"])
        .agg(
            recordings=("recording_id", "size"), pairs=("n_pairs", "sum"), seconds=("duration_s", "sum")
        )
        .reset_index()
    )
    lines = [
        "# DiffImpact 착지 소음 예측 평가",
        "",
        "## 1. 연구 목적",
        "",
        "model_34997 Baseline 보행을 학습한 물리 기반 모델의 녹화 간 재현성과 Unitree 기본 컨트롤러로의 전이를 평가했다. "
        "각 표본은 대각 두 발 중 첫 착지 후 80 ms 동안 측정한 A-가중 소음 레벨이다.",
        "",
        "[A. 입력 분포](comparison/figures/A_input_distribution_shift.png) · [B. 예측 산점도](comparison/figures/B_cross_policy_prediction.png) · "
        "[C. 대표 시계열](comparison/figures/C_representative_timeseries.png) · [D. 성능 비교](comparison/figures/D_quantitative_performance.png) · "
        "[E. 동작별 비교](comparison/figures/E_motion_generalization.png)",
        "",
        "## 2. 데이터 구성",
        "",
        table(
            ["분할", "녹화 동작", "녹화 수", "착지 쌍", "원본 녹화 시간 합(s)"],
            [
                [r.split, r.motion, r.recordings, r.pairs, f"{r.seconds:.1f}"]
                for r in groups.itertuples()
            ],
        ),
        "",
        "11/18·11/20·11/26의 Baseline 원본 30개에 11/27의 baseline 명시 녹화 1개를 포함했다. "
        "11/18 원본은 1026의 선행 커밋 e26423f에서 복원했다. 1104의 train/test 폴더는 원래 파일 위치이며 여기서는 둘 다 Controller 외부 평가다. "
        "동기화 품질 등 이전 실험의 평가 성적을 기준으로 삭제하지 않았다. 녹화별 명령 벡터·관측 속도·시간·분포는 [dataset_summary.csv](dataset/dataset_summary.csv)에 있다.",
        "",
        table(["제외 사유", "파일 수"], [[k, v] for k, v in excl.reason.value_counts().items()]),
        "",
        "시뮬레이션 사본은 필요할 때 시각별 명령을 읽는 보조 자료다. 실측 착지·오디오 표본으로 세지 않았다. "
        "예전 실기 녹화에는 직접 측정된 몸통 속도가 없다. 공통 속도 비교에는 양쪽 모두 같은 다리 관절·IMU 추정기를 적용했다. "
        "Controller가 기록한 SportModeState의 수평 속도는 별도 열에 두었다. 원본 녹화 시간은 준비·정지 구간을 포함한다.",
        "",
        "## 3. 데이터 분할",
        "",
        f"고정 시드 {SEED}. 녹화 동작별로 약 20%를 배분하고, 각 동작에서 명령 속도·회전 명령 순으로 나눈 블록에서 무작위 선택했다. "
        "한 녹화의 모든 쌍은 하나의 분할에만 속한다. 파일·PCM·관절 해시와 잘린 사본의 내용 지문을 대조했다. "
        "측정값·오차·모델 예측을 분할에 쓰지 않았다. 명령 로그가 양·음 방향을 모두 포함하는 녹화는 대표 벡터만 보고 정지로 분류하지 않았다. "
        "조기 종료와 모델 선택 없이 고정 스텝을 사용해 별도의 내부 검증을 요구하지 않았다.",
        "",
        "## 4. 물리 기반 모델과 학습",
        "",
        "- 참조 구현은 origin/1026의 58ca928이다. 로컬 1026의 이전 kin_grf 학습 결과나 기존 v1126 체크포인트를 초기값으로 쓰지 않았다.",
        "- 실측 LowState를 200 Hz에서 최근 표본 유지로 샘플링한다. 발별 힘 5백분위에 히스테리시스(+10/+4, 상승 +2)를 적용하고 유각 ≥60 ms, 입각 ≥40 ms를 확인한다. "
        "첫 착지에서 80 ms 이내에 모인 정확히 두 발이 FR+RL 또는 FL+RR인 경우만 사용한다. 전체 상태·PCM 창이 존재해야 한다. "
        "양쪽 모두 재접촉 병합 0 ms, 추가 오디오 지연 0 ms를 사용한다. 발별 공중 기준은 같은 고정 추출 규칙의 녹화 내 통계다.",
        "- 첫 착지 기준 −20~+80 ms, 오디오 48 kHz. 특징은 직전 10 ms의 발 속도, 발 위치, 명령, 반대 대각 지지발로 추정한 몸통 수직 속도, 로그 접촉 충격량, 두 번째 발 표시다. "
        "발 ID와 실제 상대 시간으로 두 충격을 합성한다. 현재 phys 모드의 진폭·펄스 폭에 직접 들어가는 연속 특징은 발과 몸통 수직 속도다.",
        "- 하강 속도 v=max(−(발 vz+몸통 vz),0.001 m/s). 발별 진폭은 충격 진폭과 바닥 진폭의 제곱합 제곱근, 접촉 시간은 τ₀(v/vref)^−0.2이며 충격 진폭의 속도 지수는 1이다. "
        "정규화된 sin^1.5 접촉 펄스에 64개 다리 진동 모드 및 실내 잔향 응답을 합성한다. 확률적 충격 항은 꺼져 있고 고정 배경 잡음은 포함한다.",
        f'- 시드 0·1·2마다 free 식별 {cfg["steps_free"]}회와 물리 특징 학습 {cfg["steps_feat"]}회를 실행했다. 다중 해상도 로그 주파수대역의 Itakura–Saito 발산과 잔향 꼬리 규제를 사용했다. '
        "기존 Adam·OneCycleLR·배치 48 및 두 단계 초기화를 유지했다. 학습 녹화만으로 특징 평균·표준편차와 A80 평균 편향 보정을 구했다.",
        f'- 배경 PSD의 저역은 학습 녹화의 착지 전 PCM, 고역은 같은 학습 녹화 내부 정지/모터 유지 구간 {sum(cfg["stationary_training_blocks"].values())}개에서 구했다. '
        "기존의 별도 배경 녹화를 가져오는 경로만 바꿔 test 데이터 유입을 막았다. 시드당 고정 난수 8회에서 원 구현의 평균 dB를 구하고 시드 간에는 선형 파워 평균을 사용했다. "
        "UMIK-1 교정 파일 7208479.txt를 근거로 원 구현이 사용한 잠정 +118.0 dB를 실측·예측에 공통 적용했다. "
        "평가 시 입력은 클리핑하지 않았다. [시드별 학습 보정값](training/seed_calibration.csv) · [학습 곡선](training/training_curve.png)",
        "",
        "## 5. 평가 지표",
        "",
        "오차는 예측 dBA − 실측 dBA다. 양의 편향은 과대 예측이다. 절대오차 분위수는 쌍 단위, coverage는 임계값 이하의 백분율이다. "
        "pooled는 모든 쌍을 합산하고 macro는 각 녹화의 지표에 같은 가중치를 준다. 상수 벡터 또는 표본 부족 시 상관은 NaN이며 사유를 CSV에 기재했다. "
        "95% 구간은 각 그룹 안에서 녹화를 복원추출한 1,000회 percentile cluster bootstrap이다. 보류 RL 녹화가 6개여서 구간은 탐색적으로 해석해야 한다.",
        "",
        table(
            ["지표", "RL pooled", "Controller pooled", "RL 녹화 macro", "Controller 녹화 macro"],
            [
                [
                    k,
                    fmt(rl[k]),
                    fmt(ctrl[k]),
                    fmt(mac["RL"].loc["recording_macro", k]),
                    fmt(mac["Controller"].loc["recording_macro", k]),
                ]
                for k in METRICS
            ],
        ),
    ]
    for sec, pol in enumerate(SECTIONS, 6):
        v = mac[pol].loc["pooled_pairs"]
        by = rec[pol].sort_values("rmse_db")
        first, last = by.iloc[0], by.iloc[-1]
        lines += [
            "",
            f"## {sec}. " + ("동일 정책 보류 녹화" if pol == "RL" else "기본 컨트롤러 전이"),
            "",
            f"{int(v.n_recordings)}개 녹화, {int(v.n_pairs)}개 착지 쌍. MAE {v.mae_db:.2f} dB, RMSE {v.rmse_db:.2f} dB, "
            f"R² {v.r2:.3f}, bias {v.bias_db:+.2f} dB. ±1 dB 이내 {v.within_1db_pct:.1f}%, ±2 dB 이내 {v.within_2db_pct:.1f}%.",
            f"녹화별 RMSE 범위는 {first.rmse_db:.2f} ({first.recording_id}) ~ {last.rmse_db:.2f} dB ({last.recording_id})다.",
            "",
            table(
                ["녹화 동작", "쌍", "MAE (dB)", "RMSE (dB)", "Pearson r", "Spearman ρ"],
                [
                    [
                        r.motion,
                        r.n_pairs,
                        fmt(r.mae_db),
                        fmt(r.rmse_db),
                        fmt(r.pearson_r),
                        fmt(r.spearman_rho),
                    ]
                    for r in motions[pol].itertuples()
                ],
            ),
            "",
            f"[녹화별 지표]({SECTIONS[pol]}/recording_metrics.csv) · [다리 기구학 추정 속도별]({SECTIONS[pol]}/velocity_metrics.csv) · "
            f"[명령 속도별]({SECTIONS[pol]}/command_velocity_metrics.csv) · [산점도]({SECTIONS[pol]}/figures/02_scatter.png)",
        ]
        interval = perf.loc[(pol, "mae_db")]
        lines.extend(
            [
                "",
                f"녹화 단위 bootstrap에서 pooled MAE의 95% 구간은 [{interval.low95:.2f}, {interval.high95:.2f}] dB다.",
            ]
        )
        velocities = pd.read_csv(out / SECTIONS[pol] / "velocity_metrics.csv")
        interpretable = velocities.query(
            "aggregation == 'pooled_pairs' and n_recordings >= 2 and n_pairs >= 10"
        )
        if len(interpretable) >= 2:
            worst = interpretable.loc[interpretable.mae_db.idxmax()]
            best = interpretable.loc[interpretable.mae_db.idxmin()]
            lines.extend(
                [
                    "",
                    f"녹화 2개 이상·착지 10쌍 이상이 있는 추정 속도 구간 중 "
                    f"가장 큰 MAE는 {worst.actual_speed_bin_mps} m/s에서 {worst.mae_db:.2f} dB "
                    f"(n={int(worst.n_pairs)}), 가장 작은 MAE는 {best.actual_speed_bin_mps} m/s에서 "
                    f"{best.mae_db:.2f} dB (n={int(best.n_pairs)})였다. 전체 구간은 CSV에 포함했다.",
                ]
            )
        bins = resid[pol]
        bins = bins[bins["count"] >= 5]
        if len(bins):
            lo = bins.loc[bins["mean"].idxmin()]
            hi = bins.loc[bins["mean"].idxmax()]
            lines += [
                "",
                f"표본 5개 이상인 예측 레벨 2 dB 구간에서 가장 낮은 평균 잔차는 [{lo.predicted_bin_dba:.0f}, {lo.predicted_bin_dba+2:.0f}) dBA의 "
                f"{lo['mean']:+.2f} dB, 가장 높은 평균 잔차는 [{hi.predicted_bin_dba:.0f}, {hi.predicted_bin_dba+2:.0f}) dBA의 {hi['mean']:+.2f} dB다.",
            ]
    show = ["touchdown_speed_mps", "relative_timing_ms", "actual_speed_mps", "measured_dba"]
    shift_rows = []
    for f in show:
        h = shift[shift.feature == f].set_index("policy")
        a, b = h.loc["RL"], h.loc["Controller"]
        shift_rows.append(
            [f, a.unit, fmt(a["mean"]), fmt(b["mean"]), fmt(a.wasserstein), fmt(a.overlap)]
        )
    shared_speeds = {
        pol: sorted(set(g.loc[g.motion == "Forward", "recording_command_speed"].round(2)))
        for pol, g in events.items()
    }
    support_rows = pd.read_csv(comparison / "feature_support_metrics.csv").query("range=='full_range'")
    lines += [
        "",
        "## 8. 분포 변화",
        "",
        table(
            ["변수", "단위", "보류 RL 평균", "Controller 평균", "Wasserstein", "분포 중첩"], shift_rows
        ),
        "",
        "Wasserstein 거리는 변수와 같은 단위다. 중첩은 양쪽 전체 범위의 공통 30개 등간격 빈에서 상대도수의 작은 값을 더한 값(0~1)이다. "
        "범주형은 범주별 횟수·상대도수와 중첩을 제공한다. 녹화 동작 구성 자체도 다르다. "
        "Controller는 직진만 포함하므로 횡·회전에 대한 외부 일반화는 측정할 수 없다.",
        "[전체 특징 분포](section2_rl_to_controller/distribution_shift.csv) · [RL 학습 분포 기준 비교](section2_rl_to_controller/rl_train_reference_distribution_shift.csv)",
        "",
        "학습 녹화에서 관측한 앞·뒤 발의 유효 착지 속도와 상대 착지 시간의 최솟값·최댓값을 각 축의 기준으로 삼았다. "
        "세 값 중 하나라도 범위를 벗어나면 outside로 분류했다. 각 축 안에 있어도 새로운 변수 조합은 가능하다.",
        "",
        table(
            ["정책", "학습 범위", "쌍", "녹화 수", "MAE (dB)"],
            [
                [r.policy, r.support, r.n_pairs, r.n_recordings, fmt(r.mae_db)]
                for r in support_rows.itertuples()
            ],
        ),
        "",
        "## 9. 일반화 격차",
        "",
        table(
            ["지표", "RL", "Controller", "성능 저하량 Δ", "95% 구간"],
            [
                [k, fmt(r.rl), fmt(r.controller), f"{r.gap:+.2f}", f"[{r.low95:+.2f}, {r.high95:+.2f}]"]
                for k, r in gaps.iterrows()
            ],
        ),
        "",
        "오차 지표는 Controller − RL, 상관 및 R²는 RL − Controller다. 양수는 저하를 뜻한다.",
        "",
        table(
            ["조건", "정책", "쌍", "녹화", "MAE (dB)", "RMSE (dB)", "Spearman ρ"],
            [
                [
                    r.condition + " / " + r.motion,
                    r.policy,
                    r.n_pairs,
                    r.n_recordings,
                    fmt(r.mae_db),
                    fmt(r.rmse_db),
                    fmt(r.spearman_rho),
                ]
                for r in cond.itertuples()
            ],
        ),
        "",
        "유사 속도 비교는 공통 녹화 동작에서 이동 명령이 유효한 착지를 선택하고 평면 몸체 추정 속도 차이 ≤0.025 m/s인 가장 가까운 쌍부터 중복 없이 매칭했다. "
        "선택에 음향값을 쓰지 않았다. 동일 명령 속도는 직진 녹화의 대표 명령을 소수 둘째 자리로 비교했다. "
        f"직진 녹화의 대표 명령 속도는 RL {shared_speeds['RL']}, Controller {shared_speeds['Controller']} m/s였다. "
        "매칭된 표본은 두 집단의 실제 속도가 겹친 영역에 해당한다.",
        "",
        "## 10. 논의",
        "",
        f"보류 RL 쌍의 평균 절대오차는 {rl.mae_db:.2f} dB이고, 같은 모델을 Controller에 적용하면 {ctrl.mae_db:.2f} dB다. "
        f"전체 쌍 순위 상관은 RL {rl.spearman_rho:.2f}, Controller {ctrl.spearman_rho:.2f}다. 녹화별 순위 상관의 단순 평균은 "
        f"각각 {mac['RL'].loc['recording_macro','spearman_rho']:.2f}, {mac['Controller'].loc['recording_macro','spearman_rho']:.2f}다. "
        "두 통계는 서로 다른 질문에 답한다. 녹화 사이 평균 레벨 차이가 pooled 순위에 영향을 줄 수 있다.",
    ]
    mae_gap = gaps.loc["mae_db"]
    rank_gap = gaps.loc["spearman_rho"]
    lines += [
        "",
        f"MAE 변화는 {mae_gap.gap:+.2f} dB (95% 구간 {mae_gap.low95:+.2f}~{mae_gap.high95:+.2f})였다. "
        f"Controller에서 평균 부호 오차는 {ctrl.bias_db:+.2f} dB다.",
    ]
    if ctrl.r2 < 0:
        lines.append(
            "Controller의 R²가 음수다. 이 테스트 세트에서는 모든 착지에 실측 그룹 평균 하나를 부여했을 때보다 모델의 제곱오차가 컸다."
        )
    if rank_gap.low95 <= 0 <= rank_gap.high95:
        lines.append(
            f"전체 순위 상관 차이의 95% 구간은 {rank_gap.low95:+.2f}~{rank_gap.high95:+.2f}다. "
            "정책 간 상관 차이의 방향은 이번 녹화 표본에서 확정하기 어렵다."
        )
    worst = motions["RL"].query("n_pairs>0").sort_values("mae_db").iloc[-1]
    lines.append(
        f"보류 RL에서 MAE가 가장 큰 동작은 {worst.motion}이었다 "
        f"({int(worst.n_recordings)}개 녹화, {int(worst.n_pairs)}쌍, MAE {worst.mae_db:.2f} dB, Spearman {worst.spearman_rho:.2f})."
    )
    for pol, g in events.items():
        s = g.groupby("recording_id")[["impact_cost_db", "measured_dba"]].apply(
            lambda h: h.impact_cost_db.corr(h.measured_dba, method="spearman")
        )
        lines.append(
            f"{pol}에서 배경 제외 impact-only 비용과 실측 총 소음의 녹화 내 Spearman 평균은 {s.mean():.2f} (유효 녹화 {s.count()}개)다."
        )
    mci = cond[cond.condition.str.startswith("matched_actual")].set_index("policy")
    if len(mci) == 2:
        lines += [
            "",
            f"속도를 맞춘 직진 표본의 MAE 차이는 {mci.loc['Controller','mae_db']-mci.loc['RL','mae_db']:+.2f} dB다. "
            f"같은 조건의 순위 상관은 RL {mci.loc['RL','spearman_rho']:.2f}, Controller {mci.loc['Controller','spearman_rho']:.2f}였다. "
            "이 비교로 속도 혼입의 일부를 줄일 수 있지만, 정책과 날짜·환경 효과를 분리할 수는 없다.",
        ]
    lines += [
        "",
        "## 11. 한계 및 다음 검증",
        "",
        "측정된 것은 두 데이터 묶음의 차이다. 수집일·마이크 장착/게인·지면·실내 잔향·몸체 속도 추정 오차·정책별 발 힘 파형은 가능한 설명이지만 인과 효과를 분리하지 않았다. "
        "기존 +118 dB SPL 변환은 잠정값(프로젝트 추정 ±1~3 dB)이고, 시간 정렬은 PC 수신 시계 기반이다. "
        "RL의 수평 속도는 독립 외부 속도계가 아닌 지지발 기구학 추정이다. Controller의 기존 QA 검토 녹화도 포함되어 있어 검출/동기화 영향이 남는다. "
        "31·29는 녹화 수이며 수천 착지가 독립 실험 수를 뜻하지 않는다.",
        "RL 보상으로 쓸 때 전체 dBA 오차가 작더라도 한 녹화 안에서 조용한 착지 순서를 구별하는지는 별도 문제다. "
        "직접 사용되는 하강 속도·발 ID·상대 타이밍의 범위 밖에서는 외삽이며, 마찰·표면 재질·다른 충격원은 직접 입력이 아니다. "
        "동일 지면·마이크 설정에서 정책 순서를 교차시켜 여러 날 반복하고, 같은 속도에서 직진·후진·횡이동·회전을 양쪽 모두 수집할 필요가 있다. "
        "외부 속도 기준과 음압 교정기, 동기화 펄스를 함께 기록하고, 완전히 새로운 RL 정책/환경의 테스트 및 단순 경험 모델과의 대조 실험으로 물리 구조의 기여를 검증하는 것이 다음 단계다.",
    ]
    (out / "evaluation_report.md").write_text("\n".join(lines) + "\n")
