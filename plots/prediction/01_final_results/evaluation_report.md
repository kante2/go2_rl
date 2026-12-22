# DiffImpact Ver.8 | RL 보행만 학습한 모델의 정책 간 전이

**M0 대비 일부 개선을 확인했다. M9보다 확실히 좋아졌다는 주 판정 기준은 충족하지 못했다.** RL 내부 교차검증으로 선택한 M12는 Controller 2,107쌍에서 MAE 2.305 dB를 기록했다. M9와의 차이는 −0.093 dB이고 녹화 단위 95% 구간은 [−0.220, +0.036] dB다. 5 dB 초과 과소 예측은 149건에서 101건으로 감소했다. 같은 크기의 과대 예측은 33건에서 65건으로 증가했다.

**발표에서는 M0와 M12를 주 비교로 제시하고 M9를 함께 표시하는 것이 적절하다.** M12는 M0 대비 Controller MAE가 19.5% 낮고, 두 정책 간 MAE 격차가 26.2% 작다. 명령 1.0 m/s에서 M12의 MAE는 M0와 M9 모두보다 높다. 정책 변화에 따른 오차가 일부 줄었다고 말할 수 있다. 독립적인 새 정책 전반에 대한 일반화나 Noise Cost의 실제 제어 효과는 아직 검증되지 않았다.

[발표 자료 10쪽](../03_experiments/ver8_physics_constrained/presentation.pdf) · [성능 비교표](../03_experiments/ver8_physics_constrained/comparison_table.csv) · [착지별 예측](../03_experiments/ver8_physics_constrained/event_predictions.csv) · [녹화별 지표](../03_experiments/ver8_physics_constrained/recording_metrics.csv) · [실험 계획](../03_experiments/ver8_physics_constrained/protocol.json) · [재현 코드](../../../src/diffimpact/frozen_evaluation_v8/README.md)

![M12의 두 보행 영역별 실측과 예측](../03_experiments/ver8_physics_constrained/comparison/figures/B_cross_policy_prediction.png)

## 1. 무엇을 검증했는가

| 용도 | 녹화 수 | 착지 쌍 | 사용 범위 |
|---|---:|---:|---|
| RL 학습 | 24 | 639 | 내부 교차검증, 후보 결정, 최종 학습 |
| 보류 RL | 6 | 155 | 고정 후 평가 |
| Controller | 29 | 2,107 | 고정 후 평가, 전진 명령 0.2~1.0 m/s |

- 동일한 M12 가중치 세트를 양쪽 패널에 사용했다. Controller 측정값과 입력 통계는 학습, 정규화, 조기 종료, 후보 선정에 쓰지 않았다. M10 혼합 학습과 구분한다. 보류 RL·Controller 녹화가 학습 녹화와 겹치지 않고, 검증된 기존 평가 이벤트와 ID 및 실측 레벨이 같다. 기존 QPace 정책과 M0, M9 배포·실험 파일을 보존했다. 별도 QPace·QuietPaw 실측은 열지 않았다.
- Ver.7의 입력을 재사용했다. 첫 착지 이후 0~80 ms A 가중 총 레벨을 배경 포함으로 비교한다. 기존 배경 54.816 dBA와 잠정 환산값 +118 dB, 기존 검출과 시각 동기화의 한계를 계승한다. 입력은 두 발의 상태·명령, 대각선, 시차, 유효 질량, 기계적 일, 출력, 접선 속도, 뒷다리와 관절 추종 정보 등 33개다. 일부 입력은 착지 후 약 50 ms까지 관측해야 한다.
- Controller 결과를 과거 연구에서 여러 차례 살펴보고 이번 가설을 세웠다. 이번 학습에서 제외했더라도 독립적인 첫 평가로 해석할 수 없다. RL에는 직진, 측면, 회전이 포함되고 Controller는 직진이므로 정책 간 격차에는 동작 구성 차이도 포함된다.

## 2. 후보를 어떻게 선정했는가

고정 M0 위에 학습하는 네트워크의 내부 검증은 24개 녹화를 동작별 평균 착지 속도 순으로 정렬해 연속된 네 묶음에 배정했다. 녹화별로 한 번만 보류했다. 검증 쌍 수는 238, 170, 113, 118이다. M0가 이미 이 학습 녹화들을 경험했으므로 교차검증은 추가 네트워크 선택에 한정했다. M15의 구성 요소도 내부 검증 결과로 정했으므로 교차검증 점수를 최종 성능 추정치로 쓰지 않았다.

선정 점수는 녹화별 MAE 평균 + 최악 6개 녹화 MAE 평균의 25% + 녹화별 순위 오판율 평균 × 1 dB다. 낮을수록 좋다. 순위는 같은 녹화 내 실측이 다른 두 착지 중 더 시끄러운 쪽을 맞히는 문제로 정의했다. 예측 동점은 오판으로 셌다. 신규 M11~M15 중 M12가 1.666으로 가장 낮아 최종 주 비교 모델이 됐다. 비교군 M9는 1.704, MLP는 1.569였다. MLP는 후보군에 포함하지 않은 직접 예측 기준 모델이다.

| 모델 | 설계 | 해석 |
|---|---|---|
| M0 | 기존 3시드 DiffImpact | 고정 예측 |
| MLP | dBA 직접 예측 | 동일 신규 학습 파라미터 수 |
| M7 | M0에 양의 충격 에너지 추가 | 녹화 균등 평균 제곱오차 |
| M9 | M7에 Group DRO 적용 | 착지 속도·대각선·동작·초기 일의 12개 그룹 |
| M11 | M9에 녹화 내부 순위 손실 | 0.5와 2 중 0.5 선택 |
| M12 | M9의 추가 에너지를 운동에너지에 비례해 조절 | 주 비교 후보 |
| M13 | 그룹 집중 완화 또는 그룹 재정의 | 물리량 기반 그룹 선택 |
| M14 | 양방향 에너지 이득 | 충격 성분 이득을 ±6 dB로 제한 |
| M15 | 내부 검증으로 고른 구성 결합 | M12 운동에너지, M13 물리 그룹, M11 순위 가중치 0.5 |

모두 같은 세 시드 1026·1027·1028로 평가했다. 신규 네트워크는 33→24→24→1, SiLU, 학습 파라미터 1,441개다. 학습 녹화별 동일 가중치로 표준화하고 AdamW 전체 배치 300회, 학습률 0.003, 가중치 감쇠 0.01을 사용했다. 마지막 단계의 세 예측을 선형 에너지로 평균했다. MLP, M7, M9의 전체 평가 예측을 Ver.7과 대조했다.

M12는 운동에너지 근사량 K = ½ × 평균 유효 질량 × 유효 착지 속도²를 사용한다. M0 충격 에너지를 E₀, 배경을 B, 신경망 출력을 f, 학습 녹화 가중 평균을 mean으로 두면 다음과 같다.

```text
M9  추가 에너지 = mean(E₀) × softplus(f − 2)
M12 추가 에너지 = mean(E₀) × softplus(f − 2) × K / mean(K)
예측 레벨 = 118 + 10 log₁₀(B + E₀ + 추가 에너지)
```

운동에너지의 상대적 크기로 잔차의 크기를 정하는 가설이다. 실제 소리로 전환되는 비율을 측정하거나 입력에 대해 단조 증가하도록 강제하지 않았다. 양의 추가 에너지는 M0의 과대 예측을 내릴 수 없다. M14에서는 충격 에너지를 E₀ × 10^(0.6 tanh(f))로 계산했다.

M11 순위 손실은 한 녹화의 실측 비동점 쌍마다 softplus(−실측 차이 부호 × 예측 차이 / 1 dB)를 평균한 뒤 녹화별 균등 평균했다. M13은 평균 손실 50% 혼합, 개별 그룹 25% 상한, 초기 분포 방향으로 로그 가중치를 매회 2% 당기는 규제, 물리량 기준 그룹을 비교했다. 마지막 방식이 선택됐다. 착지 속도·유효 질량·두 발 합산 충격량·초기 절대 일 각각의 학습 삼분위로 구성했다. 네트워크에 새로운 측정 채널을 추가하지 않았다.

[교차검증 분할](../03_experiments/ver8_physics_constrained/splits.csv) · [교차검증 점수](../03_experiments/ver8_physics_constrained/cv_scores.csv) · [보류 예측](../03_experiments/ver8_physics_constrained/cv_events.csv) · [선정 기록](../03_experiments/ver8_physics_constrained/selection.json) · [그룹 가중치](../03_experiments/ver8_physics_constrained/training_groups.csv) · [학습 로그](../03_experiments/ver8_physics_constrained/training_log.csv) · [체크포인트 목록](../03_experiments/ver8_physics_constrained/weights.csv)

## 3. 동일 이벤트 성능 비교

첫 번째 MAE 열은 RL이다. 격차는 Controller MAE에서 RL MAE를 뺀 값이며 그 외 지표는 Controller 기준이다. 오차는 예측 − 실측이고 레벨 오차 단위는 dB다. ρ는 전체 Spearman 상관, 중심 ρ는 녹화별 평균을 실측과 예측에서 각각 뺀 다음 전체를 합쳐 구한 상관이다. 녹화별 ρ의 평균은 [상세표](../03_experiments/ver8_physics_constrained/summary.csv)의 macro_rho에 있다.

| 모델 | RL MAE | Controller MAE | 격차 | RMSE | Bias | R² | ρ | 중심 ρ | 과소 >5 | 과대 >5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0.924 | 2.865 | 1.940 | 3.809 | -2.501 | -0.603 | 0.361 | 0.242 | 17.70% | 0.24% |
| MLP | 0.778 | 2.595 | 1.817 | 3.091 | -1.803 | -0.055 | 0.593 | 0.528 | 8.40% | 1.04% |
| M7 | 0.877 | 2.553 | 1.676 | 3.191 | -1.617 | -0.125 | 0.493 | 0.269 | 10.06% | 1.66% |
| M9 | 0.878 | 2.398 | 1.520 | 2.953 | -1.437 | 0.037 | 0.535 | 0.352 | 7.07% | 1.57% |
| M11 | 0.866 | 2.402 | 1.536 | 2.971 | -1.365 | 0.025 | 0.529 | 0.314 | 6.83% | 2.42% |
| M12 | 0.873 | 2.305 | 1.432 | 2.846 | -1.053 | 0.105 | 0.557 | 0.426 | 4.79% | 3.08% |
| M13 | 0.812 | 2.544 | 1.732 | 3.248 | -1.790 | -0.165 | 0.498 | 0.268 | 12.15% | 0.90% |
| M14 | 0.940 | 2.792 | 1.851 | 3.280 | -1.872 | -0.189 | 0.576 | 0.471 | 9.82% | 1.33% |
| M15 | 0.886 | 2.259 | 1.373 | 2.842 | -0.950 | 0.108 | 0.537 | 0.374 | 5.08% | 3.56% |

![M9 대비 차이와 신뢰구간](../03_experiments/ver8_physics_constrained/figures/01_changes_vs_M9.png)

- **주 판정**은 M9 대비 Controller MAE 차이의 95% 구간 상한이 0보다 작고 RL MAE가 1 dB 이하인 경우다. M12는 29개 중 22개 녹화에서 M9보다 MAE가 작았지만 주 판정을 통과하지 못했다. M12의 RL MAE 차이는 −0.005 [−0.053, +0.045] dB다. M9 대비 정책 간 격차 차이도 −0.088 [−0.222, +0.045] dB였다.
- **M0 대비 M12**의 Controller MAE 차이는 −0.560 [−0.956, −0.225] dB, 격차 차이는 −0.508 [−0.916, −0.149] dB다. 큰 과소 예측은 373건에서 101건으로 줄었다. 보류 RL의 MAE도 0.924에서 0.873 dB로 낮아졌다.
- **M15**의 Controller MAE는 가장 작았다. M9 대비 −0.139 dB, 개별 95% 구간 [−0.239, −0.016]이다. 신규 5개 후보의 MAE 비교를 고려한 탐색적 Bonferroni 99% 구간은 [−0.264, +0.029] dB로 0을 포함한다. 사전에 선정한 M12를 M15로 교체하지 않았다.
- **M11**은 M9의 녹화 내부 중심 ρ 0.352를 0.314로 낮췄다. **M13**은 회전 그룹을 제거했지만 최종 가중치의 75.1~78.9%가 질량 상위 그룹에 모였다. M12의 회전 그룹 비중도 83.3~85.7%다. 그룹 변경만으로 가중치 집중과 전이 오차가 함께 개선되지는 않았다. **M14**는 중심 ρ 0.471로 물리 후보 중 가장 높았지만 Controller MAE가 2.792 dB로 증가했다.
- **목표 8개**는 RL MAE ≤ 1, Controller MAE ≤ 2, RMSE ≤ 2.5, R² ≥ 0.3, ρ ≥ 0.65, 중심 ρ ≥ 0.5, 5 dB 초과 과소 예측률 ≤ 5%, 격차 ≤ 1 dB다. M12는 RL MAE와 과소 예측률 두 가지를 충족했다. 전부 충족한 모델은 없다.

[주 판정](../03_experiments/ver8_physics_constrained/decision.json) · [목표별 판정](../03_experiments/ver8_physics_constrained/goals.csv) · [짝지은 차이](../03_experiments/ver8_physics_constrained/paired_deltas.csv) · [개별 지표 구간](../03_experiments/ver8_physics_constrained/intervals.csv) · [민감도 차이](../03_experiments/ver8_physics_constrained/sensitivity_deltas.csv)


## 4. 개선과 악화가 나타난 조건

| 명령 속도 (m/s) | 쌍 | M0 MAE | M9 MAE | M12 MAE | M15 MAE |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 634 | 2.050 | 1.949 | 1.892 | 1.823 |
| 0.4 | 633 | 1.724 | 1.708 | 1.691 | 1.486 |
| 0.6 | 319 | 5.622 | 4.082 | 3.503 | 3.664 |
| 0.8 | 310 | 4.366 | 2.857 | 2.417 | 2.557 |
| 1.0 | 211 | 2.359 | 2.596 | 3.412 | 3.328 |

![명령 속도별 오차](../03_experiments/ver8_physics_constrained/figures/02_command_speed.png)

- 0.6·0.8 m/s에서 M12의 MAE는 M9보다 0.511 dB 작았다. 나머지 속도에서는 합산 MAE가 0.085 dB 컸다. 1.0 m/s의 M12 편향은 +2.261 dB이고 ρ는 0.029였다. M15의 ρ는 −0.138이었다. 속도별 동일 가중 MAE는 M9 2.638, M12 2.583, M15 2.571 dB다.
- 0.6·0.8 m/s에서 녹화별 FR+RL과 FL+RR의 평균 레벨 차이를 녹화 간 동일 가중 평균하면 실측 6.162 dB, M9 0.849, M12 1.767, M15 1.252 dB다. 비대칭을 충분히 재현하지 못했다.
- **유효 착지 속도**는 위 표의 명령 속도와 구분해야 한다. RL 학습 최댓값 1.219 m/s를 초과한 33쌍에서 M9, M12, M15의 MAE는 각각 2.833, 2.650, 3.159 dB였다. 실측이 70 dBA 이상인 319쌍의 평균 오차는 −4.716, −3.666, −3.946 dB다. 소음 크기로 나눈 결과는 사후 기술통계다. 상태 또는 명령 지연 10 ms 초과 14쌍도 주 분석에 포함했다.
- M12의 시드별 Controller MAE는 2.241, 2.488, 2.564 dB이고 M15는 2.240, 2.395, 2.667 dB다. 두 모델 모두 단일 시드 세 개 중 두 개에서 R²가 음수였다.

[하위 그룹](../03_experiments/ver8_physics_constrained/subgroups.csv) · [대각선 차이](../03_experiments/ver8_physics_constrained/diagonals.csv) · [유효 착지 속도 그림](../03_experiments/ver8_physics_constrained/figures/04_touchdown_velocity.png) · [구간별 평균과 분산](../03_experiments/ver8_physics_constrained/velocity_bins.csv) · [시드별 점수](../03_experiments/ver8_physics_constrained/seed_metrics.csv) · [시드별 예측](../03_experiments/ver8_physics_constrained/seed_predictions.csv.gz)

## 5. 강화학습의 소음 비용에 대한 판단

![과대 및 과소 예측과 순위 판단](../03_experiments/ver8_physics_constrained/figures/03_large_errors_and_ranking.png)

**큰 오차의 방향을 함께 확인해야 한다.** 5 dB 초과 과소 예측은 M9 149건, M12 101건, M15 107건이다. 과대 예측은 각각 33, 65, 75건이다. 양쪽을 합친 절대오차 초과 건수는 182, 166, 182건이다. M12의 절대오차 초과율 변화는 −0.76%p [−2.67, +1.08]이다. 감점이 과도한 착지가 많아지면 실제로 조용한 동작까지 회피할 수 있다.

**같은 녹화 안에서 실측 차이가 3 dB 이상인 25,878개 비교**의 순위 정확도는 M0 68.44%, M9 74.29%, M12 77.36%, M15 76.32%, MLP 83.34%다. M12와 M9의 차이는 +3.07%p [1.45, 5.21]이다. 실측 차이 제한이 없는 비동점 전체에서는 M9 63.76%, M12 64.66%, MLP 66.60%였다. 같은 착지가 여러 비교에 참여하므로 개별 비교가 독립이라는 가정은 사용하지 않았다.

**M12를 독립 실측 검증의 첫 후보로 보존하고, 현행 Noise Cost는 유지한다.** M15의 평균 오차와 MLP의 순위 성능을 비교 근거로 함께 보존한다. 다음 검증은 정책과 명령 속도별로 녹화를 독립 확보하고 M0·M9·M12·M15·MLP를 같은 조건에서 고정 평가하는 방식이 적합하다. 특히 1.0 m/s 과대 예측, 강한 충격의 과소 예측, 동일 명령에서 정책 간 소음 순위를 우선 확인해야 한다. 이 실험은 실측 음향 결과를 예측하는 오프라인 연구로, 비용을 최적화한 정책이 실제 소음을 줄이는지는 측정하지 않았다.

[순위 정확도](../03_experiments/ver8_physics_constrained/ranking.csv) · [가중치와 큰 오차 민감도](../03_experiments/ver8_physics_constrained/sensitivity.csv) · [M12 대표 녹화](../03_experiments/ver8_physics_constrained/comparison/figures/C_representative_timeseries.png) · [M15 산점도](../03_experiments/ver8_physics_constrained/models/M15_measured_vs_predicted.png) · [M9 산점도](../03_experiments/ver8_physics_constrained/models/M9_measured_vs_predicted.png)

## 6. 검증 범위

- 모든 점수는 기본적으로 이벤트 동일 가중치다. 녹화 5,000회 복원추출의 백분위 구간을 사용했다. 같은 도메인 안에서 모델 간 추출 녹화를 공유하고, RL과 Controller는 따로 추출했다. 구간은 고정 예측에 조건부이며 시드, 훈련 표본 변동, 과거 탐색의 불확실성까지 포함하지 않는다. 주 비교 외 결과는 탐색적이다.
- 대표 시계열은 M0의 녹화별 MAE 중앙값에 가장 가까운 녹화를 그대로 사용했다. 그림은 300 dpi PNG, PDF, SVG로 제공한다. [RL 실측·예측](../03_experiments/ver8_physics_constrained/comparison/rl_walking_measured_vs_predicted.csv)과 [Controller 실측·예측](../03_experiments/ver8_physics_constrained/comparison/controller_test_measured_vs_predicted.csv)은 M12 기준이다.
- 별도 빈 경로에서 재실행한 가중치 168개, CSV 27개, PNG 17개, JSON 9개와 압축 예측 파일 1개가 바이트 단위로 일치했다. 추가로 저장된 가중치를 NumPy 배정밀도로 재계산해 시드별 최종 예측과 교차검증 앙상블을 점검했다.

