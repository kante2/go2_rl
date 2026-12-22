# 06 · 보행 정책 간 일반화

## 1. Research Question
한 RL 보행 계열에서 맞춘 소음 모델이 다른 제어 방식과 정책에서도 착지 소음을 예측하는가?

## 2. Objective
실측 상태를 고정 입력으로 썼을 때 정책 간 오차와 순위가 어떻게 달라지는지 보고 직진 속도 구성을 맞춰 재확인한다.

## 3. Dataset
PE의 기존 section1·2와 M0·M12의 고정 평가를 구분했다. 별도로 real_sim_1127의 Baseline 1개, quiet 및 quiet_long 4개, QPace 1개와 real_sim의 QPace 7500 7개에서 277세트를 추출했다. 파일명과 기존 제외 명세에 따라 정책 계열을 표시했다. 같은 계열 모두가 동일 가중치였다고 가정하지 않았다. PE의 학습에 들어간 Baseline은 PE 추가 평가에서 제외했다.

## 4. Experimental Setup
기존 검출·쌍 구성·A 가중 처리, 오디오 시계와 200 Hz 상태 정렬을 재사용했다. 실측 상태에서 50 Hz 다리 오도메트리로 구한 수평 속력의 착지 ±100 ms 중앙값을 썼다. 이동 명령 크기는 별도 열이다. 직진 녹음 중 모든 비교 정책이 등장하는 0.1 m/s 구간을 골랐다. 정지·가감속에 인접한 세트도 원래 검출 기준대로 포함했다.

## 5. Mathematical Definition
격차는 Controller 지표에서 보류 RL 지표를 뺀 값이다. 공통 구간별 오차를 동일 가중 평균해 속도 빈도 영향을 줄였다. 정책 순위는 같은 구간 두 정책의 실측 중앙값 차이와 예측 중앙값 차이의 부호 일치율이다. 직접적인 시간별 착지 대응은 사용하지 않았다.

## 6. Evaluation Metrics
MAE, RMSE, 평균 편향(dB), Pearson r, Spearman ρ, 녹음 중심 ρ, 절대오차 1·2 dB 이내 비율과 순위 정확도다. [전체 지표](metrics/performance.csv) · [격차](metrics/gap.csv) · [구간별 수치](metrics/matched_bins.csv) · [균등 가중](metrics/equal_bins.csv) · [정책 순위](metrics/ranking.csv)

## 7. Results
|모델·영역|n|MAE / RMSE|편향|r / ρ / 중심 ρ|±1 / ±2 dB (%)|
|---|---:|---|---:|---|---|
|PE RL|143|1.449 / 1.868|−.071|.593 / .569 / .054|43.4 / 68.5|
|PE Controller|2,107|2.535 / 3.404|−2.217|.513 / .595 / .507|27.8 / 53.3|
|M0 RL|155|.924 / 1.189|−.073|.801 / .804 / .420|60.6 / 92.3|
|M0 Controller|2,107|2.865 / 3.809|−2.501|.305 / .361 / .242|25.0 / 47.6|
|M12 RL|155|.873 / 1.142|+.288|.833 / .834 / .473|65.8 / 91.0|
|M12 Controller|2,107|2.305 / 2.846|−1.053|.569 / .557 / .426|25.0 / 50.1|

추가 실측의 MAE는 Baseline 8세트, QuietPaw 98세트, QPace 171세트 순서로 M0가 .484, 1.169, 1.144 dB이고 M12가 1.095, 1.552, 1.267 dB다. [PE 추가 추론](metrics/pe_external_performance.csv)은 QuietPaw 1.184, QPace 1.133 dB다. 이 결과에는 방향과 속도 구성 차이도 포함된다.

## 8. Figure Interpretation
- [A](figures/A_comparison.png)의 가로축은 실측, 세로축은 예측 총 dBA이고 점은 세트다. Controller의 높은 실측값에서 M0 점이 대각선 아래로 몰린다. M12는 일부를 보완하지만 [추가 실측](figures/A_M12_external.png)의 MAE까지 줄이지 못했다.
- [B](figures/B.png)의 모델별 두 막대는 정책별 MAE다. 세 모델 모두 Controller에서 오차가 크다. PE와 M0의 RL 표본은 다르므로 두 값의 차이를 모델 교체 효과로 읽으면 안 된다.
- [C](figures/C_comparison.png)는 오도메트리 속력에 대한 세트별 부호 오차다. M0에서 0.5–0.7 m/s 부근에 큰 과소예측이 관찰된다. 같은 속도에서도 오차 폭이 넓어 속도 하나로 정책 차이를 설명하기 어렵다.
- [D](figures/D_M0.png)는 양발 평균 하강 속도 구간별 세트 비율이다. M0 평가의 RL 평균은 .709, Controller는 1.003 m/s다. 몸통의 수평 보행 속도와 다른 입력이다.
- [E](figures/E.png)의 막대는 모델별 MAE·RMSE 격차다. M0→M12에서 MAE 격차는 1.940→1.432 dB다. PE의 작은 격차에는 큰 RL 기준 오차도 작용한다.
- [F](figures/F_comparison.png)의 x는 공통 속도 구간 중심과 범례 순 표본 수, y는 실측(실선)·예측(점선) 중앙값이다. M0·M12는 RL 대 Controller 9/9, PE는 8/8의 순서를 맞혔다. [추가 세 정책](figures/F_M12_external.png)은 공통 3구간에서 M0·M12 모두 6/9다. 0.2–0.3 m/s에서 실측 QPace와 QuietPaw 중앙값 차이는 약 .064 dB에 불과하다. 정책 우열을 확정하기 어렵다.

## 9. Discussion
공통 속도 구간에 같은 가중치를 주어도 M0는 RL .936, Controller 3.145 dB, M12는 .917, 2.623 dB다. 속도 구성만으로 전이 오차가 해소되지 않는다. 세 정책 전체 중앙값 순위는 3/3이지만 공통 구간에서는 낮아진다.

## 10. Limitations
[추가 동기화 진단](metrics/synchronization.csv)에서 13개 모두 PCM 시계·상태 기록이 있고 포화는 0개다. 6개 녹음은 포락선의 연속 2 ms 상승 시각이 검출되지 않았고, 한 녹음의 최대 상태 공백은 176 ms였다. 고정 시계로 절취하고 임의 지연 보정은 하지 않았다. 외부 3정책 공통 구간에는 각각 총 8, 10, 14세트만 남는다. Baseline은 녹음 하나여서 녹음 간 불확실성을 추정할 수 없다. 동일 녹음이 여러 구간에 걸쳐 있어 9쌍은 독립 시행이 아니다.

## 11. Implications for Reinforcement Learning
M12는 Controller 과소예측을 줄인 후속 후보지만 추가 실측의 개선은 일관되지 않다. 다른 정책에서 생기는 오차와 학습 환경의 차이를 함께 관리해야 한다. 실제 보행의 소음 절감률을 측정한 실험은 아니다.
