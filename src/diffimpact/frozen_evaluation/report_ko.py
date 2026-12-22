"""Render the Korean report for the pinned QPace data release."""

import json
import os
from pathlib import Path
import pandas as pd


def report(out):
    def table(file, fields, names, query=None):
        a = pd.read_csv(out / (file + ".csv"))
        if query:
            a = a.query(query)
        cols = fields.split()

        def fmt(x):
            if pd.isna(x):
                return "—"
            if isinstance(x, float):
                return f"{x:.3f}"
            return str(x)

        return "\n".join(
            ["| " + names.replace(" ", " | ") + " |", "|" + "---|" * len(cols)]
            + [
                "| " + " | ".join(fmt(x) for x in row) + " |"
                for row in a[cols].itertuples(index=False, name=None)
            ]
        )

    def fig(name, alt):
        return f"![{alt}](figures/{name}.png)\n\n[{alt} PDF](figures/{name}.pdf)"

    cfg = json.loads((out / "checkpoint_manifest.json").read_text())
    summary = pd.read_csv(out / "overall_metrics.csv").query("aggregation=='pooled'").set_index("scope")
    # Narrative refers specifically to this release. Never reuse it on another cohort.
    assert abs(summary.loc["Controller", "mae"] - 2.86454134) < 1e-6
    assert abs(summary.loc["RL", "mae"] - 0.92434559) < 1e-6
    text = f"""# QPace DiffImpact 고정 모델 재평가

**동일한 RL 보행의 155쌍에서 MAE 0.924 dB를 얻었다. Controller에서는 2.865 dB였고, 세 물리 입력이 모두 학습 분포의 중심에 있는 1,737쌍에서도 2.686 dB였다.** 고속 외삽만으로 오차를 설명하기 어렵다. Controller의 오른앞발과 왼뒷발 조합에서 과소 예측이 두드러졌다.

## 1. 목적과 비교 기준

기존 QPace에 들어간 물리 모델의 절대 오차와 같은 녹화 안에서 더 조용한 착지를 판별하는 능력을 검증했다. 모든 결과는 실측 보행이다. 주 평가는 첫 착지 이후 80 ms의 A 가중 전체 소음이다. 예측에는 학습 자료로 재구성한 고정 배경을 포함했다. 모든 dBA 수치는 잠정 보정값을 사용한다. 오차는 예측 − 실측이며 음수는 과소 예측이다.

{table('overall_metrics','scope n recordings mae rmse r2 bias rho centered_rho macro_rho accuracy','보행 착지쌍 녹화 MAE RMSE R² 편향 전체ρ 중심화ρ 녹화평균ρ 순위정확도',"aggregation=='pooled' and scope!='Train'")}

Forward는 RL의 직진 부분집합이다. Controller가 전부 직진이므로 정책 간 비교에는 직진끼리의 결과를 우선한다. 개수 외의 오차 단위는 dB, 비율은 0~1이다. Train은 진단 전용이다.

[이벤트](event_predictions.csv) · [녹화별 지표](recording_metrics.csv) · [종합표](overall_metrics.csv) · [녹화 단위 신뢰구간](bootstrap_confidence_intervals.csv) · [실험 설정](evaluation_config.json)

## 2. 사용 모델과 평가 경로

배포 표는 `{cfg['model']}`이며 SHA-256은 `{cfg['model_sha256']}`이다. QPace의 기본 로더가 읽는 파일이고 Git 84da6b3의 QPace, 8d4270d의 go2_noise_aware 파일과 바이트가 같다. 정책 파일 `{cfg['policy']}`의 infos.go2_qpace에서 비용 설정을 확인했다. 정책 파일에 학습 당시 소음 표의 해시까지 저장되어 있지는 않아 그 시점의 로컬 변경 여부는 확인할 수 없다.

- v1126_phys_nostoch_s0·s1·s2의 다리별 충격 진폭과 접촉 폭, A 가중 에너지 표를 사용했다. 발별 A²K를 시드 간 선형 평균하고 두 발의 에너지를 합했다. 3개 시드 각각의 로그 표를 독립적으로 보간해 배포 코드와 대조했다.
- 학습 시 12개 특징의 평균과 표준편차(+1e−6)를 사용하며 is_second는 정규화하지 않는다. 배포 물리식에는 원 단위 수직 속도 두 개가 들어간다. v = max(−(발 vz + 몸통 vz), 0.001) m/s, 진폭 지수 1, 폭 지수 −0.2, 폭 한계 0.3~20 ms다. P1~P99는 OOD 진단용이며 입력 속도를 자르지 않았다.
- [특징 대조](feature_check.csv)에서 물리식에 들어가는 두 특징의 학습 평균·표준편차를 확인했다. 명령 vx·vy의 집계 차이는 최대 약 0.0013이다. is_second에는 저장된 0과 1이 적용된다. 이 세 열은 현재 충격 에너지를 결정하지 않는다.
- 원본 eval_external은 합성 파형의 실현별 dB를 평균하고 시드별 dB를 산술평균한다. QPace는 파형 합성과 배경을 생략하고 발별 에너지를 선형 평균한다. 정책의 하한과 불확실성은 별도로 분석했다.

[체크포인트와 정책 설정](checkpoint_manifest.json) · [검증 코드 실행 기록](verification.json)

## 3. 과거 수치 재검토

{table('reproduction_metrics','scope variant n invalid mae rmse bias r2','자료 계산경로 N 미정의 MAE RMSE 편향 R²',"scope!='Forward'")}

기존 녹화별 CSV의 n 가중 MAE와 MSE에서 0.921, 1.173 dB를 확인했다. 기존 R² 0.6502는 저장된 전체 행이다. 녹화별 R² 평균으로 복원할 수 없다. 원본 시드 3개의 model_feat.pt 및 noise_chunks_1126.npz는 로컬 파일과 접근 가능한 Git 기록에서 찾지 못했다. 따라서 과거 파형 합성 경로의 완전 재실행은 미완이다. 이번 표 결과는 과거 MAE에 근접하지만 RMSE·R²·편향이 조금 다르다.

최근 143쌍은 11/27 녹화가 추가된 31개 중 25개·659쌍으로 별도 학습한 뒤 시드 1026으로 분할한 평가다. 최근 보류 6개 중 원본과 겹치는 검증 녹화는 직진 1.0 v6의 28쌍뿐이다. 5개·115쌍은 원본 훈련에 들어갔다. 최근 평가 자체의 누수를 뜻하지 않는다. 최근 횡보 56쌍의 MAE는 2.32 dB였다. 두 분할의 표본 난이도, 학습 결과, 배경 추정 경로가 함께 바뀌었다.

[같은 143쌍 진단](recent_overlap.csv)에서 배포 표의 MAE는 1.294 dB다. 115쌍의 중복 때문에 일반화 성능으로 쓸 수 없다. 원본 155쌍에서 같은 표와 배경을 두고 dB 산술평균만 적용하면 MAE는 0.925 dB다. 시드 결합 규칙만으로 과거 격차를 설명하기 어렵고 각 요인의 인과적 기여율도 식별할 수 없다. 검증 녹화는 과거 구조 비교에 반복 사용된 기록이 있어 신규 독립 테스트 수준의 증거로 해석하지 않았다.

## 4. 데이터 분리, 접촉 검출과 시간축

{table('event_coverage','split n_detected groups n_pairs rejected_groups','분할 검출발수 접촉묶음 대각쌍 미채택묶음')}

원본 v1126 CSV의 24개 학습·6개 검증 녹화를 고정하고, 1104 train/test는 전부 외부 평가로 사용했다. 11/18 자료는 Git e26423f에서 임시로 읽었다. 실측 상태와 PCM만 평가하고 시뮬레이션 동반 파일은 누락된 명령 메타데이터용이다. 11/27을 포함해 후보 60개를 감사하고 원본 코호트 외 녹화 1개를 분리했다. 파일·PCM·관절 해시 및 256 표본 PCM·32 프레임 관절 구간 지문에서 중복을 찾지 못했다.

약 500 Hz LowState를 200 Hz 최근 표본 유지로 변환했다. 발별 힘 P5 기준 +10/+4 히스테리시스, +2 상승 시작, 유각 60 ms·입각 40 ms, 튐 병합 0 ms를 적용했다. 첫 접촉에서 80 ms 이내 정확히 두 발이 FR+RL 또는 FL+RR인 묶음에 완전한 상태·오디오 창을 요구했다. 중력 정렬 후 1 ms 격자에서 각 발의 직전 10 ms 속도와 반대 대각 지지발 기반 몸통 속도를 계산했다. 시차는 뒷발 − 앞발이다.

Controller 3,120묶음 중 1,013개(32.5%)가 단일 발 검출이었다. FL 687개, FR 325개, RL 1개다. 검증 RL에서는 159묶음 중 4개였다. 물리적으로 단독 착지했는지 짝 발을 검출하지 못했는지는 구분되지 않는다. 학습에서는 단일 19개, 3발 1개, 창 부족 3개가 제외됐다. 성능에 따른 제외는 없다. 대각쌍 결과가 모든 접촉을 대표한다고 볼 수 없다.

각 녹화의 audio_t0와 audio_slope로 PC 단조 시각을 PCM 인덱스로 바꿨다. 추가 지연 보정은 0이다. 2~8 kHz 중앙 포락선 상승 시각은 검증 RL −10.42~−4.06 ms, Controller −10.65~+8.60 ms였다. 이는 힘 기준 상대 시각으로, 시계 오차와 충격 발생 시점을 분리할 수 없다. 원본 sync_audio의 참조 녹화 대비 지연과도 구별된다. 타임스탬프 역전·비유한 센서값·PCM 포화는 0이었다. 최대 상태 간격 106.63 ms가 관측되어 일부 누락 가능성이 남는다. 녹화 단위 경고는 이벤트 행에 반복했다.

[녹화 명세](dataset_manifest.csv) · [지문 검증](provenance.json) · [제외 녹화](excluded_recordings.csv) · [제외 묶음](excluded_events.csv) · [동기화](synchronization_diagnostics.csv)

## 5. 음향 처리와 배경 민감도

48 kHz PCM을 32768로 나누고 −20~+80 ms에서 DC 제거 후 FFT에 A 가중 진폭을 적용했다. 0~80 ms의 3,840개 표본 평균제곱 E에 10 log₁₀ E + 118을 적용했다. 적분 음향 노출량과 구분한다. 고정 상수는 동일하게 적용해 차이에서 상쇄되지만 절대 SPL 교정 정확도는 보장되지 않는다. RL 파일에는 UMIK1 정보가 있으며 Controller의 동일 마이크·게인·배치·바닥을 파일 메타데이터만으로 확증하지 못했다.

훈련 639쌍의 −20~−10 ms와 문서상 정지 참조 NORMAL_07·STOP·OFF를 원래 PSD 함수로 결합했다. 700~1,400 Hz 로그 교차, 정지 파일별 0.5초 구간과 기존 이상값 규칙을 썼다. OFF는 상태가 없어 전원 꺼짐이라는 녹화 라벨로 양 끝 0.3초를 잘랐다. 총 84개 정지 구간에서 복원한 배경은 54.816 dBA다. 원본 합본의 정확한 구간 일치 여부는 미상이다. 주 예측은 E_impact + E_background이다. 평가 녹음으로 보정하지 않았다.

보조 분석에서 각 이벤트의 −20~−5 ms 파워를 실측에서 뺐다. 차가 양수가 아닌 RL 33쌍, Controller 136쌍을 미정의로 남겼다. 유효 122쌍과 1,971쌍의 충격음 MAE는 2.704, 3.193 dB다. 착지 전 구간에 소리 시작이나 이전 충격이 섞일 수 있고 작은 양수에 로그가 민감하다. 이 분석은 배경 추정의 민감도를 보여주며 주 분석에는 모든 쌍을 유지했다.

[배경 재구성](preprocessing_config.json) · [주파수별 PSD](reconstructed_background_psd.csv) · [계산 경로 비교](reproduction_metrics.csv)

## 6. 동일 정책과 다른 보행의 성능

{table('motion_metrics','split motion n recordings mae rmse bias r2 rho','분할 동작 N 녹화 MAE RMSE 편향 R² 전체ρ',"split!='Train'")}

RL의 92.3%가 ±2 dB 이내였고 Controller는 47.6%였다. RL 녹화를 하나씩 뺀 MAE는 0.867~0.987 dB다. 직진에서는 소음 변화를 비교적 잘 포착했다. 횡보와 회전은 절대 오차가 작아도 R²가 음수여서 각 동작 평균보다 제곱오차가 컸다. 전체 ρ만 보면 이 차이를 놓친다.

{fig('02_scatter','실측과 예측 전체 소음')}
{fig('02_scatter_forward','직진 공통 동작 비교')}

### Controller − 기준 그룹의 차이와 95% 구간

{table('generalization_gap','reference metric delta lo hi','기준 지표 차이 하한 상한',"metric in ['mae','rmse','r2','bias','rho','centered_rho','accuracy','abs_p95']")}

RL 직진 대비 MAE가 1.884 dB 증가했다. 절대 오차 P95도 2.50에서 8.30 dB로 커졌다. 전체 RL과 비교한 순위 정확도 차이의 구간은 0을 포함하지만 직진끼리 비교한 차이는 −11.0%p로 구간 전체가 음수다. 직진 기준 녹화가 3개뿐인 점을 감안해야 한다.

{fig('06_metrics','주요 지표와 녹화 단위 구간')}
{fig('04_traces','녹화별 MAE 중앙값에 가장 가까운 실제 시계열')}

각 그룹에서 녹화별 MAE 중앙값에 가장 가까운 녹화를 골랐다. 동률이면 ID 오름차순이다. 점은 착지 쌍이며 선은 점을 잇는다. [선정 기록](representative_recordings.json) · [전체 시계열](figures/recordings) · [녹화 제외 민감도](leave_one_out.csv)

## 7. 분포 이동과 고속 착지

{fig('01_distributions','훈련·검증·Controller 누적분포')}

두 발 평균 하강 속도는 학습 0.678, 검증 0.709, Controller 1.003 m/s였다. 학습과 Controller 간 Wasserstein 거리는 0.325 m/s, 공통 30개 등간격 구간의 확률 질량 중첩은 21.7%였다. 같은 다리 운동학 기반 몸통 수평 속도 거리는 0.055 m/s였다. 두 속도는 다른 물리량이다.

앞발·뒷발 유효 속도와 시차가 모두 학습 P1~P99이면 Central, 하나라도 최솟값~최댓값 밖이면 Extrapolation, 나머지는 Tail이다.

{table('training_support_metrics','scope level n recordings mae bias rho accuracy comparisons','보행 영역 N 녹화 MAE 편향 ρ 순위정확도 비교조합',"axis=='region' and scope!='Forward'")}

Controller 외삽 MAE가 중심보다 0.884 dB 크지만 극단부가 외삽보다도 높다. 평균 착지 속도 하나만 보면 범위 밖은 33쌍이며 MAE 2.865 dB다. 같은 대각선에서 세 변수를 훈련 표준편차로 표준화해 최근접 훈련 표본까지 거리를 구했다. 훈련 자기 자신을 뺀 거리 P99 초과 Controller 398쌍은 MAE 2.274 dB다. 희소성이나 속도와 오차가 단조롭게 증가하지 않았다. 중심 구간도 결합분포가 같다는 뜻은 아니다.

{fig('03_velocity','속도 구간별 오차와 과소 예측률')}
{fig('08_support','학습 범위별 성능')}

평균 속도 0.7~0.8 m/s에서 Controller 편향은 −4.33 dB(68쌍), 1.1~1.2에서 −2.66 dB(294쌍), 1.2~1.3에서 −1.26 dB(58쌍)였다. 1.3 이상은 2쌍이라 추세를 일반화할 수 없다. 최대 과소 예측은 1104_train/0.8_4의 22번(0부터 시작)으로 평균 발 속도 0.746 m/s, 실측 74.25, 예측 61.17 dBA다.

[분포 통계](distribution_statistics.csv) · [분포 거리](distribution_shift.csv) · [영역별 지표](training_support_metrics.csv) · [0.1 m/s 구간별 분산과 구간](velocity_bin_metrics.csv) · [앞발](figures/03_velocity_front.pdf) · [뒷발](figures/03_velocity_rear.pdf)

## 8. 물리 입력 조건을 맞춘 비교

보행 명령 수평 크기 ≥0.02인 직진 이벤트에 동일 대각선을 요구했다. 동일한 입각 다리 추정기로 ±100 ms 수평 속도 중앙값을 구해 0.05 m/s 이내로 제한했다. 두 번째 비교는 앞발 0.09584·뒷발 0.09740 m/s(학습 표준편차 절반), 시차 10 ms(두 틱) 이내를 추가했다. 각 차이를 허용폭으로 나눈 뒤 중복 없이 최대 개수를 우선하고 유클리드 거리 합을 최소화했다. 소음은 매칭에 사용하지 않았다.

{table('matched_condition_metrics','match n rl_recordings controller_recordings mae_rl mae_controller delta_measured delta_predicted delta_residual delta_residual_lo delta_residual_hi','조건 N RL녹화 Ctrl녹화 RL_MAE Ctrl_MAE Δ실측 Δ예측 Δ편향 하한 상한')}

전진 속도만 맞추면 80/80쌍이 매칭됐다. 물리 입력까지 제한하면 RL 25/80(31.25%), Controller 25/1,988(1.26%)만 남았다. 실측 차이 5.10 dB 중 예측 차이는 0.57 dB였다. 잔차 차이 −4.53 dB는 4,996회 유효 재매칭에 근거한다. 4회는 매칭이 없었다.

시차 평균차가 −6 ms, 표준화 차이가 −0.628로 남았고 25쌍 중 21쌍은 FR+RL이다. 매칭 조건에 따라 표본 구성도 달라져 두 매칭 간 차이를 분포 변화의 기여율로 바꿀 수 없다. 25쌍을 전체 Controller 모수로 해석하지 않는다.

{fig('05_matching','보행 조건 매칭 전후의 차이')}
{fig('05_balance','매칭 전후 표준화 평균차')}

[매칭 목록](matched_event_pairs.csv) · [변수 균형](matching_balance.csv) · [재매칭 구간](matched_condition_metrics.csv)

## 9. 큰 충격음과 대각선별 추가 진단

학습 실측 P90 63.363 dBA, P95 63.920 dBA로 경계를 고정했다. normal은 P90 미만, high는 P90 이상 P95 미만, extreme은 P95 이상이다.

{table('high_impact_metrics','scope level n mae bias under3 under5','보행 구간 N MAE 편향 3dB초과과소율 5dB초과과소율',"condition=='impact_class' and scope!='Forward'")}

실측이 클 때 과소 예측이 잦다. 실측값이 오차 정의에도 들어가므로 조건부 편향에는 통계적 결합이 있다. 예측 기준으로도 Controller 62~64 dBA 1,180쌍에서 편향 −2.44 dB, 64~66 dBA 748쌍에서 −2.55 dB였다.

### 탐색 분석에서 확인한 대각선 비대칭

{table('diagonal_metrics','scope diagonal n mean_measured mean_predicted bias mae','보행 대각선 N 실측평균 예측평균 편향 MAE',"region=='All' and scope!='Forward'")}

Controller의 **29개 녹화 모두**에서 FR+RL 편향이 FL+RR보다 낮았다. 녹화 내부 FR+RL − FL+RR 차이를 녹화별 동일 가중으로 평균하면 실측 +3.88 dB, 예측 +0.14 dB, 잔차 −3.74 dB(95% 구간 −4.56~−2.93)다. 검증 RL의 잔차 차이는 +0.07 dB였다. Controller 중심 구간에서도 FR+RL MAE 3.79 dB, FL+RR 1.29 dB였다. 단일 발 검출의 비대칭, 정책별 접촉 특성, 로봇과 마이크의 상대 위치를 구별할 실험이 필요하다. 이 분석은 결과 확인 후 추가했으며 주 평가를 변경하지 않았다.

{fig('09_diagonals','Controller 녹화별 대각선 편향과 평가 표본 수')}

[녹화 내 대각선 차이](diagonal_intervals.csv) · [극단 오차 사례](worst_underpredictions.csv)

## 10. 상대 순위와 Noise Cost

동일 녹화에서 실측이 다른 모든 조합을 비교했다. 예측 동점은 정답에서 제외하되 분모에 남겼다. 전체 조합 가중과 녹화별 정확도의 동일 가중 평균을 병기한다. 비교 조합은 독립 표본 수가 아니다.

{table('ranking_metrics','scope min_db comparisons rank_recordings accuracy macro_accuracy inversion_rate','보행 최소차이dB 조합수 녹화 정확도 녹화평균 역전율',"region=='all' and score=='predicted_dba'")}

Controller에서 실측 차이가 3 dB 이상이어도 순위가 약 31.6% 뒤집혔다. 외삽 영역의 정확도는 42.6%다. RL 외삽 영역의 순위는 극소수 비교라 성능 판단에 사용하기 어렵다.

정책 파일은 접촉 1 N, k=1, 가산 상한 3 dB, 발별 하한 기본 P1(−76.224 dB re FS²), Δt=0.02 s, 기준 −52.2 dB를 저장했다. QPace의 add_touchdowns와 end_step을 사용해 각 발의 에너지에 min(kσ,3) dB를 가산한 뒤 하한을 적용했다. 두 발 에너지 합을 0.02 × 10^(−52.2/10)으로 나눈 값은 각 쌍이 스텝 비용 합에 기여하는 양이다. 실시간 접촉 검출, 스텝별 분할과 종료 비용까지는 녹화에서 복원할 수 없어 actual_online_step_cost는 비워 두었다.

{table('noise_cost_metrics','scope variant bias under3 accuracy','보행 비교값 편향 3dB초과과소율 순위정확도',"variant in ['predicted_dba','cost_equivalent_total_dba']")}

비용 환산 dBA는 하한·가산 후 배경을 더한 진단치다. 정책 비용에는 배경이 없다. Controller에서 가산 후 3 dB 초과 과소율은 33.27%에서 27.05%로 낮아졌지만 순위 정확도도 62.13%에서 59.58%로 낮아졌다. 후자의 차이는 −2.55%p(대응 95% 구간 −3.03~−2.06)다. Controller에서 하한이 작동한 발은 0개였고 검증 RL은 6개였다. 시드별 쌍 dB 표준편차와 절대 오차의 ρ는 RL −0.017, Controller −0.027이다. 작은 모델 간 차이가 정확성을 보장하지 않는다.

실측 ≥ 학습 P90이며 예측 ≤ 학습 중앙값 60.475 dBA인 경우를 거짓 저소음으로 정의했다. Controller에서 5/2,107건, 가산 후 2건이었다. RL에는 없었다. 이 엄격한 조건보다 작은 순위 역전도 정책 최적화에 영향을 줄 수 있다.

{fig('07_reliability','비용 가산 전후의 순위와 과소 예측')}

[순위](ranking_metrics.csv) · [비용 변형별 결과](noise_cost_metrics.csv) · [대응 구간](paired_variants.csv) · [과소 예측](underprediction_metrics.csv)

## 11. 비교 방법과 재접촉

{table('ranking_baselines','scope variant rho centered_rho accuracy','보행 점수 전체ρ 중심화ρ 순위정확도',"scope!='Forward'")}

동일 입력에서 기존 load_pairs의 QuietPaw 접촉력·발 속도 점수를 산출했다. 소음 단위가 없으므로 순위만 비교했다. RL 전체에서는 QuietPaw 중심화 순위가 더 높았고 Controller에서는 원래 DiffImpact 쪽이 높았다. 동일 분할과 목표를 검증한 학습식 비교 모델은 찾지 못했다. 물리식 도입 자체가 일반화를 개선했다고 추정할 근거는 제한적이다.

기존 재접촉 실험은 작업 트리에서 삭제된 상태여서 Git {cfg['git'][:7]}의 자료를 읽었다. 별도 학습 모델의 Controller MAE는 2.5353→2.5349 dB였다. 같은 시각의 확정 3건을 대조한 이번 오차는 +1.21, −7.82, −0.82 dB였다. 이전 검출기의 Controller 발 슬롯 4,214개 중 92개는 불확실했다. 새 검증 RL과 이전 재접촉 평가가 겹치는 녹화는 하나다. 기존 기준으로 확정된 사례가 적어 전체 변화가 작았고 재접촉 자체의 중요도는 판단하기 어렵다. [확정 사례](confirmed_recontacts.csv) · [이전 검출 범위](prior_recontact_coverage.csv)

## 12. 통계와 재현 방법

MAE는 절대 오차 평균, MSE는 제곱 오차 평균, RMSE는 √MSE, R²는 1−SSE/SST다. 전체 ρ는 전체 순위의 Pearson 상관, 중심화 ρ는 두 값에서 각각 녹화 평균을 뺀 다음 합쳐 구한 Spearman이다. 녹화평균 ρ는 녹화마다 별도 계산한 ρ의 산술평균이다. 상수·표본 부족은 미정의로 두었다. CSV의 within은 절대 오차 ≤ 경계, under는 과소량 > 경계다. shortfall은 과대 예측을 0으로 놓은 평균 과소량이다.

녹화 단위 복원추출 5,000회, 시드 1026, 백분위 95% 구간을 사용했다. 두 정책은 독립 추출하고 비용 변형은 같은 녹화 가중치를 사용했다. 매칭은 매번 두 표본을 다시 매칭했다. 1개 녹화만 포함된 구간은 구간 폭이 0이어도 불확실성이 작다는 증거가 아니다. 동일 날짜와 공간에서의 반복 녹화가 독립이지 않을 가능성과 적은 RL 녹화 수를 고려해야 한다.

[실행 안내](../../../src/diffimpact/frozen_evaluation/README.md) · [평가 코드](../../../src/diffimpact/frozen_evaluation/run_evaluation.py) · [신뢰구간](bootstrap_confidence_intervals.csv)

## 13. 결론

- 동일 정책의 직진에서 약 1 dB 오차와 큰 차이에 대한 높은 순위 일치는 보조 비용으로의 활용을 뒷받침한다. 횡보·회전의 약한 설명력과 외부 보행의 큰 편향을 감안하면 절대 소음 한도 준수를 단독으로 보증할 수 없다.
- 분포 이동은 뚜렷하지만 범위 내부와 유사 조건에서도 잔차가 남았다. 높은 발 속도 자체보다 실제로 큰 충격음과 특정 대각선 조합에서 과소 예측이 더 일관됐다. 비용 가산이 순위까지 개선하지는 않았다.
- 다음 검증에서는 같은 날 같은 마이크와 바닥에서 두 정책을 교대로 실행하고, 다리별 힘·접촉 지속시간·충격량·재접촉과 마이크 상대 위치를 동시 기록하는 것이 유용하다. 유효 질량, 관절 강성, 미끄러짐, 모터·구조 진동은 아직 가설이다. 실제 QPace의 비용 감소가 실측 소음 감소로 이어지는지도 별도 검증해야 한다. 이번 오프라인 전이 실험으로 정책의 비용 악용이나 분포 이동 문제의 해결을 입증하지 못했다.
"""
    relative = os.path.relpath(Path(__file__).resolve().parent, out)
    text = text.replace("../../../src/diffimpact/frozen_evaluation", relative)
    (out / "evaluation_report_ko.md").write_text(text)
