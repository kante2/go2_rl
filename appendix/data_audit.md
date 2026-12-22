# QPace 데이터·모델 감사

## 작업 기준
2026-12-22, kante2/go2_rl의 로컬 Final과 origin/Final이 가리키는 `8f0677f6a03f0789f496da35777c7fbb9d02c7fa`(data, 12월 21일) 기준이다. 다른 브랜치로 전환하지 않았다. [시작 상태](initial_status.txt)의 재접촉 분석 결과 33개 삭제와 미추적 디렉터리 19개를 보존했다. [입력 지문](summary/input_sha256.csv)에 로컬 의존 파일을 기록했다. 1026은 M12의 시드 중 하나이기도 하며 Git 브랜치 선택과 무관하다.

시스템 기본 셸에는 python 명령이 없었다. Ver.8 README가 지정한 ~/low_noise/.venv의 Python 3.10, torch 2.14.1+cpu, numpy 1.26.4, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.9를 사용했다. 캐시와 임시 파일은 appendix 아래에서만 만들었다. 훈련 루틴을 호출하지 않았다.

## 입력과 경로
- [기존 설명](../src/diffimpact/README.md), [MuJoCo 원 그림](../src/diffimpact/runs/compare/figures/sim_real_pred_v1126/overview.png), [녹음 표](../src/diffimpact/runs/compare/figures/sim_real_pred_v1126/per_recording.csv), [파형 평가](../src/diffimpact/runs/compare/figures/pred_vs_real_v1126/pred_vs_real_metrics.csv)를 대조했다. 원 그림은 학습 포함 30개, 실제 794세트와 MuJoCo 720세트다. 전체 중앙값 r=.859, RMSE=1.517 dB와 검증 6개 r=.905, RMSE=1.095 dB의 분모가 다르다. 그림의 약 +1.3 dB는 오차 중앙값 +1.3005에 가깝고 산술평균은 +1.2216이다.
- v1126 모델 주석에는 31개로 적힌 곳이 있으나 실측 평가표, 분할 및 모델 학습 자료를 복원한 목록의 RL은 30개다. 검증 녹음 6개에는 실제 155세트와 MuJoCo 136세트가 있다. 녹음별 요약 외에 세트 일대일 매칭을 가정하지 않았다. 시뮬레이션 특징표에는 M12의 LowCmd 추종 등 33개 입력이 모두 들어 있지 않아 기존 MuJoCo 결과에 M12 이름을 붙이지 않았다.
- [PE 평가](../plots/prediction/05_archive/original_evaluation/)의 dataset, cache, training, section1_rl_to_rl, section2_rl_to_controller, comparison을 확인했다. 두 section의 event_predictions, recording_metrics, overall_metrics와 inference.json을 읽어 수치와 지문을 점검했다. [기존 처리](../src/diffimpact/policy_evaluation/evaluate.py)를 사용했다. [재접촉 코드](../src/diffimpact/recontact_ablation/README.md)는 검출 기준을 달리하는 별도 실험이다. 삭제 상태인 결과를 복구하거나 혼합하지 않았다.
- Ver.1~8은 [실험 이력](../plots/prediction/03_experiments/), 초기 평가는 [보관 폴더](../plots/prediction/05_archive/)에 있다. M10 비교와 이전 발표 자료는 로컬에서 보관한다. [Ver.2](../plots/prediction/03_experiments/ver2_residual_analysis/manifest.csv)의 원본 지문과 events.csv, Ver.7 inputs.csv, [Ver.8](../plots/prediction/03_experiments/ver8_physics_constrained/evaluation_report_ko.md)의 검증 결과·시드·가중치를 이용했다. Ver.2가 과거 원본 경로로 표기한 11월 18일 녹음은 이미 생성된 특징 및 PE 캐시의 원본 지문으로 연결했다. 과거 브랜치 구현을 실행하지 않았다. Controller가 학습에 들어간 혼합 모델과 같은 사건을 재표시한 중복 버전은 제외했다.

## 녹음 분리와 중복
|평가|학습 녹음 / 세트|보류 RL|Controller|
|---|---|---|---|
|v1126·M0·M12|24 / 639|6 / 155|29 / 2,107 (M0·M12)|
|PE|25 / 659|6 / 143|29 / 2,107|

[원본 SHA-256 기준 연결표](summary/split_overlap.csv)에서 고정 평가의 녹음 59개 원본 지문이 고유하고 PE의 녹음 60개는 원본·PCM·관절 지문이 각각 고유하다. 각 모델 내부의 학습·보류 녹음 교집합은 0이다. 두 구성 사이에는 공통 학습 19개, 공통 보류 RL 1개(real_sim_straight/NORMAL_1.0_0.5_v6), 서로 반대편에 배치된 녹음 각 5개, 공통 Controller 29개가 있다. PE에만 있는 11월 27일 Baseline 8세트는 학습이다. Controller의 1104_train 경로명은 이들 모델의 학습 여부를 뜻하지 않는다. 보류 RL과 Controller를 정책별로 구별하며 모델 간 반복 평가를 추가 표본으로 세지 않았다.

## 음향 처리와 모델 계보
동기화된 PCM 48 kHz를 첫 착지 −20~+80 ms로 자르고 평균 제거·FFT A 가중 후 0~80 ms 평균제곱을 계산한다. 디지털 레벨은 10 log₁₀(FS²), 총 레벨은 +118 dB를 더한 잠정 dBA SPL이다. 절대 교정기 검증이 없고 원 코드 추정 불확도는 약 ±1~3 dB다. 두 레벨 차이는 dB다. 표준 배경은 정지·모터 참조로 복원한 B=4.80348406×10⁻⁷ FS², 약 54.816 dBA다. 원본 합본 배경 파일은 없어 [복원 설정](../plots/prediction/03_experiments/ver1_baseline/preprocessing_config.json)을 사용했다. 음향 비교에서만 M0 충격에 B를 더한다. PE의 파형은 자체 배경을 포함한다.

1. **v1126 원 평가와 M0 배포 표**. [배포 구현](../src/locomotion_rl/go2_qpace/step_02_learning/noise_model/diffimpact.py) 및 같은 폴더의 diffimpact_ensemble.pt·json을 사용한다. SHA-256은 dcb30734c9679dc1bf93f3e146fa320dc1e7b0ebfec8f8019a282fde2d5b50ea다. v1126_phys_nostoch_s0~2를 발별 표로 내보냈다. 입력은 발 상대속도 xyz·몸통 수직속도(m/s), 발 위치 xyz(m), 명령 vx·vy(m/s)·wz(rad/s), 20 ms 지면반력 충격량의 자연로그(N·s 기준), 두 번째 착지 여부다. 표에서는 v=max(−발 vz−몸통 vz,.001) m/s, 다리 ID, 세트 내 시차(s)를 사용한다. α=1, β=.2 고정, log K 보간 후 발 에너지를 선형 평균한다. 4개 속도 특징의 학습 p1–p99 밖 거리를 표준편차로 나눠 합산하며 에너지 입력을 클리핑하지 않는다.
2. **원 파형과 표의 차이**. 과거 v1126 원 파형 체크포인트 model_feat.pt 세 개는 해당 경로에 없다. pred_vs_real_metrics.csv의 검증 MAE .9209, RMSE 1.1728, r=.8064는 원 평가 기록이다. 표 재추론은 .9243, 1.1890, .8011이다. 같은 검증 수라도 발별 표는 모드 간섭을 생략하고 배경을 복원한다. per_recording.csv의 실제 상태 예측 중앙값과 복원 표의 검증 차이는 최대 .0044 dB 이하다. 세부 오차를 한 원인에 전부 돌리지 않았다.
3. **M12 후보**. [구현](../src/diffimpact/frozen_evaluation_v8/train8.py), [독립 추론](../src/diffimpact/frozen_evaluation_v8/verify8.py), [선정 기록](../plots/prediction/03_experiments/ver8_physics_constrained/selection.json), checkpoints/final/M12_{1026,1027,1028}.npz와 [정규화](../plots/prediction/03_experiments/ver8_physics_constrained/checkpoints/final/normalization.json)를 사용한다. RL 내부 4분할로 선택하고 24개 녹음 전체에 맞춘 최종망이다. 양발 24특징에 시차(ms), 대각선 표시, 평균 유효 질량(kg), 0–20 ms 절대 일(J)·최대 출력(W), 20–50 ms 접선 속도(m/s), 뒷발 일 비중, 뒷다리 hip 토크 변화(N·m), 추종 RMS(rad)를 더한다. 33→24→24→1 SiLU 잔차망으로 M0 충격에 학습 평균 충격×softplus(f−2)×K/mean(K)를 더한다. K=½mv²다. 배경 포함 세 시드의 선형 에너지 평균이다. 착지 후 약 50 ms까지 필요하며 배포 RL 비용에 쓰인 모델은 M0다.
4. **PE**는 이 보고서에서 policy_evaluation의 별도 fit을 가리키는 약칭이다. training/checkpoints/seed0.pt~seed2.pt와 12개 발별 입력을 쓴다. 두 발의 파형을 합성하고 기존 난수 1000–1007의 실현별 A 가중 레벨을 시드 안에서 dB 평균한 뒤 모델 간에는 선형 에너지를 평균한다. 시드별 오차 비교에는 동일한 음향 조건의 총 레벨을 쓴다. checkpoint와 입력 전처리 지문은 각 section의 inference.json으로 검증했다.

## 실제 로봇과 비용
- [실로봇 비교 요약](../plots/result/comparison_summary.csv)은 네 계열, 명령 0.2~1.0 m/s 5조건의 정상 구간 LAeq와 속도 추종 결과다. SPL 환산 열은 +118.343 dB이며 정규 착지 80 ms 표적과 다르다. scripts/wireless_control/data의 velocity.npz에는 오디오 수신 시각·관절 정보가 있지만 ls_tau, ls_quaternion 등 학습과 동일한 필수 채널이 없어 착지 추론에서 제외했다.
- 대신 src/sim_to_real_data/real_sim_1127 및 real_sim의 UMIK1 동기화 NPZ를 읽었다. [13개 녹음 감사](experiment_06_cross_policy/metrics/synchronization.csv)에 실제 명령, 원본과 PCM·관절 지문, 누락 간격·음향 시작 진단을 남겼다. No_mic·noMik, TEST 및 정책 미상 녹음은 제외했다. 관절 명령과 상태, 오디오 시간을 검증했고 보행 속력은 기존 leg odometry로 추정했다. 직접 측정한 외부 위치 기준 속도는 없다.
- [비용 설정](../src/locomotion_rl/go2_qpace/step_02_learning/costs.py)은 k=1과 3 dB 상한을 지정한다. [실행 구현](../src/locomotion_rl/go2_qpace/step_02_learning/noise_model/touchdown_features.py)은 5 ms마다 1 N 초과 접촉을 감지하고 발별 가산 → 하한 → 선형 합산을 수행한다. 원래 배포 정책의 저장 설정을 대조했다. 로컬 로그·artifacts·무시 파일을 조사했으나 초기 정책과 학습 조건을 맞춘 k=0/1 이력 쌍은 확인되지 않았다.
