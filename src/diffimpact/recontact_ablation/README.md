# DiffImpact 재접촉 A/B 실험

저장소 루트에서 아래 한 줄을 실행한다. 고정된 평가 녹화와 체크포인트를 읽고 센서 검출, 파형 합성, 통계, 그림, 한국어 보고서, 수치 검증을 순서대로 수행한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/hajaemin/low_noise/.venv/bin/python -B src/diffimpact/recontact_ablation/run.py
```

- 입력은 `plots/prediction/results/noise_prediction_evaluation/`의 원본 녹화 목록, pair 캐시, 시드 0·1·2의 체크포인트 및 착지별 기준 예측이다. 센서 파일은 목록의 경로와 SHA-256을 확인해 연다.
- 결과는 `plots/prediction/results/diffimpact_recontact_ablation/`에 쓴다. 전체 결론은 `evaluation_report_ko.md`, 설정과 입력 해시는 `experiment_config.json`에서 확인한다. 같은 명령을 다시 실행하면 이 실험의 결과를 다시 생성한다.
- Python 3.10과 기존 DiffImpact 의존성(PyTorch, NumPy, pandas, SciPy, Matplotlib ≥3.7, Pillow)을 사용한다. GPU·ROS·로봇·재학습은 필요하지 않다.

## 기존 정책 평가와 같은 구성의 비교 그림

저장된 착지별 A/B 예측에서 비교 그림만 다시 생성하는 명령이다.

```bash
OPENBLAS_NUM_THREADS=1 /home/hajaemin/low_noise/.venv/bin/python -B src/diffimpact/recontact_ablation/run.py --comparison-figures
```

결과는 `plots/prediction/results/diffimpact_recontact_ablation/comparison/figures/`에 300 dpi PNG, PDF, SVG로 저장한다. 예측값은 재접촉을 반영한 모델 B의 첫 착지 후 0~80 ms 소음이다. 원래 모델 A의 대응 그림은 `plots/prediction/results/noise_prediction_evaluation/comparison/figures/`에서 같은 파일명으로 볼 수 있다. 양쪽의 정책 색상, 패널 구성, 대표 녹화는 같다. D의 오차막대는 녹화 단위 부트스트랩 95% 구간이다. E에서 빈 위치는 해당 정책·보행 조건에서 표시할 지표가 없음을 뜻한다. 착지별 A/B 차이는 `data/event_predictions_ab.csv`, 녹화 내 순위와 B−A 신뢰구간은 `metrics/paired_metrics.csv`에서 확인할 수 있다.

## 센서 판정

`contacts.py`는 RL 학습 25개 녹화에서 각 발의 **원래 검출된 착지 30~10 ms 전** 힘 표본을 모은다. 발별 해제 임계값은 녹화별 95백분위수의 중앙값을 올림한 값에 센서 눈금 1을 더한다. 재하중 임계값은 해제 임계값에 히스테리시스 폭을 더한다. 폭은 기존 ON−OFF 차이(6)와 학습 녹화별 (95백분위수−중앙값)의 중앙값을 두 배 한 값 중 큰 값을 올림해 정한다. 임계값은 모든 평가 녹화에 그대로 적용한다. 원래의 200 Hz 검출기를 재생하는 용도로만 원래의 녹화별 공중 기준을 사용한다.

장치 tick이 같은 중복 패킷을 제거한다. 시간 기준은 학습 녹화의 대표 수신 간격으로부터 정한다. 초기 하중과 재하중 모두 같은 발에서 on 이상이 최소 3표본·2간격, 해제는 off 이하가 최소 4표본·3간격이어야 한다. 초기 하중은 원래 착지·교차 시각을 기준으로 200 Hz 한 틱의 여유를 둔다. 4간격을 넘는 센서 공백은 불명확으로 처리한다. 원래 착지 시각은 유지한다. 재하중 시작이 80 ms 창 안에 있고 충분한 지속시간이 확인되는 경우에만 추가 펄스를 생성한다. 따라서 착지 후 확정 지연이 있으며 센서 시각은 실제 접촉 시각의 근사다.

`data/recontact_events.csv`에는 pair마다 두 발의 판정과 원래 착지·해제·재접촉 시각(녹화 PC 시계의 초), pair/같은 발 기준 지연(ms), 불명확 사유가 있다. 미확인 발의 해제·재접촉 시각은 비워 둔다. 복수의 재접촉은 별도 행이다. 원래 기준점 앞 80 ms 안에서 짧은 하중이 선행했을 가능성은 `prior_short_load_ms`에 표시하되 A/B 기준점은 이동하지 않는다. 기존 200 Hz 검출기와 그룹화 규칙을 별도로 재생하여 원래 3접촉 이상 그룹과 같은 발 반복 여부를 확인한다. 탈락 그룹과 추가 복원 표는 주 비교와 분리한다.

## 음향과 통계

- A는 원래 시드별 배치·정규화·배경 난수 8회와 집계 방식으로 재현한다. B의 추가 충격은 실제 발 ID, pair 시작부터의 시차, 같은 1 ms 기구학 캐시의 직전 10 ms 수직 발 속도 및 반대 대각 지지발 기반 몸통 속도를 사용한다. 세 시드 각각의 기존 phys 모델로 추가 파형을 합성한다. A의 잡음 포함 실현 파형에 이 파형만 한 번 더한다.
- 오차는 예측−실측이다. 저장된 100 ms 클립 전체에 기존 A-가중 필터를 적용한 후 full(0~80 ms), early(0~25 ms), late(25~80 ms)의 에너지로 평가한다. 전체 소음 dBA와 배경 제외 충격 비용 dB re FS²를 별도 열에 보관한다. 그림 1의 1 ms 곡선은 시드와 잡음 실현의 구간별 파워 평균이다.
- 표의 `no_confirmed`는 불명확 판정을 포함한다. `uncertain_sensor`를 별도 집계한다. `loud`는 학습 실측값 95백분위수 이상이다. `metrics/paired_metrics.csv`는 조건별 pooled 오차, 녹화 내 상관의 동일 가중 평균 및 B−A의 paired cluster bootstrap 95% 구간을 제공한다. 단일 녹화에서는 녹화 단위 CI를 추정할 수 없다. 상수 또는 표본 부족으로 녹화 내 순위를 구할 수 없으면 NaN과 사유를 기재한다.
- `metrics/verification.json`은 기존 CSV와의 일치, 미확인 쌍의 A/B 동일성, 독립적으로 재계산한 오차·순위 지표, 그림 파일의 형식·해상도 검사 결과다.
