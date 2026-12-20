# Go2 속도 추종 보상과 소음 비용

[발표용 PPTX](go2_speed_cost.pptx)와 [PDF](go2_speed_cost.pdf)는 본문 2장과 부록 2장으로 구성했다. PPTX에서는 모델별 행을 이미지 단위로 옮길 수 있다.

## 학습 중 무엇이 바뀌었나

[1쪽](01_training.png)은 각 행의 좌우 그래프를 같은 PPO 반복 구간으로 확대했다. 기본 보행은 0–1,000회, QuietPaw는 추가 학습 10,000–10,800회, QPace는 75–600회다. [부록 A](03_full.png)에는 저장된 전체 기록이 있다. QuietPaw의 초기 10,000회 훈련 로그는 포함되지 않는다.

- 왼쪽은 TensorBoard의 `Episode_Reward/track_linear_velocity`다. 학습 때 적용한 가중치는 기본 보행 1.0, QuietPaw 1.5, QPace 1.0이다. 에피소드 길이와 명령 분포도 다르므로 이 값으로 모델별 성능 순위를 매기기 어렵다.
- 기본 보행은 별도 소음 제약이 없다. 착지 순간의 힘에 부과한 `Episode_Reward/soft_landing`의 절댓값으로 페널티 크기를 표시했다.
- QuietPaw와 QPace는 `soft_landing` 가중치가 0이다. 오른쪽은 정책 업데이트에서 별도 제약으로 쓰는 `Loss/noise_cost`다. QuietPaw는 접촉력과 착지 속도에 따른 0–1 비용, QPace는 예측 착지 소음 파워를 기준 파워(−52.2 dB)로 나눈 비율이다. 두 비용 모두 에피소드 보상에서 직접 차감한 양을 뜻하지 않는다.
- 51회 중심 이동평균은 확대하기 전에 계산했다. 기본 보행의 명령 범위 전환(5,000회)과 QPace 재개(4,501회) 경계를 넘지 않는다. 상단 숫자는 각 표시 구간 양 끝의 100회 산술평균이다. QPace의 소음 비용은 제약을 활성화한 300회 전에도 감소하며, 그래프만으로 제약 도입의 인과 효과를 분리할 수 없다.

## 같은 기준으로 비교하면 어떤가

[2쪽](02_by_speed.png)은 최종 정책, [부록 B](04_checkpoints.png)는 학습 시점별 정책을 비교한다. [기존 재평가 코드](../../go2_matlab/replay_checkpoints.py)로 저장한 MuJoCo 평지 직진 실험을 사용했다. 이전의 전진 속도·예측 dB 평가와는 별도의 실험이다.

- 명령은 0.50, 1.00, 1.25 m/s다. 정지 출발 후 10초(500스텝)를 집계했다. 시드는 42, QuietPaw 정숙도는 0.5, QPace 목표는 −52.2 dB다. 속도별 환경 수는 기본 보행·QuietPaw 각각 16개, QPace 32개다.
- 모든 정책에 같은 속도 보상과 QuietPaw 착지 비용을 적용했다. 속도 보상은 수평 속도 오차와 몸통의 수직 흔들림이 작을수록 1에 가깝다. 착지 비용은 접촉력과 착지 직전 하강 속도에서 구한 무차원 지표다. 이 지표를 마이크로 측정한 음압 또는 QPace의 학습 비용과 동일하게 해석할 수 없다.
- [집계 CSV](replay_summary.csv)의 `tracking`과 `noise_cost`는 환경별 시간 평균을 다시 평균한 값이다. `_sd`는 환경 간 표본 표준편차다. 기본 보행 0회 정책은 실패 후 재시작을 포함하며 표시한 최종 정책 세 개에서는 실패가 없었다.

## 재생성

저장소 루트에서 아래 명령을 실행한다. 기존 CSV와 NumPy, pandas, Matplotlib, 한글 글꼴이 필요하다. PowerPoint도 생성하려면 python-pptx를 설치한 뒤 `--pptx`를 붙인다.

```bash
python plots/go2_talk/plot_speed_cost.py --pptx
```
