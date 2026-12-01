# DiffImpact: 착지 한 번당 소음 예측

강화학습 소음 비용에 쓰기 위해, Go2 트롯 보행에서 **착지 한 번(대각 두 발 한 세트)마다 나는 소리**를 로봇 상태로 예측하는 모델입니다. DiffImpact(Clarke et al., CoRL 2021)의 미분 가능한 충격음 합성 구조를 바탕으로 했습니다. 학습은 실로봇 녹음으로 하고, 적용은 MuJoCo 착지 상태로 합니다.

RL에서 쓰는 형태(표 + torch 모듈)는 `src/locomotion_rl/go2_noise_aware/noise_model/`에 있습니다. 사용법은 그쪽 README를 보세요.

## 현재 모델

`runs/v1126_phys_nostoch_s{0,1,2}/model_feat.pt`: 시드 3개를 **앙상블(선형 에너지 평균)로** 씁니다. RL 표 `go2_noise_aware/noise_model/diffimpact_ensemble.pt`가 이 모델입니다(`runs/pipeline_v1126/phys_nostoch_ensemble.pt`와 같은 파일).

| 설정 | 값 |
|---|---|
| 데이터 | 실측 녹화 30개(11/18·11/20·11/26), 착지 세트 794개. 학습 24개(639세트) / 검증 6개(155세트) |
| 창 | 세트 첫 착지 기준 -20 ~ +80 ms. 로봇 상태는 실로봇 lowstate를 200 Hz로 줄여 사용 (MuJoCo 물리 스텝과 같음) |
| 입력 | 접촉 속도 v = −(착지 직전 10 ms 몸 기준 발 vz + 몸통 수직 속도). 특징 12개(`kin_body_imp`)를 만들지만 계산에는 이 둘만 씀 |
| 충격 크기 | A = √((m_다리 · (v/0.5))² + A0_다리²): 충격량-운동량 (α = 1 고정) + 하중 소리 |
| 접촉 시간 | τ = τ0_다리 · (v/0.5)^(−0.2): Hertz 접촉 시간 (β = 0.2 고정) |
| 소리 합성 | 펄스 sin^1.5 * 다리별 진동 모드 64개 * 반향 (원 DiffImpact 구성). **확률적 충격음 성분 없음** (`--no-stochastic`) |
| 배경 | 보행 중 착지 전 구간 + 모터 소음(11/18 NORMAL_07, 11/26 STOP·OFF)으로 측정해 고정, 학습하지 않음 |
| 학습 상수 | 다리별 m, τ0, A0 (12개) + 소리 생성 파라미터(진동 모드·반향) |
| 보상용 출력 | 착지 후 0~80 ms **A-가중** 기대 에너지 (배경 제외). 단위 dB re FS² (상대값). 실제 음압은 + 118 dB (잠정, 아래 "마이크 보정 상수 C") |

1차식 모드(특징 12개의 회귀, 2대역, 부호 제약, 자세 보정항)는 코드에서 제거했습니다. 실험 기록과 실행 폴더는 남아 있지만, 그 체크포인트는 더 이상 불러올 수 없습니다.

**검증** (학습에 쓰지 않은 녹화 6개, 세트 155개: 직진 1.0 v6, 직진 0.5 v3, 횡방향 v4, 회전 v5, 11/26 직진 0.7 v2, 11/26 횡방향 1.0 v2. 시드 3개 앙상블)

| 지표 | 현재 모델 (v1126, 확률적 성분 없음) | (참고) 확률적 성분 포함 | (참고) 이전 모델 (녹화 20개) | QuietPaw 비용 |
|---|---|---|---|---|
| A-가중 0~80 ms 레벨 MAE / 편향 | **0.92 / +0.01 dB** | 0.92 / −0.09 dB | 0.99 / −0.31 dB | – |
| RMSE / R² / 상관 | 1.17 dB / 0.65 / 0.81 | – | – | – |
| 녹화 내 순위 상관 (Spearman, 녹화 평균 제거) | 0.41 | 0.44 | 0.40 | **0.51** |
| 검증 스펙트럼 IS 손실 | 0.88 | **0.685** | – | – |
| MuJoCo 착지 적용: 녹화별 중앙값 상관 / 편향 | 0.86 / +1.4 dB (녹화 30개) | – | 0.92 / +1.2 dB (녹화 20개) | – |
| sport mode: MAE / 편향 / 녹화 내 순위 / 속도별 중앙값 상관 | **2.35 / −1.7 dB / 0.31** / 0.67 | 2.66 / −2.2 / 0.25 / 0.64 | 2.58 / −2.3 / 0.48 / 0.60 | 0.17 |
| sport mode, 접촉 속도 자르지 않음: 최대 과대 예측 | +7.0 dB | – | +6.8 dB | – |
| 방향 점검 (`check_directions.py`) | 통과 (하강 속도 −30% → −1.8 ~ −4.3 dB) | 통과 | 통과 | – |

- 같은 검증 세트로 비교했습니다(`eval_external.py --data data/touchdown_v1126`). 이전 모델 열은 녹화 20개로 학습한 `w100_200hz_body_physfix_1band_sign` 앙상블입니다.
- **범위 안 착지별 순위는 QuietPaw가 더 낫습니다**(0.51 vs 0.41). 이 모델은 같은 접촉 속도의 착지를 다리별로 같은 값으로 봅니다. 다른 보행(sport mode)에서는 반대입니다(0.31 vs 0.17).
- sport mode 녹화 내 순위는 시드에 따라 크게 흔들립니다(0.37 / 0.49 / −0.05). 착지별 순위보다 속도별 경향(0.67)이 안정적인 지표입니다.
- 그림: `runs/compare/figures/pred_vs_real_v1126/` (검증 녹화 시계열, 예측 vs 실측 산점도, 녹화별 지표 CSV; `plot_pred_vs_real.py`)

## 폴더 구조

```
extract_touchdowns.py      1. 착지 검출 + 세트 창 추출 (발 운동, 몸통 속도 추정, 토크 기반 접촉력, 소리)
make_pairs.py              2. 대각 쌍(FR+RL / FL+RR) 세트만 골라 [앞발, 뒷발] 순서로 정리
extract_motor_noise.py     3. NORMAL_07(보행 없음)에서 모터·배경 소음 추출
sync_audio.py              외부 녹화의 오디오–lowstate 동기 점검 (착지 기준 고역 포락선 상승 시점)
diffimpact_model.py        모델 (합성기, 손실, 보상용 기대 에너지)
train_diffimpact.py        학습 (식별 → 예측 → 레벨 보정) + 평가 + 기본 그림
check_directions.py        보상 전 점검: 부드러운 착지·느린 하강·느린 몸통 낙하가 조용해지는지
compare_runs.py            여러 실행을 같은 검증·시뮬 세트에서 비교 → runs/compare/<이름>.csv
pipeline.py                새 녹음 → 추출 → 동기화 점검 → 학습(여러 모드·시드) → 평가 → RL 표를 한 번에 (아래 "재현")
mujoco_noise_viewer.py     MuJoCo(mjlab 없이)에서 baseline 정책을 걷게 하고 착지마다 소음 예측 (GUI / headless / --dump)
eval_external.py           학습에 쓰지 않은 외부 녹화(sport mode 등)에 그대로 적용해 평가
export_noise_model.py      앙상블을 RL용 표로 내보냄 → go2_noise_aware/noise_model/diffimpact_ensemble.pt
validate_noise_model.py    RL 표 계산 = 원본 합성인지 검증 (세트 dB 차이)
validate_tracker.py        RL MuJoCo 입력 모듈 = 학습 특징 추출인지 검증 (녹화된 MuJoCo 세션 재생)
plot_waveforms.py          실측 vs 예측 파형·포락선
plot_stream_prediction.py  3초 연속 음향 예측 (실로봇·시뮬 상태 기반, 외부 데이터·클리핑 옵션)
plot_timing_analysis.py    대각 쌍 타이밍·발 속도와 소리의 관계
calibrate_existing.py      이미 학습된 실행에 레벨 보정 적용
plot_pred_vs_real.py       검증 녹화 실측 vs 예측 시계열·산점도 (MSE, RMSE, R²)
effective_mass.py          착지 자세별 발끝 수직 유효 질량 표 (phys_full 실험용)
data/                      (git 제외, 아래 "재현"으로 생성)
  raw_1126all/             현재 학습 녹음 묶음 (real_sim_rotation, real_sim_straight, real_sim_1118, real_sim_1126 링크)
  touchdown_v1126/         현재 학습 데이터: 100 ms 창, 실로봇 200 Hz, 녹화 30개
  touchdown_w100_200hz/    이전 학습 데이터 (녹화 20개)
  touchdown_w300_500hz/    300 ms 창, 500 Hz (배경소음 추정)
  touchdown_sport1104/     1104 sport mode 외부 평가 데이터 (sync/, eval*/ 결과 포함)
  motor_noise/             모터·배경 소음 조각 (noise_chunks_1126.npz = 11/18 NORMAL_07 + 11/26 STOP·OFF, 현재 모델)
runs/                      실행 폴더 (체크포인트·wav는 git 제외)
  compare/                 실행 비교표 (커밋)
```

체크포인트 규칙은 다음과 같습니다. `model_feat.pt`는 레벨 보정본, `model_feat_raw.pt`는 보정 전, `model_free.pt`는 1단계(식별) 결과입니다.

## 재현

`src/diffimpact/`에서 실행합니다. 현재 모델의 입력은 `data/raw_1126all/`(녹음 폴더 링크 묶음)입니다.

```bash
# 현재 모델 (v1126): 추출 → 동기화 점검 → 학습(시드 3, 시드마다 약 2~3분) → 평가 → RL 표
python3 pipeline.py --data-root data/raw_1126all \
  --datasets real_sim_rotation:lateral real_sim_straight:straight real_sim_1118:mixed real_sim_1126:mixed \
  --name v1126 --amp-modes phys_nostoch --motor-noise data/motor_noise/noise_chunks_1126.npz \
  --val-trials real_sim_straight/NORMAL_1.0_0.5_v6 real_sim_straight/NORMAL_0.5_0.5_v3 \
               real_sim_rotation/NORMAL_0.5_0.5_v4 real_sim_rotation/NORMAL_0.5_0.5_0.5_v5 \
               real_sim_1126/STRAIGHT_0.7_0.5_0.3_v2 real_sim_1126/LATERAL_1.0_0.5_0.3_v2 \
  --external data/touchdown_sport1104 --export
# → runs/v1126_phys_nostoch_s{0,1,2}/, runs/pipeline_v1126/{summary.md, phys_nostoch_ensemble.pt}
#   phys_nostoch_ensemble.pt(.json) 를 go2_noise_aware/noise_model/diffimpact_ensemble.pt(.json) 로 복사

# 실측 vs 예측 그림
R="runs/v1126_phys_nostoch_s0 runs/v1126_phys_nostoch_s1 runs/v1126_phys_nostoch_s2"
python3 eval_external.py $R --data data/touchdown_v1126 --name v1126_nostoch --out-name eval_new_v1126_nostoch
python3 plot_pred_vs_real.py --eval data/touchdown_v1126/eval_new_v1126_nostoch/external_v1126_nostoch.csv \
  --pairs data/touchdown_v1126/pairs_real.npz --run runs/v1126_phys_nostoch_s0 --out runs/compare/figures/pred_vs_real_v1126
```

아래는 단계를 스크립트별로 나눠 실행하는 방법입니다(이전 데이터 `src/sim_to_real_data/{real_sim, real_sim_straight}` 기준).

```bash
# 배경소음용 300 ms 창 (실로봇 원본 500 Hz)
python3 extract_touchdowns.py --pre 0.05 --post 0.25 --real-rate 0 --out data/touchdown_w300_500hz
python3 make_pairs.py --dir data/touchdown_w300_500hz
python3 extract_motor_noise.py

# 학습용 100 ms 창, 실로봇 200 Hz (기본값)
python3 extract_touchdowns.py && python3 make_pairs.py

# 개별 학습 (시드마다 약 2~5분, 2개 병렬 가능): α = 1, β = 0.2 고정이 기본값. 현재 모델은 --no-stochastic 추가
for s in 0 1 2; do
  python3 train_diffimpact.py --seed $s --out runs/w100_200hz_body_physfix_1band_sign_s$s
done
#  --no-stochastic  확률적 충격음 제외 (현재 모델),  --learn-exponents  α, β 다리별 학습,
#  --amp-mode phys_full --feature-set kin_body_imp_meff  Hertz 전체 식

# 평가·점검·그림
R="runs/w100_200hz_body_physfix_1band_sign_s0 runs/w100_200hz_body_physfix_1band_sign_s1 runs/w100_200hz_body_physfix_1band_sign_s2"
python3 compare_runs.py $R --name physfix
python3 check_directions.py $R --name physfix
python3 eval_external.py --data data/touchdown_sport1104 --clip --no-clip foot_vz_pre body_vz_pre \
  --out-name phys_eval/physfix_vzfree $R      # 접촉 속도를 자르지 않고 sport mode 평가
python3 plot_waveforms.py --run runs/w100_200hz_body_physfix_1band_sign_s0
python3 plot_stream_prediction.py --run runs/w100_200hz_body_physfix_1band_sign_s0

# RL용 내보내기 + 검증
python3 export_noise_model.py $R        # → go2_noise_aware/noise_model/diffimpact_ensemble.pt
python3 validate_noise_model.py $R      # 표 = 원본 합성 (세트 dB 중앙값 차이 < 0.3 dB, 상관 > 0.99)
python3 validate_tracker.py             # MuJoCo 입력 모듈 = 학습 특징 (녹화된 MuJoCo 세션 재생)

# 새 녹음 한 번에: 추출 → 동기화 점검 → 학습(phys × 시드 3) → 평가 → RL 표 (pipeline.py)
python3 pipeline.py --data-root /home/minseok/capstone/data --datasets 1126_raw:normal --name 1126 \
  --external data/touchdown_w100_200hz data/touchdown_sport1104 --export
#  --amp-modes phys_nostoch phys phys_learned phys_full   모드 여러 개 비교 (phys = 확률적 성분 포함, phys_full 은 RL 표 미지원)
#  --sync apply       동기 지연이 3 ms(--sync-tol)를 넘는 녹화에 지연 적용 후 재추출 (기본 check: 보고만)
#  --bounce-gap 0.03  sport mode처럼 착지 직후 튀는 보행,  --post-ms 30  재접촉 소리 제외
#  --val-trials ...   검증 녹화 직접 지정 (기본: 폴더·속도 묶음별 마지막 녹화 자동 선택)
#  --dry-run          명령만 출력,  --skip-extract / --skip-train  이어서 실행
# 결과: data/touchdown_<name>/, runs/<name>_<amp>_s<seed>/, runs/pipeline_<name>/summary.md (+ <amp>_ensemble.pt)

# 다른 데이터로 학습 (예: sport mode, 재접촉 제외 창 30 ms)
python3 train_diffimpact.py --seed 0 --out runs/w30_sport_body_phys_1band_sign_s0 --data data/touchdown_sport1104 \
  --noise-data data/touchdown_sport1104/pairs_real.npz --post-ms 30 \
  --val-trials 1104_raw/0.2_5 1104_raw/0.4_5 1104_raw/0.6_5 1104_raw/0.8_7 1104_raw/1.0_7
```

**sport mode 외부 평가 (1104):**

```bash
python3 extract_touchdowns.py --data-root /home/minseok/capstone/data --datasets 1104_raw:sport \
  --out data/touchdown_sport1104 --bounce-gap 0.03
python3 make_pairs.py --dir data/touchdown_sport1104
python3 sync_audio.py --data-root /home/minseok/capstone/data --datasets 1104_raw:sport \
  --pairs data/touchdown_sport1104/pairs_real.csv --out data/touchdown_sport1104/sync
python3 eval_external.py $R --data data/touchdown_sport1104 --name body_tau --clip
python3 plot_stream_prediction.py --run runs/w100_200hz_body_tau_1band_sign_s0 --data data/touchdown_sport1104 \
  --raw /home/minseok/capstone/data --recordings 1104_raw/0.2_1 1104_raw/0.6_2 1104_raw/1.0_2 --clip \
  --out data/touchdown_sport1104/eval_clip
```

## 데이터

**녹화 (현재 모델):** 같은 RL 보행 정책(model_34997)을 실로봇과 MuJoCo에서 동시에 실행한 기록 30개입니다. 착지 세트는 실측 794개, MuJoCo 720개입니다.
- 직진: real_sim_straight 9개(0.5·0.7·1.0 m/s) + real_sim NORMAL_01·04(11/18)
- 횡방향: real_sim_rotation NORMAL_0.5_0.5_v1~v4
- 제자리 회전: real_sim_rotation NORMAL_0.5_0.5_0.5_v1~v5
- 11/26 (real_sim_1126): STRAIGHT 0.5·0.7·1.0 m/s, LATERAL 1.0 m/s 두 종류, 각 2개씩 10개. 정책은 같고 몸체 이동 속도만 다릅니다.
- 모터·배경 소음 전용(착지 없음): 11/18 NORMAL_07, 11/26 STOP·OFF
- 11/18 NORMAL_01·04·07은 원격 저장소에서 지워져(커밋 372760b) `data/raw_restored/real_sim_1118/`에 git 기록(a111550)에서 복원해 씁니다.
- 동기화: 11/26 STRAIGHT_0.5_0.5_0.3_v2에서 9.1 ms 지연이 측정됐지만(기준 3 ms) 적용하지 않았습니다.

이전 모델(`w100_200hz_*`)은 11/26 녹화를 뺀 20개(세트 543개)로 학습했습니다.

**착지 검출:** 발 센서 `ls_ff`를 다리별 히스테리시스로 판정합니다.
- 공중 기준값 `air`: 실로봇은 파일·다리별 5 백분위수, 시뮬은 고정값 (8, 10, 12, 9)
- 접지·공중 판정: `air + 10`을 넘으면 접지, `air + 4` 아래면 공중
- 유효 조건: 착지 전 60 ms 이상 공중, 착지 후 40 ms 이상 접지
- 착지 시각: 힘이 `air + 2`를 넘어 오르기 시작한 첫 샘플
- 결과 (이전 데이터 20개 기준): 실로봇 착지 1108개 → 세트 543개, 시뮬 착지 934개 → 세트 464개
- `--bounce-gap`: 착지 직후 30 ms 안에 떨어졌다 다시 닿는 튐을 같은 입각기로 봅니다. sport mode 뒷발용이고, 기본값 0이라 학습 데이터에는 영향이 없습니다.

**대각 쌍 세트:** 80 ms 안의 착지를 한 묶음으로 보고, 대각 두 발이 한 번씩 닿은 것만 씁니다. 첫 착지가 세트 시각 0입니다.

**200 Hz:** 실로봇 lowstate를 5 ms 틱마다 최신 값으로 줄입니다(sample-and-hold, MuJoCo와 같음). 착지 전 10 ms 평균 등은 1 kHz 격자로 보간해서 계산합니다.

**특징 정의** (모두 중력 정렬 좌표, Unitree 다리 순서 FR, FL, RR, RL)

| 특징 | 계산 |
|---|---|
| foot_v{x,y,z}_pre | 몸 기준 발 속도 R(J·dq + ω×p), 착지 전 -1 ~ -10 ms 평균. URDF 발 = calf 끝 0.213 m = MuJoCo foot site |
| foot_{x,y,z} | 착지 순간 몸체 좌표 발 위치 |
| body_vz_pre | 몸통 수직 속도. 반대 대각 쌍의 입각 발이 미끄러지지 않는다고 보고 −평균(몸 기준 발 vz). 실로봇에 선속도 센서가 없어 추정 (MuJoCo 정답 대비 r 0.95, 편향 -0.01 m/s) |
| log_grf_impulse20 | 토크 기반 접촉력 F = −J⁻ᵀτ의 수직 성분, 착지 후 0~20 ms에서 착지 전 평균을 뺀 적분의 로그 |
| cmd_{vx,vy,wz} | 착지 순간 속도 명령 (sport mode는 녹화 meta, 이동 구간만) |
| is_second | 세트 안에서 대각 짝보다 늦게 닿음 |

## 모델

```
소리(t) = Σ_i [펄스_i(A_i, τ_i) * 모달응답_다리] * 공간응답     결정적 충격음 (원 DiffImpact)
        + 배경소음                                                측정값으로 고정
       (+ Σ_i A_i² · g_다리 · S(f) · e(t − t_i)                   확률적 충격음: 선택 사항, 현재 모델은 없음)
```

| 구성 요소 | 설명 |
|---|---|
| 펄스 | Hertz형 sin^1.5, 면적 = A_i, 폭 = τ_i. 시각 = 착지 검출 시각 + 다리별 지연(학습) |
| 모달 응답 | 감쇠 사인파 64개. 주파수·감쇠는 공유, 이득은 다리별 |
| 공간 응답 | δ + 50 ms 학습 꼬리 |
| 확률적 충격음 (선택) | 현재 모델은 쓰지 않음(`--no-stochastic`). 쓰면 결정적 성분과 같은 A를 공유하고 스펙트럼 S(f)는 고정. 근거 문헌이 없는 우리 설계라 뺐고, 빼도 dB 정확도는 같았음(실험 기록의 v1126 재학습) |
| 배경소음 | 1 kHz 위는 모터 소음(11/18 NORMAL_07 + 11/26 STOP·OFF), 아래는 보행 중 착지 전 구간으로 측정해 고정 |
| 손실 | STFT 파워(128~1024)를 로그 간격 대역(40 Hz~20 kHz, 옥타브당 6개)으로 합산한 뒤 Itakura-Saito 발산 |

### 단계별 학습과 식

전체 흐름은 다음과 같습니다.

```
[0. 데이터]   실로봇 lowstate(200 Hz) + 마이크(48 kHz) → 착지 검출 → 대각 세트별 −20~+80 ms 소리, 착지 특징 12개
[1. 식별]     세트마다 충격 크기 자유 변수 → 소리 생성 파라미터(진동 모드·반향) 학습
[2. 예측]     충격 크기·접촉 시간 = 충돌 물리 법칙(접촉 속도) 의 다리별 상수 학습
[3. 레벨 보정] 공통 상수 δ 하나
[4. 내보내기]  RL용 표 K(Δ, τ) 미리 계산 → go2_noise_aware/noise_model/*.pt
[5. RL 사용]   E = A²·K(Δ, τ), 정책 스텝마다 에너지 합 → dB
```

#### 공통: 소리 생성 식 (모든 단계에서 같음)

```
펄스          f_i(t) = A_i / (0.556·τ_i) · sin^1.5( π(t − t_i)/τ_i ),  t_i < t < t_i + τ_i     (Hunter–Reed 근사)
착지 시각      t_i = 힘센서 착지 시각 + shift_다리
진동 모드      h_다리(t) = Σ_k g_다리,k · e^(−d_k t) · sin(2π f_k t),  k = 1..64
결정적 충격음  y(t) = [ Σ_i f_i(t) * h_다리i(t) ] * r(t),   r = δ + 50 ms 학습 꼬리        (*: 합성곱)
배경 소리      N(f)  (측정값, 학습 안 함)
확률적 충격음  기대 파워 P_s(f, t) = Σ_i A_i² · g_s,다리i · S(f) · e(t − t_i)   (선택. 현재 모델은 P_s = 0)

모델 스펙트로그램  P(f, frame) = |STFT(y)|² + Σw²·[ N(f) + P_s(f, frame 시각) ]
손실 (IS 발산)    mean[ P_녹음/P − log(P_녹음/P) − 1 ]
                 STFT 128/256/512/1024점 (hop = n/4), 파워를 로그 대역(40 Hz~20 kHz, 옥타브당 6개)으로 합산 후 비교, 해상도 평균
```

- **IS 발산을 쓰는 이유:** 배경 소음(과 확률적 성분)은 평균이 P인 랜덤 파워(지수분포)이고, 그 음의 로그우도가 IS 발산입니다. 로그 L1은 중앙값(−1.6 dB)에 맞춰져 레벨이 낮게 치우칩니다.

#### 0단계: 데이터

| 단계 | 식·기준 | 스크립트 |
|---|---|---|
| 착지 검출 | 힘센서 > 공중값 + 10, 직전 60 ms 이상 공중값 + 4 아래, 이후 40 ms 이상 + 4 위 유지, 시각은 공중값 + 2를 넘기 시작한 샘플 | `extract_touchdowns.py` |
| 세트 | 대각 짝(FR+RL, FL+RR)이 80 ms 안에 닿으면 한 세트 | `make_pairs.py` |
| 특징 | 착지 직전 10 ms 발 속도(몸 기준, 중력 좌표), 발 위치, 명령, 몸통 수직 속도(반대 대각 입각 발로 추정), 토크 기반 충격량, 두 번째 발 여부 (아래 "특징" 표) | `train_diffimpact.load_pairs` |
| 정규화 | z = (x − μ)/σ, μ·σ는 학습 세트 (is_second는 정규화 안 함) | `train_diffimpact.py` |
| 배경 소리 | 1 kHz 아래: 보행 중 착지 전 −20~−10 ms 구간 PSD, 1 kHz 위: 모터 소음 PSD(`--motor-noise`, 현재 noise_chunks_1126.npz), 700~1400 Hz에서 로그 주파수로 교차 | `measured_noise` |

#### 1단계: 식별 (`--steps-free`, 기본 3000 스텝)

**학습하는 것**

| 파라미터 | 개수 | 식에서의 위치 | 초기값 |
|---|---|---|---|
| 세트·발별 충격 크기 log A (자유 변수) | 학습 세트 × 2 | A_i | 0, 이후 모달 이득을 실측 0~80 ms 에너지에 맞춰 크기 보정 (`calibrate`) |
| 세트·발별 시각 미세조정 | 학습 세트 × 2 | t_i (±JITTER_MAX) | 0 |
| 모드 주파수 f_k, 감쇠 d_k | 64 + 64 (다리 공통) | h_다리 | 60 Hz~16 kHz 로그 간격, 감쇠 4~80 ms |
| 모드 이득 g_다리,k | 4 × 64 | h_다리 | 정규분포 |
| 반향 꼬리 | 2,399 | r(t) | 0 |
| 다리별 시간 이동 shift | 4 | t_i | −4 ms |
| 접촉 시간 τ_다리 (상수) | 4 | 펄스 폭, τ = 0.3 ms + 19.7 ms·sigmoid(τ_raw) | 3 ms |
| (확률적 스펙트럼 S(f)) | 1,025 | P_s | 학습 녹음 파워 중앙값 ÷ ln2. 현재 모델(`--no-stochastic`)에는 없음 |
| (확률적 다리별 크기 g_s) | 4 | P_s | 1. 현재 모델에는 없음 |
| (확률적 시간 포락선 e(t)) | 10 (−10~+80 ms, 10 ms 간격, softplus) | P_s | 착지 후 40 ms 감쇠. 현재 모델에는 없음 |

**설정:** Adam + OneCycle, 기본 lr 1e-2. 모드 주파수는 lr × 0.2, 자유 변수는 lr × 5. 배치 48, 그래디언트 클리핑 5, 반향 꼬리 L2 1e-3.

이 단계는 원 DiffImpact의 "녹음에서 충격을 역으로 찾는" 구조와 같습니다. 여기서 정해진 소리 생성 파라미터가 2단계로 넘어갑니다.

#### 2단계: 예측 (`--steps-feat`, 기본 2000 스텝)

자유 변수 대신 로봇 상태로 충격 크기 A와 접촉 시간 τ를 충돌 물리 법칙으로 계산합니다. 방식은 `--amp-mode`로 고릅니다(1차식 모드는 제거).

**(a) 물리 법칙 (`--amp-mode phys`, 기본. 현재 RL 표는 여기에 `--no-stochastic`)**

```
v     = max( −(foot_vz_pre + body_vz_pre), 0.001 )          [m/s], 정규화를 풀어 원 단위로 계산
A     = √( (m_다리 · (v/0.5)^α)² + A0_다리² )              충격량-운동량 + 하중 소리
τ     = clamp( τ0_다리 · (v/0.5)^(−β), 0.3 ms, 20 ms )      Hertz 접촉 시간
α, β  = 1, 0.2 고정 (--phys-fix, 기본).  --learn-exponents: α = 1 + 0.5·tanh(·) ∈ [0.5, 1.5], β = 0.2 + 0.15·tanh(·) ∈ [0.05, 0.35]
τ0    = 0.3 ms + 19.7 ms · sigmoid(τ_raw,다리)  (1단계 τ 상수에서 이어 학습)
```

| 파라미터 | 개수 | 초기값 |
|---|---|---|
| log m_다리 (= feat_b) | 4 | 1단계 자유 변수 다리별 평균 − α·평균 log(v/0.5) |
| log A0_다리 | 4 | log m − 1.5 |
| τ0_다리 | 4 (1단계 τ_raw) | 1단계 값 |
| (α_다리, β_다리) | (4 + 4) | `--learn-exponents`일 때만, 이론값에서 시작 |

**(b) Hertz 전체 식 (`--amp-mode phys_full --feature-set kin_body_imp_meff`, 실험)**

```
m_eff = 1 / (J_z(q) M(q)⁻¹ J_z(q)ᵀ)                        착지 자세의 발끝 수직 유효 질량 (effective_mass.py 표, 학습 아님)
A     = √( (c_다리 · m_eff · v)² + A0_다리² )               충격량 = m_eff v (1+e), (1+e)·마이크 감도는 c 에 흡수
τ     = clamp( 2.87 · (m_eff² / (R · E*_다리² · v))^(1/5), 0.3 ms, 20 ms )    R = 0.022 m (--foot-radius)
학습:  log c_다리, E*_다리, A0_다리 (12개)
```

**공통 설정:**
- 소리 생성 파라미터(1단계 표)도 lr × 0.3으로 계속 조정합니다.
- 충격 크기·접촉 시간 상수는 lr × 0.3 × 2입니다.
- 매 100스텝마다 검증 녹화의 IS를 기록합니다.

#### 3단계: 레벨 보정 (`--no-level-cal`로 끔)

```
log A ← log A + δ     (phys는 log m과 log A0 모두에 δ)
δ: 학습 세트에서 mean(예측 A-가중 0~80 ms dB − 실측) = 0 이 되도록 이분법 14회, 범위 ±2
```

학습하는 것은 δ 하나입니다. IS 손실은 과소 예측 벌점이 커서 모델이 크게 예측하는 쪽으로 치우치는데(시드마다 +0.5~+2.3 dB), 이를 바로잡습니다. 착지 간 순서는 바뀌지 않습니다.

#### 4단계: RL용 내보내기 (`export_noise_model.py`, 학습 없음)

```
K_다리(Δ, τ) = 크기 1 펄스(짝 발 없음, 세트 안 시각 Δ, 폭 τ)의 A-가중 0~80 ms 기대 에너지 (결정적 성분, 배경 제외. 확률적 성분이 있으면 포함)
              Δ: 0~80 ms, 2.5 ms 간격 33점 / τ: 0.3~20 ms, 등비 128점, 모델·다리별
E_발 = A² · K_다리(Δ, τ)      (결정적 파형 ∝ A 이므로 정확. 두 발 간섭항만 무시)
```

- **저장하는 것:**
  - 모델별 μ, σ, 입력 범위(1~99 백분위)
  - 충격 크기·τ 상수 (log m, τ0, A0, α, β)
  - ln K 표
  - 학습 실측 착지의 발별 예측 dB 백분위(db_ref)
- **검증:** `validate_noise_model.py`로 표 계산이 원래 합성과 맞는지 봅니다(기준: 세트 dB 중앙값 차이 < 0.3 dB, 상관 > 0.99). 현재 모델은 다음과 같습니다.

  | 데이터 | 표 − 원본 (중앙값) | 상관 | 판정 |
  |---|---|---|---|
  | 실로봇 (v1126) | −0.08 dB | 0.995 | 통과 |
  | MuJoCo (v1126) | −0.08 dB | 0.995 | 통과 |
  | sport mode | −0.19 dB | 0.961 | 상관 미달 |

  두 발이 5 ms 안에 거의 동시에 닿으면 차이가 커집니다(−0.23 dB, 15 ms를 넘으면 −0.09 dB). 확률적 성분이 없으면 원본 합성에서 두 발의 진동 모드가 서로 간섭하는데, 표는 에너지를 더하기 때문입니다. sport mode는 동시 착지가 많고 세트 dB 범위가 7 dB로 좁아 상관이 낮게 나왔습니다. 확률적 성분이 있던 표는 세 데이터 모두 통과했습니다(차이 −0.07 dB 안팎).

#### 5단계: RL 사용 (`go2_noise_aware/noise_model`, 학습 없음)

```
MuJoCo 물리 스텝(5 ms)마다: 착지 추적 → 착지 후 20 ms에 특징 12개 확정
정책 스텝(20 ms)마다:       확정된 발 i마다 E_i = A_i²·K(Δ_i, τ_i) (앙상블 3개 선형 평균)
                           스텝 dB = 10·log10( Σ_i E_i ),  착지 없으면 -inf
입력 범위: 접촉 속도를 자르지 않음 (물리 법칙으로 외삽)
```

**평가 지표**
- **레벨:** 예측에 소음을 8번 샘플링해 더한 뒤 dB를 평균합니다. 실측 한 번의 실현값과 같은 통계입니다.
- **녹화 내 순위 상관:** 녹화 평균을 뺀 Spearman 상관입니다. 보상에 중요한 상대 비교 성능을 봅니다.
- **시뮬 적용:** 녹화별 중앙값을 비교합니다. 보행 위상이 달라 착지끼리는 짝지을 수 없기 때문입니다.
- **방향 점검:** 학습 평균 상태에서 접촉력 -30%, 하강 속도 -30%, 몸통 낙하 -30%로 바꿨을 때 A-가중 에너지가 커지면 실패입니다.

## 물리 상수: 탄성계수·반발계수·바닥·마이크 보정

### 원래 식에서 두 상수가 들어가는 곳

```
유효 탄성계수   1/E* = (1−ν²_고무)/E_고무 + (1−ν²_바닥)/E_바닥     (콘크리트 위 고무: E* ≈ E_고무/(1−ν²_고무))
최대 눌림       δ_max = ( 15·m_eff·v² / (16·E*·√R) )^(2/5)
최대 접촉력     F_max = (4/3)·E*·√R·δ_max^(3/2)                    ∝ v^(6/5)
접촉 시간       τ = 2.94·δ_max / v = 2.87·( m_eff² / (R·E*²·v) )^(1/5)   ∝ v^(−1/5),  E*^(−2/5)
충격량          J = m_eff·v·(1 + e)                                  ∝ v
```

- **E\*:** 접촉 시간을 정해 펄스 폭, 곧 고주파 비중을 바꿉니다.
- **e:** 모든 착지의 충격량에 같은 배율(1+e)을 곱합니다.
- **Hertz 이론과 반사인 펄스는 완전 탄성(e = 1)을 가정합니다.** 실제로 e < 1이면 충격량이 (1+e)/2배가 됩니다(e = 0.5면 −2.5 dB).

### 이 모델은 두 상수를 측정하지 않는다

원 DiffImpact도 재질 상수를 측정하지 않고, 녹음에서 충격의 크기와 지속 시간을 추정(identification)합니다. 이 모델은 같은 원리로 두 상수의 효과를 **다리별 묶음 상수**로 녹음에서 학습합니다.

```
A = √( (m′·(v/0.5))² + A₀² )      m′ = m_eff·(1+e)·(마이크 감도)…           ← e 포함
τ = τ₀·(v/0.5)^(−0.2)             τ₀ = 2.87·(m_eff²/(R·E*²·0.5))^(1/5)        ← E*, m_eff, R 포함
```

- **학습 방식 (합성으로 분석):** v로 A·τ를 계산해 소리를 합성하고, 녹음 스펙트럼과의 IS 손실을 줄이도록 m′, τ₀, A₀를 맞춥니다. E\*, e는 식에 따로 나타나지 않습니다.
- **크기와 접촉 시간이 구분되는 이유:**
  - A는 전체 크기를, τ는 스펙트럼 모양(약 1/τ 위 고주파 감쇠)을 바꿉니다.
  - 진동 모드는 모든 착지가 공유하므로, 착지별 "크기"와 "고주파 비중" 차이가 A와 τ로 나뉩니다.
  - 다만 τ₀와 고주파 공진 모드 사이에는 약간의 대체 관계가 남습니다.
- **측정이 필요 없는 이유:**
  - 실제 바닥에서 녹음한 소리에 맞추므로 실제 e, E\*의 효과가 m′, τ₀에 들어갑니다.
  - 소리에서는 항상 이 묶음으로만 나타나서, 따로 측정해도 예측이 바뀌지 않습니다.
  - 정책이 바꾸는 속도 의존성은 이론 지수(1, 0.2)가 정합니다.
- **실제 dB도 두 상수 없이 됩니다.** 남은 단위 차이는 마이크 감도뿐이라 보정 상수 C 하나로 변환합니다(아래).

### 데이터에서 역산·계산한 값 (해석용)

| 값 | 방법 | 결과 | 주의 |
|---|---|---|---|
| 유효 탄성계수 E\* | 이전 모델의 학습된 τ₀(3.4~4.8 ms; 현재 모델은 2.7~3.1 ms라 E\*가 더 크게 나옴)를 τ₀ = 2.87·(m²/(R·E\*²·0.5))^(1/5)로 역산. m = 0.8 kg(관성 행렬, 기본 자세, 관절 자유 가정), R = 0.022 m (go2.xml) | 67~160 MPa | 고무 문헌값 2~10 MPa보다 큼. 충격 순간 유효 질량이 더 작거나, 고무 점탄성(충격 시 2~3배 딱딱), 또는 고주파가 접촉 외 원인(구조 진동·덜걱거림)에서 올 가능성. "녹음이 요구하는 유효 접촉 강성"으로 해석 |
| 〃 (phys_full 학습) | τ = 2.87·(m_eff²/(R·E\*²·v))^(1/5), m_eff는 착지 자세마다 계산(0.54~0.98 kg), E\*를 다리별 학습 | 73~126 MPa | 위와 같음 |
| 겉보기 반발계수 | 로봇 상태(소리 아님): 바닥 기준 발 vz = 몸 기준 발 vz + 몸통 vz. e = (착지 후 3~25 ms 최대 상승 속도) / (착지 전 −10~−1 ms 평균 하강 속도), 하강 > 0.15 m/s 착지만 | RL 보행 0.05, sport 0.29 | 다리 관성·PD 제어·체중이 섞인 값이고 고무 재료값이 아님. 데이터가 5 ms 간격이라 충격 중 변화는 보이지 않음 |
| 재료 반발계수 e | 녹음으로는 불가 (m′에서 마이크 감도와 곱해짐) | – | 측정하려면 낙하 시험 (아래) |

겉보기 반발계수 차이(0.05 vs 0.29)는 sport mode에서 하중 소리 A₀가 크고 α가 작게 학습된 것과 맞물립니다. sport 제어기는 착지 직후 발이 튀어 재접촉 소리가 생깁니다.

### 측정하려면 (검증·해석용, 모델에는 필요 없음)

| 상수 | 방법 |
|---|---|
| e | **튀는 소리 간격:** 발 고무를 떨어뜨려 녹음, e = (t₃−t₂)/(t₂−t₁)<br>**로봇 다리 낙하:** 몸통 고정, 보행 PD 게인, 3/6/10 cm, lowstate로 직후/직전 발 속도 비 |
| E | 경도계(Shore A → Gent 식, 정적값)<br>누름 시험(F = (4/3)·E\*·√R·δ^1.5 맞춤, 정적값)<br>**접촉 시간 직접 측정 (권장):** 다리 낙하 녹음의 첫 펄스 폭 또는 스펙트럼 첫 영점(≈ 1.5/τ), 가속도계 → 동적 E\*, 높이별로 β 확인 |

다리 낙하 한 번으로 e, 동적 E\*, β와 한 발 착지 소리(발별 분리 검증)를 함께 얻습니다.

### 바닥이 여러 개라면

학습된 m′, τ₀, A₀와 반향은 **녹음한 바닥(실험실 콘크리트) 하나**의 값입니다. 다른 바닥에서는 다음이 바뀝니다.

| 바뀌는 것 | 영향 |
|---|---|
| 접촉 강성 E\* | 카펫·고무 매트처럼 바닥이 무르면 E\*가 작아져 접촉 시간이 길어지고 고주파가 줄어듦 |
| 반발계수 e | 무른 바닥일수록 작아져 충격량·소리가 줄어듦 |
| 바닥 자체 소리 | 나무 마루처럼 바닥이 울리면 추가됨 (콘크리트는 거의 없음) |
| 공간 반향 | 방이 바뀌면 달라짐 |

| 방법 | 절차 | 비고 |
|---|---|---|
| **A. 바닥별 짧은 녹음 (권장)** | 바닥마다 1~2분, 속도 몇 가지로 보행을 녹음합니다(`pipeline.py`). 로봇 쪽(진동 모드)은 공유하고 바닥별 m′, τ₀, A₀(와 반향)만 다시 맞춥니다. | 재질 측정 불필요. 바뀌는 상수가 적어 녹음이 적어도 됨 |
| B. 물리 비율로 옮기기 | 새 바닥의 E_바닥, e를 측정하거나 문헌값으로 넣어 τ₀ ∝ E\*^(−2/5), m′ ∝ (1+e)로 조정 | 바닥 자체 소리·반향은 반영 못 함 |
| C. 무시 | 지금 모델을 그대로 사용 | 바닥별 절대 레벨이 틀림 |

RL에 적용할 때는 바닥 종류별 상수 표를 두고, MuJoCo 지면의 마찰·접촉 강성(solref/solimp)도 같은 바닥 종류에 맞춥니다. 정책이 바닥 종류를 관측할지도 결정해야 합니다.

### 마이크 보정 상수 C (실제 dB)

```
dB_SPL(A) ≈ dB_모델 + C,   C ≈ 118.0 dB  (잠정, ±1~3 dB)
  Sens Factor (교정 파일 src/db_collector/7208479.txt 첫 줄) = −0.343 dB
    = 94 dB SPL 교정기, 입력 볼륨 최대(디지털 +24 dB), 내부 게인 18 dB 기준 RMS dBFS (풀스케일 사인 = −3.01, 이 모델 단위와 같음)
  리눅스 ALSA 최대(0 dB)는 +24 dB 디지털 게인이 없음 → C = 94 − (−0.343 − 24) = 118.3 dB
  교정 파일 주파수 응답 보정 (A-가중 착지 소리) −0.3 dB → 118.0 dB
    0° 파일(7208479.txt, 정면 입사) 기준. 90° 파일(7208479_90deg.txt)로는 −0.06 dB → 118.3 dB.
    마이크는 앞을 향하고 발은 아래·옆뒤라 물리적으로는 90° 파일이 더 맞음 (차이 0.2 dB, 불확실성 안)
  독립 검증: 제조사 사양 최대 133 dB SPL − 내부 게인 18 dB + 3.01 = 118.0 dB
```

- **조건:** 로봇 ALSA `Mic Capture Volume` 127(0 dB)를 확인했고(asound.state 2023-11 이후 변경 없음, 녹음 간 배경 레벨 차이 없음), UMIK-1 내부 게인은 18 dB(기본)로 가정합니다.
- **확정 방법:** 교정기나 소음계와 동시 측정. 노트북에서 해도 됩니다(USB 디지털 마이크, ALSA 127, `arecord -D plughw:CARD=UMIK1,DEV=0 -f S16_LE -r 48000`).
- **값의 의미:** 마이크 위치(발에서 앞 약 0.43 m, 뒤 약 0.56 m)의 소리입니다. MuJoCo 착지는 실측보다 약 +2.5 dB 크게 예측됩니다.
- **RL 모듈:** `db_spl` 출력으로 제공합니다(`SPL_OFFSET_DB`). RL 학습(상대 비교)에는 필요 없습니다.

## 실험 기록

### 창·입력·해상도 (0~40 ms 레벨 기준, 이전 기준 모델까지)

| 실험 | 바꾼 점 | 결과 | 결론 |
|---|---|---|---|
| `diffimpact_v3` / `_nostoch` | 확률적 충격음 추가 / 제외 | 검증 IS 0.807 vs 0.849 | 당시 채택. v1126에서 다시 비교해 제외(아래 v1126 재학습) |
| `diffimpact_v4` | 배경소음 측정값 고정 | 학습된 소음이 5 dB 부풀던 문제 해결 | 고정 |
| `diffimpact_v5` | 로그 간격 대역 손실 (300 ms 창) | 레벨 MAE 1.57 dB, 상관 0.82 | 기준 |
| `w100_kin*` | 창 -20 ~ +80 ms | MAE 1.55 dB로 같음, 50–200 Hz 오차 증가 | 착지당 예측에는 충분 |
| `w100_kin_grf*` | + 토크 기반 접촉력 | MAE 1.37 dB, 시뮬 녹화 상관 0.26 → 0.46 | 채택 |
| `w100_200hz_kin_grf*` | 실로봇 200 Hz | 시뮬 녹화 상관 0.56 → 0.73 | MuJoCo 적용에 유리 |
| 레벨 보정 | 학습 세트 편향 0 | 시드 간 편향 편차 ±0.88 → ±0.29 dB | 자동 적용 |

### 보상 방향을 맞추는 실험 (A-가중 0~80 ms 기준, 시드 3개)

| 실행 | 바꾼 점 | MAE | 녹화 내 순위 | 시뮬 상관 | 방향 점검 |
|---|---|---|---|---|---|
| `kin_grf` | 상승폭 + 충격량 | – | – | – | 실패 (두 특징 상관 0.94, 부호가 반대로 갈림) |
| `kin_imp` (2대역) | 충격량만, 저·고주파 크기 따로 | 0.89 | 0.45 | 0.73 | 실패 |
| `kin_imp_1band` | 1대역 | **0.81** | **0.56** | **0.77** | 실패 (FL·RR 부드러운 착지 +1~1.8 dB) |
| `kin_imp_1band_shw` | 다리 공통 가중치 | 0.88 | 0.43 | 0.80 | 실패 (+0.7 dB, 충격량 가중치 음수) |
| `kin_imp_1band_sign` | 부호 제약 | 0.85 | 0.52 | 0.64 | 통과 (충격량 가중치 → 0) |
| `kin_imp_1band_shw_sign` | 다리 공통 + 부호 제약 | 0.91 | 0.42 | 0.77 | 통과 |
| `body_1band_sign` | + 몸통 vz, − 발 속력(중복) | 0.87 | 0.53 | 0.60 | 통과 |
| **`body_tau_1band_sign`** | + τ(발 하강 속도) | 0.85 | **0.55** | 0.64 | **통과 (현재)** |
| `body_stau_1band_sign` | + 확률 성분 스펙트럼도 τ에 묶음 | 0.87 | 0.54 | 0.55 | 통과, 성능 하락 |

**이 실험들에서 나온 사실**
- **충격량과 발 하강 속도는 거의 같이 움직입니다**(상관 +0.82, 녹화 안에서도 +0.74). 그래서 지금 데이터로는 접촉력 효과를 따로 추정할 수 없고, 부호 제약을 걸면 충격량 가중치가 0이 됩니다. 발 속력과 발 vz도 중복이었습니다(VIF 22). 그림: `runs/compare/figures/collinearity.png`
- **발 하강 속도의 94%는 다리 뻗기에서 나옵니다.** 몸통 낙하는 수 cm/s이고 둘은 독립적입니다(상관 -0.10). 몸통 낙하는 발 vz와 별개로 소리를 키웁니다(편상관 -0.24). 충격량은 둘을 넣고 나면 추가 설명력이 없습니다.
- **τ(발 하강 속도)는 맞는 방향으로 학습됩니다**(빠를수록 짧음). 변화 폭은 4~15%로 Hertz 예측(23%)보다 작습니다. 이 효과로 FL·RL에서 느린 하강의 A-가중 감소가 무가중보다 0.4~0.5 dB 큽니다.
- **확률 성분을 펄스 스펙트럼에 묶으면** τ 변화가 고주파를 너무 크게 움직여, 데이터가 τ 민감도를 오히려 줄입니다. 확률적 충격음은 접촉 펄스 모양에 덜 의존하는 것으로 보입니다.
- **다리별 차이:** 실로봇 FL·RL 하강 속도가 시뮬의 0.72~0.76배로 왼쪽 다리가 느립니다(왼쪽 모터 문제 의심). 다리 공통 가중치는 이 차이를 지우지 못하고 성능만 떨어뜨렸습니다.

### sport mode 적용 (1104, `data/touchdown_sport1104/`)

- **동기화:** 착지 기준 2~8 kHz 포락선의 상승 시작이 real_sim과 ±3 ms 안에서 같아 보정하지 않았습니다. 빠른 보행에서 처음 측정된 +5~29 ms 지연은 첫 상승이 작고 +30~40 ms에 더 큰 소리가 오는 데서 생긴 착시였습니다. 그림: `sync/curves_by_speed.png`
- **추출:** 뒷발이 착지 직후 튀었다 다시 닿아 `--bounce-gap 0.03`으로 묶었습니다. 녹화 29개, 착지 6,294회, 세트 3,147개입니다.
- **결과** (입력 클리핑 적용)

  | 지표 | 값 |
  |---|---|
  | 녹화 내 순위 상관 | 0.57 (QuietPaw 0.17) |
  | 세트 상관 | 0.54 |
  | 편향 | -3.6 dB |

- **입력 클리핑이 필수인 이유:** 클리핑 없이는 0.2 m/s의 몸통 vz(z = -4)를 외삽해 최대 20 dB까지 과대 예측했고, 세트 상관이 0.36이었습니다.
- **과소 예측의 원인**
  - 느린 sport 보행은 첫 충격 자체가 큽니다(0~25 ms에서 -3 dB).
  - 빠른 sport 보행은 착지 후 30~40 ms의 두 번째 소리(뒷발 재접촉)를 모델이 만들지 못합니다(25~80 ms에서 -5 dB). 모델은 세트당 충격을 2개만 둡니다.
  - 배경소음도 real_sim보다 3 dB 큽니다.
- **범위 밖 비율:** 발 높이 48%, 명령 vx 37%(0.8, 1.0 m/s), 발 vz 28%, 몸통 vz 20%

**모터 소음 (NORMAL_07):** 서서 자세를 유지할 때 모터 소음은 1 kHz 위에서 모터 꺼짐과 구분되지 않습니다. 보행 중에는 50–150 Hz가 +8 ~ +14 dB 커서, 1 kHz 아래는 보행 중 구간으로 소음을 정했습니다.

### 물리 법칙 충격 모델 (`--amp-mode`, 시드 3개 앙상블)

| 실행 | 충격 크기·τ | 검증 MAE | 녹화 내 순위 | MuJoCo 적용 상관 | sport MAE / 편향 / 순위 | sport, 수직 속도 안 자름: 최대 과대 예측 |
|---|---|---|---|---|---|---|
| `body_tau_1band_sign` | 1차식 | 0.85 | **0.55** | 0.64 | 3.63 / −3.6 / **0.57** | **+18.8 dB** |
| **`body_phys_1band_sign`** | 물리 법칙 | 1.00 | 0.36 | **0.92** | **2.46 / −2.1** / 0.49 | **+7.1 dB** |
| `body_phys_plus_1band_sign` | 물리 + 나머지 특징 10개 | **0.77** | **0.58** | 0.51 | 3.57 / −3.4 / 0.27 | +5.1 dB |
| `body_phys_corr_1band_sign` | 물리 + is_second·foot_z·foot_x | 0.95 | 0.43 | 0.63 | 4.29 / −3.7 / **−0.53** | +5.2 dB |

- **phys 학습값 (FR/FL/RR/RL):** α 1.10 / 1.19 / 1.08 / 0.74, β 0.22 / 0.20 / 0.15 / 0.08, τ0 3.4 / 4.8 / 3.7 / 4.4 ms, A0/m 0.76 / 0.64 / 0.87 / 0.18. RL 다리만 이론에서 벗어납니다(왼쪽 모터 의심).
- **보정항이 실패한 이유:** phys_corr에서 FR의 α가 0.62로 줄고 발 위치 항이 커졌습니다. baseline 보행에서 발 위치와 하강 속도가 같이 움직여 보정항이 속도 효과를 대신 학습했고, 보행이 바뀌자 순위가 뒤집혔습니다.
- **보행별 물리 상수** (`w30_rl_*`, `w30_sport_*`, 둘 다 `--post-ms 30`으로 sport 재접촉 제외, sport는 `--val-trials`로 속도별 녹화 1개씩 검증):

  | 4다리 평균 | RL 보행 | sport |
  |---|---|---|
  | β | 0.16 | 0.14 |
  | α | 0.84 | 0.62 |
  | A0 / m | 0.53 | 2.39 |
  | 접촉 속도 0.2 → 1.0 m/s 소리 변화 | 12.6 dB | 3.3 dB |

  접촉 시간 법칙(β)은 유지되지만, 소리 크기와 접촉 속도의 관계는 보행(제어기)마다 다릅니다. 같은 RL 데이터에서도 창을 80 → 30 ms로 바꾸면 RR의 α가 1.08 → 0.59로 바뀌어, α는 A0와 서로 대체되며 설정에 민감합니다.
- **RL 표 (당시):** `diffimpact_phys_ensemble.pt` (`PHYS_TABLE`). 지금은 1차식 표와 함께 제거했고, 물리 법칙 표 하나(`diffimpact_ensemble.pt`)만 둡니다. 접촉 속도를 자르지 않습니다.
- 비교표: `runs/compare/phys.csv`, `phys_corr.csv`, `directions_phys*.csv`, sport 평가 `data/touchdown_sport1104/phys_eval/`

### v1126 재학습과 확률적 성분 제외 (11/26 데이터 포함, 시드 3개 앙상블)

11/26 녹화 10개를 더해 녹화 30개로 다시 학습했습니다(α = 1, β = 0.2 고정). 같은 검증 6개 녹화로 비교했습니다.

| 모델 | 검증 MAE / 편향 / 녹화 내 순위 | 새 검증 2개 (11/26) | sport MAE / 편향 / 순위 / 속도별 상관 | 검증 IS |
|---|---|---|---|---|
| 이전 (`w100_200hz_body_physfix`, 녹화 20개) | 0.99 / −0.31 / 0.40 | 1.00 / −0.76 / 0.70 | 2.58 / −2.3 / **0.48** / 0.60 | – |
| v1126, 확률적 성분 포함 (`v1126_phys`) | 0.92 / −0.09 / **0.44** | 0.91 / −0.57 / 0.67 | 2.66 / −2.2 / 0.25 / 0.64 | **0.685** |
| **v1126, 확률적 성분 없음 (`v1126_phys_nostoch`, 현재)** | **0.92 / +0.01** / 0.41 | **0.84 / −0.46 / 0.69** | **2.35 / −1.7** / 0.31 / **0.67** | 0.88 |

| 학습 상수 (FR / FL / RR / RL) | 확률적 포함 | 확률적 없음 (현재) |
|---|---|---|
| τ₀ [ms] | 3.48 / 3.96 / 3.39 / 3.83 | 2.86 / 3.14 / 2.91 / 2.73 |
| A₀ / m | 0.98 / 0.41 / 1.13 / 0.33 | 1.89 / 0.73 / 1.81 / 0.18 |

- **dB 정확도는 같고, sport mode 외삽은 확률적 성분이 없을 때 조금 낫습니다.** 확률적 성분은 근거 문헌이 없는 우리 설계라 원 DiffImpact 구성으로 돌아갔습니다.
- **대가 1 (스펙트럼):** 넓은 대역의 "칙" 소리를 진동 모드만으로 다 만들지 못해 검증 IS가 0.685에서 0.88로 나빠졌습니다. RL은 A-가중 에너지만 쓰므로 dB에는 거의 나타나지 않습니다.
- **대가 2 (속도 민감도):** 고주파를 펄스로 만들려고 τ₀가 짧아지고, 속도와 무관한 하중 소리 A₀가 FR·FL·RR에서 커졌습니다. 그만큼 접촉 속도 민감도가 줄었습니다(그래도 하강 속도 −30%에 −1.8 ~ −4.3 dB).
- **대가 3 (RL 표):** 동시 착지에서 표가 원본보다 약 0.2 dB 낮습니다(4단계).
- 비교표·그림: `runs/pipeline_v1126/summary.md`(현재), `summary_phys.md`(확률적 포함), `runs/compare/v1126_phys_nostoch.csv`, `runs/compare/figures/pred_vs_real_v1126/`

## 한계와 남은 과제

- **접촉력 항이 비어 있습니다.** 접촉력을 하강 속도와 따로 움직인 데이터(페이로드 0/2/4 kg, 착지 후 kp 변경, 한 발 탭핑 실험)가 필요합니다. 그때 2대역으로 다시 시도합니다.
- **보행 방식이 바뀌면 절대 레벨 오프셋이 생기고, 튐·재접촉 소리를 예측하지 못합니다.**
- **음색 변화 폭이 작습니다.** 착지마다 τ만 바뀌고 진동 모드는 고정입니다. 확률적 성분을 뺀 뒤 스펙트럼 재현(IS)이 나빠졌습니다.
- **범위 안 착지별 순위는 QuietPaw보다 낮습니다**(0.41 vs 0.51). 같은 접촉 속도의 착지 차이(자세·하중 분배)를 모델이 보지 않습니다. 이를 맞추는 보정항은 다른 보행에서 무너졌습니다(phys_corr).
- **dBA 보정:** 출력은 dB re FS²(상대값)이고, 잠정 상수 118 dB로 dBA SPL을 냅니다. 교정기로 확정하지 않아 ±1~3 dB입니다.
- **저소음 정책 데이터가 없습니다.** RL 정책이 가는 느린 착지 영역은 A₀와 Hertz 외삽에 기댑니다. 저소음 정책 녹음을 먼저 지금 모델로 평가하고, 그다음 합쳐서 다시 학습합니다(11/27 `src/sim_to_real_data/real_sim`에 쓸 수 있는 녹화 7개).
- **다리 비대칭:** 왼쪽 모터 점검 뒤 재수집이 필요합니다.
- **입각기 소리 (착지 후 80 ms 이후):** 범위 밖입니다. 발 끌기·미끄러짐은 RL 보상 쪽 보행 제약으로 막아야 합니다.
