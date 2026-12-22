# DiffImpact 소음 예측 실험

[최종 보고서](01_final_results/evaluation_report.md) · [발표용 PDF 10쪽](02_presentation/presentation.pdf) · [모델 비교표](01_final_results/metrics/comparison_table.csv) · [M12 산점도](02_presentation/measured_vs_predicted/M12_measured_vs_predicted.png)

## 자료 찾기

| 폴더 | 용도 |
|---|---|
| [01_final_results](01_final_results/) | M0·M9·M12·M15 산점도, [이벤트별 예측](01_final_results/metrics/event_predictions.csv), [녹화별 지표](01_final_results/metrics/recording_metrics.csv), [신뢰구간](01_final_results/metrics/paired_deltas.csv) |
| [02_presentation](02_presentation/) | [실측과 예측](02_presentation/measured_vs_predicted/), [정책 간 성능 차이](02_presentation/distribution_shift/), [소음 순위와 큰 오차](02_presentation/ranking_accuracy/), [명령 속도와 착지 속도](02_presentation/velocity_analysis/) |
| [03_experiments](03_experiments/) | Ver.1~7 요약 지표 및 재현 입력, Ver.8 보고서·그림·체크포인트 |
| [04_checkpoints](04_checkpoints/) | [M0](04_checkpoints/M0/), [M9](04_checkpoints/M9/), [M12](04_checkpoints/M12/), [M15](04_checkpoints/M15/) 가중치 및 관련 설정 |
| [05_archive](05_archive/) | [초기 평가](05_archive/original_evaluation/evaluation_report.md), PE 체크포인트 및 Ver.8 공용 그림 |

## 발표와 해석

RL 보행만으로 학습한 후보들은 보류 RL 155쌍과 Controller 2,107쌍에서 비교했다. RL 내부 검증으로 선정한 주 후보는 M12다. M0보다 MAE가 낮았고, M9와의 차이는 사전 판정 기준을 충족하지 못했다. M15는 탐색적 비교 후보다. M10은 Controller 데이터도 학습한 별도 실험이다.

| 모델 | RL MAE (dB) | Controller MAE (dB) | Controller R² | Controller ρ |
|---|---:|---:|---:|---:|
| [M0 기존 모델](01_final_results/M0_baseline/M0_measured_vs_predicted.png) | 0.924 | 2.865 | −0.603 | 0.361 |
| [M9 Group DRO](01_final_results/M9_group_dro/M9_measured_vs_predicted.png) | 0.878 | 2.398 | 0.037 | 0.535 |
| [M12 운동에너지 기반 잔차](01_final_results/M12_proposed/M12_measured_vs_predicted.png) | 0.873 | 2.305 | 0.105 | 0.557 |
| [M15 결합 모델](01_final_results/M15_combined/M15_measured_vs_predicted.png) | 0.886 | 2.259 | 0.108 | 0.537 |

## 실험 이력

- [Ver.1 고정 모델 재평가](03_experiments/ver1_baseline/) · [Ver.2 착지 소음과 잔차](03_experiments/ver2_residual_analysis/)
- [Ver.3 물리 특징](03_experiments/ver3_physics_features/) · [Ver.4 착지 후 25~50 ms 분석](03_experiments/ver4_impact_analysis/)
- [Ver.5 착지 검출](03_experiments/ver5_touchdown_detection/) · [Ver.6 좌우 관절 운동](03_experiments/ver6_joint_analysis/)
- [Ver.7 M7~M10](03_experiments/ver7_group_dro/) · [Ver.8 M11~M15](03_experiments/ver8_physics_constrained/evaluation_report_ko.md)

## 재현과 보관

- [실행 방법](../../src/diffimpact/frozen_evaluation_v8/README.md) · [공통 경로 설정](../../src/diffimpact/prediction_paths.py) · [Ver.8 실험 설정](03_experiments/ver8_physics_constrained/protocol.json) · [검증 기록](03_experiments/ver8_physics_constrained/verification.json)
- 최종 결과, 발표 자료, 체크포인트는 중복을 줄이기 위해 상대 심볼릭 링크로 실험 원본을 가리킨다. 링크에 저장하면 원본이 변경될 수 있다. 개별 폴더를 외부로 복사할 때는 링크 대상을 함께 복사한다. 발표용 PDF는 열어서 별도로 저장할 수 있다.
- M0는 QPace에서 사용하는 배포 표에 연결된다. M9·M12·M15는 Ver.8 최종 분할에서 학습한 시드 3개와 정규화 설정을 사용한다. Ver.7 M9와 Ver.8 M9의 가중치는 동일하다.
- [발표 부록](../../appendix/README.md)에는 6개 실험의 지표와 발표용 그림이 있다. PE 입력은 보관된 이벤트 표에서 복원한다.
- Ver.1~7의 상세 보고서, 과거 발표 ZIP, 대형 중간 데이터, 파형 캐시는 로컬 보관 대상이다. 각 버전 폴더에는 요약 CSV와 설정을 남겼다. 이전 버전의 전체 실험 재실행에는 해당 버전의 원자료와 중간 결과가 필요할 수 있다.
