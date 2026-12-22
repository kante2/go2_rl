# DiffImpact Ver.8 재현

[결과 보고서](../../../plots/prediction/03_experiments/ver8_physics_constrained/evaluation_report_ko.md) · [학습과 판정 기준](protocol.json)

기존 go2_rl 체크아웃과 로컬 Python 환경을 사용한다. 저장소 루트에서 아래 명령을 실행한다. all은 비어 있는 경로만 허용한다. verify는 결과를 점검하고 verification.json을 갱신한다. --out을 생략하면 원래 Ver.8 결과를 검증한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/diff_mpl8
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v8/run.py all --out plots/prediction/03_experiments/ver8_physics_constrained_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v8/run.py verify
```

- Python 3.10, PyTorch 2.14.1 CPU, NumPy, SciPy, pandas, Matplotlib, Pillow, Poppler의 pdfunite와 pdfinfo를 사용한다. Ver.7의 고정 입력, 기존 평가 모듈, Ver.3 대표 녹화 목록, presentation_comparison 그림 코드가 필요하다. 원본 PCM 재처리는 이 단계에 포함되지 않는다. 보고서 해설은 protocol.json에 기록한 입력 지문과 설정에 한정된다.
- train8.py는 입력 지문을 확인하고 Train 639쌍만 읽어 새 네트워크를 학습한다. splits.csv의 validation_fold는 해당 녹화를 검증용으로 남긴 분할이다. 검증 외 3개 분할이 학습 자료다. 마지막 모델은 24개 녹화 전체로 학습한다. cv_events.csv와 cv_scores.csv로 선택 과정을 확인할 수 있다. selection.json과 manifest.json은 평가 전 선택 및 가중치 목록을 고정한다.
- evaluate8.py는 선택 이후 모든 후보를 평가한다. event_predictions.csv의 각 모델 열은 총 dBA, _error 열은 예측 − 실측 dB다. event_id는 관측별 고유 키다. seed_predictions.csv.gz에는 M0 외 8개 모델의 시드별 결과가 있다. M0는 Ver.7에서 검증한 기존 3시드 배포 표 출력이다. checkpoints/final 안의 NPZ는 피클 없이 사용한다. 추론에는 해당 디렉터리의 normalization.json과 selection.json의 모델 설정도 필요하다.
- diagnostics8.py는 속도 및 녹화 동일 가중 평가, 양방향 큰 오차, 99% 구간을 추가한다. figures8.py는 주 후보 A~E 비교 그림과 모든 비교 모델의 산점도를 만든다. verify8.py는 분할, 학습 통계, 후보 선택, 가중치 지문, 독립 NumPy 추론, 지표, 그림 및 보고서 링크를 확인한다. 검증문을 끄는 Python 최적화 옵션은 사용하지 않는다.

