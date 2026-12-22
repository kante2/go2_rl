# DiffImpact Ver.7 재현

[실험 요약 지표](../../../plots/prediction/03_experiments/ver7_group_dro/) · [평가 계획](protocol.json)

저장소 루트에서 실행한다. all은 빈 경로에 신규 비교 모델만 학습하고, 결과와 검증 기록을 작성한다. verify는 기본 결과의 검증 기록만 갱신한다. 다른 결과를 검증할 때도 --out을 쓸 수 있다. Python 최적화 옵션으로 검증문을 끄지 않는다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/diff_v7_mpl
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v7/run.py all --out plots/prediction/03_experiments/ver7_group_dro_repeat
/home/hajaemin/low_noise/.venv/bin/python src/diffimpact/frozen_evaluation_v7/run.py verify
```

- 실행 환경은 Python 3.10.12, PyTorch 2.14.1+cpu, NumPy 1.26.4, pandas 2.3.3, SciPy 1.15.3, Matplotlib 3.10.9, Pillow, Poppler pdfunite다. 기존 로컬 환경과 저장소의 원자료, Git 객체, 배포 표, Ver.2 및 Ver.3 결과, 선행 평가 및 발표 그림 모듈을 사용한다. 보고서 해설은 이 자료와 설정에 한정된다.
- cohort7.py가 원본 지문, 이벤트와 M0·M3 출력을 대조하고 입력을 구성한다. inputs.csv의 event_id가 기본키다. split의 Train은 RL 학습, RL은 RL 검증, Controller는 제어기 보행이다. 학습용 Controller 녹화는 splits.csv의 fold와 role로 구별한다. cmd는 제어기 명령 속도, touchdown_speed_mps는 착지 속도다.
- net7.py가 시드와 분할별로 정규화 통계와 가중치를 저장한다. checkpoints 아래의 NPZ를 피클 없이 다시 읽어 예측한다. seed_predictions.csv.gz는 fold, event_id, model, seed 조합이 고유하다. 각 *_events.csv의 모델 열은 3개 시드의 선형 에너지 평균을 dBA로 환산한 결과다. 여러 평가 설계에 동일 이벤트가 있으므로 설계 간 행을 합산하지 않는다.
- evaluate7.py는 녹화 단위 짝지은 부트스트랩과 하위 그룹 통계를 만든다. risk7.py는 사후 진단만 수행한다. charts7.py는 발표 그림을 만든다. verify7.py는 원본과 가중치 지문, 분할, 학습 정규화, 독립적인 NumPy 추론, 앙상블, 집계, 목표 판정, 그림과 보고서 링크를 확인한다.
- all을 두 번 실행한 결과의 재현성은 별도 빈 디렉터리에서 CSV, GZIP, NPZ, PNG의 SHA-256을 비교하여 점검할 수 있다. 문서 링크와 PDF 메타데이터, SVG 객체 ID는 환경에 따라 달라질 수 있다.

