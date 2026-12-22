# QPace 최종 발표 부록

**핵심 판단**  MuJoCo 입력은 실측 중앙값 차이가 2 dB 이상인 7쌍의 순위를 모두 맞혔다. 같은 동작에서는 4쌍 중 2쌍이다. 배포 M0의 시드 불확실성으로 실제 절대오차나 과소예측을 안정적으로 선별하지 못했다.

[연구 질문별 결론](summary/experiment_summary.md) · [슬라이드 문안과 예상 질문](summary/appendix_recommendation.md) · [선별 그림 미리보기](summary/figure_overview.png) · [PPT용 파일](presentation_figures/) · [데이터 감사](data_audit.md) · [검증 기록](summary/verification_report.md)

## 실행

저장소 루트의 Final 브랜치에서 사용한다. 분석 기준은 `8f0677f6a03f0789f496da35777c7fbb9d02c7fa`다.

```bash
source ~/low_noise/.venv/bin/activate
python appendix/run_all.py
python appendix/run_all.py --experiment 1
python appendix/run_all.py --experiment 4
python appendix/run_all.py --figures-only
python appendix/experiment_06_cross_policy/run.py --figures-only
```

실험 번호는 1~6이고 두 옵션을 함께 쓸 수 있다. 전체 실행은 우선순위가 높은 4부터 시작한다. 한 실험이 실패하면 status.json에 이유를 남기고 다음 실험으로 진행한다. 수치와 그림은 재생성되고 한국어 해설은 아래 기준 입력에 고정한 검토본이다. 모델·데이터를 바꾸면 해설을 다시 검토해야 한다. 학습·로봇·네트워크 접근은 필요 없다. Python 최적화로 검증문을 끄지 않는다.

|번호|보고서|실행 결과|
|---|---|---|
|1|[녹음 순위](experiment_01_pairwise_ranking/analysis.md)|COMPLETED|
|2|[녹음 내 변화](experiment_02_within_recording/analysis.md)|COMPLETED|
|3|[사후 보정](experiment_03_bias_correction/analysis.md)|COMPLETED|
|4|[불확실성](experiment_04_uncertainty_validation/analysis.md)|COMPLETED|
|5|[비용 민감도](experiment_05_cost_ablation/analysis.md)|PARTIAL · 오프라인 완료, 학습 로그 미확보|
|6|[정책 전이](experiment_06_cross_policy/analysis.md)|COMPLETED|

## 파일 사용법

- Git에는 분석 문서가 참조하는 PNG와 발표용 선별본, 재생성 수치를 포함했다. 전체 출력을 만들려면 `--figures-only`를 사용한다. 실행 후 각 figures 폴더에는 제목 포함 원본과 제목을 뺀 `_ppt` 판을 PNG 300 dpi, SVG, PDF로 제공한다. 같은 이름의 CSV는 두 판이 공유한다. 통합 그림의 panel 열로 패널을 분리할 수 있다. presentation_figures에는 제목 없는 선별본과 원본 수치가 있다.
- [all_metrics.csv](summary/all_metrics.csv)는 experiment와 table 열로 거르는 집계표다. 서로 다른 표가 쓰지 않는 열은 비어 있다. 원자료는 실험별 metrics/events.csv, 외부 로그는 실험 6의 external.csv와 pe_external.csv에 있다. 단위는 절대 레벨 dBA, 차이 dB, 속력 m/s, 확률·정답률 중 _pct 열은 %다.
- [실행 상태](summary/status.csv)와 [그림 검증 목록](summary/figure_checks.csv)을 참조한다. 후속 검토용 축소판은 `cd appendix && python -m utils.gallery 1 2 3 4 5 6`으로 만들 수 있다.
- [입력 지문 목록](summary/input_sha256.csv)과 모델을 저장소에 포함했다. PE는 event_predictions.csv의 앞·뒷발 특징, 시차, 다리 ID로 추론 입력을 복원한다. 원본 쌍별 NPZ와 과거 발표 ZIP은 로컬에 보관한다. Ver.8 전체 검증은 [모델 설명서](../src/diffimpact/frozen_evaluation_v8/README.md)를 참고한다.
- 검증 환경은 Python 3.10, PyTorch 2.14.1 CPU, NumPy 1.26.4, pandas 2.3.3, SciPy 1.15.3, Matplotlib 3.10.9, Pillow, Poppler pdfinfo다. 다른 환경에서는 가상환경 경로를 조정한다.

## 미확보 자료와 재실행

동일 초기 정책·환경·학습 설정의 과거 k=0과 1 로그 쌍을 찾지 못했다. 기존 로그가 발견되면 실험 5 폴더에 `paired_training_logs.csv`로 정리한다. seed와 iteration별 두 행이 필요하고 k 이외의 설정 지문은 일치해야 한다. 열은 다음과 같다.

```text
seed,iteration,k,initial_policy_sha256,environment_sha256,training_except_k_sha256,episode_return,velocity_error_mps,noise_power_ratio,ood_touchdown_ratio,ensemble_std_db,episode_length,failure_rate
```

`python appendix/run_all.py --experiment 5`는 이 파일이 있을 때만 짝과 설정 일치 여부를 확인하고 metrics/training_log_means.csv를 생성한다. 로그가 없어도 기존 데이터로 비용 분석을 재현한다. 새 학습을 수행하지 않는다.

실험 1의 동일 속도·다른 정책 항목은 원본 보류 녹음이 단일 계열이라 N/A다. 재분석에는 각 정책의 동일 속도에 해당하는 실측 및 MuJoCo 동시 녹음, 정책 ID, 측정 속력과 원본 per_recording.csv 형식의 세 중앙값이 필요하다. 현재 명령 `python appendix/run_all.py --experiment 1`은 현 분할만 재현한다. 실측 정책 간 속도 구간 비교는 실험 6에 있다.
