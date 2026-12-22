# Go2 보행 소음과 QuietPaw 물리량

기존 30, 30b, 30c, 31, 32의 주행 데이터와 집계 기준을 유지했다. 31번과 32번은 같은 그림 안에서 정속 주행과 착지 구간을 직접 비교할 수 있도록 대응하는 세로축 눈금을 통일했다. 모든 그림의 가로축은 다리 오도메트리로 추정한 전진 속도다. 왼쪽은 음압 레벨, 오른쪽은 물리량 또는 무차원 비용이다. 두 축의 눈금이 다르므로 선의 교점은 수치가 같다는 뜻이 아니다.

| 용도 | 파일 |
|---|---|
| 2단 전체 폭 180 × 86 mm | `speed_physics_paper.pdf`, `vector/`의 개별 PDF 및 SVG |
| 한 단 88 × 154 mm | `single_column.pdf`, `single_column/`의 개별 PDF 및 SVG |
| 발표 | `speed_physics_paper.pptx`와 600 dpi PNG |
| 설명 | `captions.md`와 슬라이드별 발표자 노트 |
| 영문판 | `english/`에 같은 구성으로 제공 |
| 영문 LaTeX 삽입용 코드 | `english/vector.tex`와 `english/single_column.tex` |

표본 수와 상관계수는 캡션에 있다. `data/runs.csv`에 주행별 측정치를, `data/bands.csv`에 평균과 표준오차를, `data/correlations.csv`에 상관계수를 보관했다. 그림은 각 구간에서 5회씩 반복한 세 속도만 표시한다. `n=1`로 기록된 가장 낮은 속도 구간은 원표에만 남겼다.

압축을 푼 위치에서 `python plot_speed_physics_paper.py`를 실행하면 그림과 슬라이드를 다시 만든다. Python 3.10 이상과 NumPy, pandas, Matplotlib, fontTools, python-pptx가 필요하다. 폰트는 Liberation Sans와 Noto Sans KR을 사용했다. 한글 글꼴을 지정할 때는 환경 변수 `KOREAN_FONT`에 TTF 경로를 넣는다. 영문 LaTeX 예시는 graphicx를 사용하며 그림 파일 경로는 영문판 폴더 기준이다.
