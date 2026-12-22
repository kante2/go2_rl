"""Assemble a browsable index, an overview PDF and a self-contained bundle."""

from data import *
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess, sys, re


def pack(out):
    def fig(m, letter):
        return next((out / "models" / m / "figures").glob(letter + "_*.pdf"))

    pages = [
        out / "figures/M0_M4_M6_measured_vs_predicted.pdf",
        out / "figures/A_input_distribution_shift.pdf",
    ]
    pages.extend(fig(m, k) for k in ["B", "C", "D", "E"] for m in ["M0", "M4", "M6"])
    subprocess.run(["pdfunite", *pages, out / "presentation.pdf"], check=True)
    assert re.search(
        r"Pages:\s+14\b", subprocess.check_output(["pdfinfo", out / "presentation.pdf"], text=True)
    )
    d = pd.read_csv(out / "model_metrics.csv").set_index(["model", "policy"])
    doc = """# DiffImpact 발표용 실측·예측 비교

[발표용 그림 14쪽 PDF](presentation.pdf) · [9개 모델과 실측값 통합 CSV](all_models.csv) · [모델 성능표](model_metrics.csv) · [버전별 데이터 대조](version_audit.csv)

![동일한 검증 표본에서 M0, M4, M6 비교](figures/M0_M4_M6_measured_vs_predicted.png)

## 버전별 해석

- Ver.1과 Ver.2는 QPace에 사용한 고정 DiffImpact M0다.
- Ver.3은 M4, Ver.4는 M6를 각 실험에서 정한 주 비교 모델로 표시했다. 추가 모델도 아래에서 열 수 있다.
- Ver.5는 별도의 모델을 만들지 않았다. 기존 200 Hz·40 ms 검출 조건의 첫 접촉 기준 실측과 Ver.1의 M0 예측을 녹화·묶음·이벤트 ID로 연결하고 첫 착지 시각과 대각선을 확인했다. 단독 검출이나 단절 병합 조건은 포함하지 않았다.
- Ver.6은 original 행의 M0다. front와 bridge20에는 대응하는 M0 예측이 없다. Ver.1·2·5·6은 같은 예측과 표본이므로 한 번만 집계한다.

## 데이터

공통 평가 표본은 RL 보류 6개 녹화 155쌍과 Controller 29개 녹화 2,107쌍이다. RL은 직진 80, 횡보 47, 회전 28쌍이고 Controller는 전부 직진이다. Controller test에는 원본 1104 train/test 폴더가 모두 포함된다. 원 RL 학습 639쌍은 빠져 있다. 0~80 ms, A 가중, 배경 포함, 잠정 +118 dB 기준을 사용한다. 통합표의 measured_dba와 각 모델 열은 dBA다. 개별 CSV의 error_db는 예측−실측이다.

참고 폴더의 기존 그림은 다른 학습 결과와 RL 143쌍을 사용했다. [해당 원본 비교용 표](reference_separate_fit.csv)와 [별도 지표](reference_summary.csv)를 따로 보관했다. 통합표와 섞지 않는다.

## 모델별 그림과 수치

|모델|실측 vs 예측|시계열|RL CSV|Controller CSV|RL MAE|Controller MAE|
|---|---|---|---|---|---:|---:|
"""
    for m in ALL:
        f = "models/" + m + "/"
        doc += f"|{m}|[B]({f}figures/B_cross_policy_prediction.png)|[C]({f}figures/C_representative_timeseries.png)|[155]({f}rl_walking_measured_vs_predicted.csv)|[2,107]({f}controller_test_measured_vs_predicted.csv)|{d.loc[(m,'RL'),'mae_db']:.3f}|{d.loc[(m,'Controller'),'mae_db']:.3f}|\n"
    doc += """
PNG 300 dpi, PDF, SVG를 함께 저장했다. 산점도는 양축 55~77 dBA, 대각선은 완전 일치, 음영은 ±1·±2 dB다. ρ는 전체 쌍의 Spearman 상관이다. 대표 녹화는 M0의 녹화별 MAE 중앙값에 가장 가까운 기존 Ver.3 사례로 고정했다. 두 정책의 대표 사례는 같은 속도 조건을 뜻하지 않는다. D 그림은 녹화 단위 5,000회 복원추출로 구한 개별 95% 구간이다. E는 관측된 동작만 표시했다.

같은 기존 녹화를 이용한 탐색적 비교다. 이 자료만으로 새로운 정책에 대한 일반화나 RL 비용 개선을 입증할 수 없다.
"""
    (out / "README.md").write_text(doc)
    for link in re.findall(r"\]\(([^)]+)\)", doc):
        assert (out / link).exists(), link
    with ZipFile(out / "presentation_assets.zip", "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix != ".zip":
                z.write(p, p.relative_to(out))
    with ZipFile(out / "presentation_assets.zip") as z:
        assert z.testzip() is None


if __name__ == "__main__":
    pack(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEST)
