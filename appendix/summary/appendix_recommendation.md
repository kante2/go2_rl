# 최종 발표 부록 편집안

**시간이 두 장뿐이면 A5와 A6를 사용한다.** 순위가 보존되는 조건과 비용 설계의 한계를 함께 제시한다. 자세한 검증 질문에는 A7–A11을 연다. 모든 경로는 이 문서 기준이고 같은 이름의 SVG와 PDF도 있다.

## 근거의 설득력 순위

|순위|실험|판단 이유|
|---|---|---|
|1|4 불확실성|동일 세트의 시드별 재추론과 녹음 단위 구간으로 핵심 가정을 직접 검토했다.|
|2|6 정책 전이|같은 2,107세트에서 M0·M12를 비교하고 추가 실측에서 반대 경향도 확인했다.|
|3|2 녹음 내 변화|중심화 전후를 비교해 전체 상관이 어디까지 유효한지 설명한다.|
|4|5 비용 가산|실제 비용 코드를 재생하고 일괄 가산 대조를 더했다. 학습 중 변화는 모른다.|
|5|1 순위|MuJoCo에 대한 직접 근거지만 보류 녹음이 6개다.|
|6|3 사후 보정|보정량을 학습 자료로만 정했다. 작은 검증 집합의 사후 분석이다.|

## 기존 A1–A4 보완안

원본 캡스톤 PPT와 A1–A4 문안은 저장소에 없어 번호별 주제 배치는 제안이다. 실제 덱에서 같은 주제가 있는 쪽에 적용한다.

- **A1 데이터 정의**에 두 가지 분할을 나란히 쓴다. 155와 143을 합산하지 않고 보류 녹음 한 개만 겹친다고 설명한다.
- **A2 음향 모델**에 마이크 총 레벨과 발별 충격 에너지를 구분하는 수식을 넣는다. 배포 M0, 후속 M12, 별도 PE의 역할을 표기한다.
- **A3 시뮬레이션 검증**에서 기존 전체 30개 그림과 보류 6개 수치를 분리한다. MuJoCo와 실측은 녹음 중앙값 수준에서 연결한다.
- **A4 비용 및 실로봇**에서 발별 σ 가산·상한·하한·에너지 합 순서를 쓰고 실제 정상 구간 LAeq와 착지 예측 MAE를 분리한다.

## A5 · Can MuJoCo Rank Quieter Recordings?

[왼쪽 · 조건별 정확도](../presentation_figures/01_A_condition.png) · [오른쪽 · 차이별 정확도](../presentation_figures/01_B_difference.png)

- MuJoCo inputs ranked 12 of 15 recording pairs correctly.
- Accuracy was 7/7 for gaps of at least 2 dB and 2/4 within the same motion.

**교수님 질문** 15번의 독립 실험인가요?  
**답변** 보류 녹음 여섯 개를 조합한 결과입니다. 같은 녹음이 반복되므로 상관도 녹음 단위로 계산했습니다. 2 dB는 표본 구분 기준입니다.

## A6 · Does Ensemble Spread Predict Error?

[왼쪽 · M0](../presentation_figures/04_B_M0_Controller.png) · [오른쪽 · M12](../presentation_figures/04_B_M12_Controller.png)

- On controller data, the deployed M0 model showed little association between spread and absolute error (ρ = −0.029).
- M12 showed a positive association with absolute error (ρ = 0.320) and little association with shortfall (ρ = −0.016).

**교수님 질문** 오차가 큰 곳에 패널티를 준다고 설명해도 되나요?  
**답변** 현재 M0에서는 그런 선별 능력을 확인하지 못했습니다. 실측과 비교한 값은 두 발 합산 총 레벨의 표준편차이고 RL의 비용은 발별 충격 표준편차를 씁니다. 오차막대는 녹음 단위 95% 구간입니다.

## A7 · What Changes When We Increase the Penalty?

[왼쪽 · 비용](../presentation_figures/05_A.png) · [오른쪽 · 과소예측](../presentation_figures/05_B.png)

- At k = 1, the mean impact cost rose by 0.69 dB on held-out RL walking.
- Shortfalls above 2 dB fell from seven to four sets, matching a uniform increase.

**교수님 질문** 그렇다면 k=1이 최적인가요?  
**답변** 같은 착지에서 비용이 커졌고 RL의 등가 MAE는 0.926에서 0.992 dB로 늘었습니다. 재학습 비교가 없어 최적값이나 정책 안정성은 판단하지 않았습니다.

## A8 · How Well Does the Model Transfer?

[왼쪽 · 정책별 MAE](../presentation_figures/06_B.png) · [오른쪽 · 외부 3정책 M12](../presentation_figures/06_F_M12_external.png)

- On 2,107 controller sets, MAE fell from 2.865 dB with M0 to 2.305 dB with M12.
- Both models ranked six of nine policy comparisons correctly across three shared speed bins.

**교수님 질문** QPace가 QuietPaw보다 조용하다는 뜻인가요?  
**답변** 오른쪽은 오도메트리 기반 공통 속도 구간에서의 순위 예측 검증입니다. 한 구간에 한 세트만 남는 경우도 있어 실제 정책의 우열을 확정할 수 없습니다. 왼쪽 PE의 RL 분할도 별도입니다.

## A9 · How Much Variation Remains Within Recordings?

[왼쪽 · 집계 방식](../presentation_figures/02_E_RL.png) · [오른쪽 · M0 중심 산점도](../presentation_figures/02_B_M0.png)

- M0 reached a pooled Spearman correlation of 0.804 on held-out RL walking.
- Removing recording means reduced the correlation to 0.420.

**교수님 질문** 높은 전체 상관이 속도 효과 때문인가요?  
**답변** 녹음 사이의 차이가 일부 기여한다는 증거입니다. 평균 제거만으로 속도와 동작, 환경의 효과를 분리하지 못합니다.

## A10 · Can Rejection Reduce Prediction Risk?

[왼쪽 · M0](../presentation_figures/04_C_M0_Controller.png) · [오른쪽 · M12](../presentation_figures/04_C_M12_Controller.png)

- At about 80% coverage, M0 retained a 3.003 dB MAE versus 2.864 dB under random rejection.
- M12 retained a 2.054 dB MAE versus 2.304 dB under random rejection.

**교수님 질문** Oracle도 실제 로봇에서 쓸 수 있나요?  
**답변** 실측 오차를 미리 안다고 가정한 하한입니다. 회색 띠는 무작위 선택 변동이고, 낮은 보존율에서는 남는 세트 수가 작습니다.

## A11 · Can a Fixed Offset Reduce Simulation Bias?

[왼쪽 · 보정 전후](../presentation_figures/03_A.png) · [오른쪽 · 방법 비교](../presentation_figures/03_C.png)

- A mean offset fitted on 24 training recordings reduced held-out MAE from 0.934 to 0.714 dB.
- Ranking stayed at 12/15, and absolute error increased in two of six recordings.

**교수님 질문** 학습할 때 이 보정식을 썼나요?  
**답변** 보관된 예측에 사후 적용했습니다. 상수 보정은 순서를 보존하므로 후보 선택 성능이 개선됐다고 해석하지 않습니다.
