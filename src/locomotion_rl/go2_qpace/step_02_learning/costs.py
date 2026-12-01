"""소음 비용 설정: DiffImpact 소음 예측 모델 → 로봇 전체 착지 에너지."""

import math
from dataclasses import dataclass


@dataclass
class NoiseCostCfg:
  # 접지 판정 접촉력 [N] (go2_noise_aware 와 같음): 이 값을 넘는 순간이 착지. 소음 추적과 진단값(최대 접촉력) 모두 사용.
  # 유각기·입각기 조건이 없어 짧은 접촉(두드리기)도 모두 착지로 소음 비용을 받는다.
  contact_force_threshold: float = 1.0
  # 착지 한 발의 소음 하한 [dB re FS²]. 물리 법칙 모델은 접촉 속도 → 0 에서 하중 소리 A0 까지 내려가고
  # A0 가 작은 RL 다리는 약 −106 dB 가 된다 (학습 데이터 밖). 이 값 아래는 같은 비용으로 본다 (모델 속이기 방지).
  # None: 모델 db_ref["p1"] (학습 실측 착지 예측 dB 1 백분위, 현재 표 −76.2 dB).
  foot_floor_db: float | None = None
  # 불확실성 반영 비용: 접촉 소음 [dB] = 앙상블 평균 + k·앙상블 표준편차. 모델이 모르는 영역은 시끄럽다고 본다.
  # 0 이면 평균만 쓴다. (2026-11-27 학습: 데이터 밖으로 옮겨 간 보행이 "조용하다"로 예측돼 붕괴 → 1.0)
  uncertainty_k: float = 1.0
  uncertainty_max_db: float = 3.0  # 불확실성 가산의 상한 [dB] (극단 접촉 몇 개가 평균을 지배하지 않게)
  # 실패 종료 뒤에는 학습 범위 상단(max_db)보다 이 값 [dB]만큼 시끄러운 소음이 영원히 이어진다고 보고
  # cost critic을 bootstrap한다. 넘어져서 제약을 피하는 해를 막는다.
  failure_margin_db: float = 3.0

  def __post_init__(self):
    if not all(math.isfinite(v) for v in (self.contact_force_threshold, self.failure_margin_db, self.uncertainty_k)):
      raise ValueError("Noise cost parameters must be finite.")
    if self.foot_floor_db is not None and (math.isnan(self.foot_floor_db) or self.foot_floor_db == math.inf):
      raise ValueError("foot_floor_db must be a number below +inf (use -inf to disable).")
    if self.uncertainty_k < 0 or not self.uncertainty_max_db >= 0:
      raise ValueError("uncertainty_k and uncertainty_max_db must be nonnegative.")
    if self.contact_force_threshold < 0:
      raise ValueError("contact_force_threshold must be nonnegative.")
