"""목표 소음 dB 조건 (QuietPaw 식 (4)의 ε 자리).

학습: 환경 i마다 목표 L_i 를 [min_db, max_db]에 균등 배정하고 학습 내내 고정한다.
배치: target_db 하나를 지정한다 (방마다 다른 값). 실시간 입력은 없다.

정책·두 critic 입력:  (L − min_db)/(max_db − min_db) ∈ [0, 1]   (0 = 가장 조용, 1 = 가장 느슨)
학습 내부 한도:       ε = 10^((L − reference_db)/10)            (기준 파워 대비 허용 파워 비율)
dB 비교 L_robot ≤ L 은 에너지 비교 J_c ≤ ε 와 같다 (로그는 단조 함수).
"""

import math
from dataclasses import dataclass

import torch


# ---- 배경 소음 기준 (2026-11-30) ----
# 배경 = src/sim_to_real_data/real_sim_1126/STOP_1.0_0.7_0.3_v2_20261126_224632.wav (서 있는 로봇, 모터 켜짐)
# 의 A-가중 평균 제곱 −63.2 dB re FS² (10 s, 80 ms 창 p5~p95 −63.6 ~ −62.6). 로봇 전원을 끈 OFF 녹음은 −89.9 dB.
BACKGROUND_MEANSQ_DB = -63.2
# 소음 모델 E 는 착지 한 번의 0~80 ms 창 평균 제곱 [FS²] 이므로 시간 평균 레벨 = Σ E·0.08 / T.
# robot_power_db = 10·log10(Σ E / T) 는 시간 평균 레벨보다 10·log10(1/0.08) = 11.0 dB 크다.
# (11/26 실측 보행 10개로 확인: 모델 예측 시간 평균이 녹음 − 배경과 0.4 ~ 3.3 dB 안에서 맞음.)
NOISE_MODEL_WINDOW_S = 0.08
BACKGROUND_POWER_DB = BACKGROUND_MEANSQ_DB - 10.0 * math.log10(NOISE_MODEL_WINDOW_S)  # ≈ −52.2


@dataclass
class NoiseConditionCfg:
  # 단위: 로봇 전체 착지 소음 파워 [dB re FS²/s, A-가중, 미보정 상대값]. 범위는 배경 소음(BACKGROUND_POWER_DB) 기준이다.
  # 녹음되는 소리 = 배경 + 로봇. 로봇이 배경 −6 dB 이면 전체는 배경 +1.0 dB, −10 dB 여도 +0.4 dB 라
  # 그보다 조용한 목표는 들리는 차이가 거의 없다 → 하한 = 배경 −6 dB. (−60 dB 목표는 2026-11-27 학습에서 보행 붕괴.)
  # 상한: baseline 보행(model_34997, 새 접촉 판정 1 N, 불확실성 반영 k = 1, 2048 env 60 iter, 2026-11-30)이
  # −49.2 dB = 배경 +3.0 dB (초당 착지 10.4). 빠른 속도 여유를 두어 배경 +7 dB.
  # 실측 보행(11/26, 0.5 ~ 1.0 m/s)의 같은 단위 값은 −54.4 ~ −50.1 dB (배경 −2 ~ +2 dB).
  min_db: float = round(BACKGROUND_POWER_DB - 6.0, 1)  # −58.2: 가장 엄격한 목표 (전체 소음 = 배경 +1 dB)
  max_db: float = round(BACKGROUND_POWER_DB + 7.0, 1)  # −45.2: 가장 느슨한 목표 (빠른 속도용)
  reference_db: float = round(BACKGROUND_POWER_DB, 1)  # −52.2: 비용 정규화 기준 = 배경. c_t = E_t / (Δt · 10^(reference_db/10))
  target_db: float | None = None  # None: 환경별 균등 배정 (학습), 숫자: 모든 환경 같은 목표 (play·배치)

  def __post_init__(self):
    if not self.min_db < self.max_db:
      raise ValueError("Require min_db < max_db.")
    if self.target_db is not None and not self.min_db <= self.target_db <= self.max_db:
      raise ValueError(f"target_db must be in [{self.min_db}, {self.max_db}] (trained range).")

  @property
  def reference_power(self) -> float:
    return 10.0 ** (self.reference_db / 10.0)


class NoiseCondition:
  def __init__(self, cfg: NoiseConditionCfg, num_envs: int, device: str):
    cfg.__post_init__()  # CLI 수정 이후에도 범위를 검사한다.
    self.cfg = cfg
    # 환경별 범위 안 위치 u_i ∈ [0, 1] (고정). 환경이 하나면 중간. reset 때 재배정하지 않으므로
    # 환경별 λ와 목표의 대응이 유지된다.
    self.fraction = (torch.linspace(0.0, 1.0, num_envs, device=device) if num_envs > 1
                     else torch.full((1,), 0.5, device=device))
    self.fixed = cfg.target_db is not None
    self.current_min_db = cfg.min_db
    self.target_db = cfg.min_db + self.fraction * (cfg.max_db - cfg.min_db)
    if self.fixed:
      self.target_db.fill_(cfg.target_db)

  def set_min_db(self, value: float):
    """목표 범위 커리큘럼: 가장 엄격한 목표를 value 로 (목표 = value + u_i·(max_db − value)). 고정 목표면 무시."""
    if self.fixed:
      return
    value = min(max(float(value), self.cfg.min_db), self.cfg.max_db)
    self.current_min_db = value
    self.target_db.copy_(value + self.fraction * (self.cfg.max_db - value))

  @property
  def normalized(self):
    return (self.target_db - self.cfg.min_db) / (self.cfg.max_db - self.cfg.min_db)

  @property
  def cost_limit(self):
    """학습 내부 한도 ε (기준 파워 대비 비율)."""
    return 10.0 ** ((self.target_db - self.cfg.reference_db) / 10.0)

  def set_target_db(self, value: float):
    if not self.cfg.min_db <= value <= self.cfg.max_db:
      raise ValueError(f"target_db must be in [{self.cfg.min_db}, {self.cfg.max_db}].")
    self.fixed = True
    self.target_db.fill_(value)


def noise_condition(env):
  # Actor와 두 critic의 마지막 입력: 정규화한 목표 dB.
  return env.noise_condition.normalized.unsqueeze(-1)
