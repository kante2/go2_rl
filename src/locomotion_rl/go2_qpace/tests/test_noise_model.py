"""DiffImpact 물리 법칙 소음 모델(충격량 ∝ v, Hertz τ ∝ v^-1/5)과 착지 추적·스텝 소음(에너지 합 → dB)을 검증한다.
시뮬레이터 불필요. NoiseModelTest 는 go2_noise_aware 8d4270d 테스트와 같고, 착지 판정은 go2_noise_aware 와 같은 규칙이다.

원본 DiffImpact 합성과의 수치 일치는 로컬 검증 스크립트(src/diffimpact, 저장소 밖)로 확인했다.
"""

import unittest

import numpy as np
import torch

from src.locomotion_rl.go2_qpace.step_02_learning.noise_model.diffimpact import DiffImpactNoiseModel
from src.locomotion_rl.go2_qpace.step_02_learning.noise_model.touchdown_features import (
  DiffImpactStepNoise,
  TouchdownFeatureTracker,
  leg_kinematics,
  torque_grf_z,
)


class NoiseModelTest(unittest.TestCase):
  """충돌 물리 법칙 표: A = sqrt((m (v/v_ref)^α)² + A0²), τ = τ0 (v/v_ref)^(−β), v = −(발 vz + 몸통 vz)."""

  @classmethod
  def setUpClass(cls):
    cls.nm = DiffImpactNoiseModel()
    cls.mid = ((cls.nm.lo + cls.nm.hi) / 2).mean(0)  # 학습 범위 중앙의 착지
    cls.legs = torch.arange(4)
    cls.kf, cls.kb = cls.nm.feature_index("foot_vz_pre"), cls.nm.feature_index("body_vz_pre")

  def energy(self, change=None, offset=None):
    x = self.mid.repeat(4, 1)
    for name, value in (change or {}).items():
      x[:, self.nm.feature_index(name)] = value
    return self.nm.foot_energy(x, self.legs, offset)

  def db(self, foot_vz, body_vz=0.0):
    return self.energy({"foot_vz_pre": foot_vz, "body_vz_pre": body_vz})

  def test_shapes_and_units(self):
    out = self.energy()
    self.assertEqual(out["energy"].shape, (4,))
    self.assertTrue(torch.all(out["energy"] > 0))
    self.assertTrue(torch.all(out["db"] < 0))  # dB re FS²
    self.assertTrue(torch.all(out["ood"] == 0))

  def test_theory_exponents(self):
    self.assertEqual(self.nm.amp_mode, "phys")
    self.assertTrue(torch.allclose(self.nm.alpha, torch.ones_like(self.nm.alpha)))  # 충격량 ∝ v
    self.assertTrue(torch.allclose(self.nm.beta, torch.full_like(self.nm.beta, 0.2)))  # Hertz τ ∝ v^(−1/5)

  def test_slower_descent_is_quieter(self):
    base = self.energy()["db"]
    slow = self.energy({"foot_vz_pre": self.mid[self.kf] * 0.7})["db"]  # vz < 0: 하강 30% 느리게
    self.assertTrue(torch.all(slow < base), (base, slow))

  def test_faster_contact_is_louder_beyond_range(self):
    # 학습 범위(가장 빠른 하강 ≈ −1 m/s)를 넘어서도 계속 커짐 (클리핑 없음)
    dbs = torch.stack([self.db(v)["db"] for v in (-0.2, -0.6, -1.0, -1.5, -2.0)])
    self.assertTrue(torch.all(dbs[1:] > dbs[:-1]), dbs)
    self.assertTrue(torch.all(self.db(-2.0)["ood"] > 0))  # 학습 범위 밖은 진단으로 셈

  def test_contact_speed_is_foot_plus_body(self):
    a = self.db(-0.6, 0.0)
    b = self.db(-0.4, -0.2)  # 같은 v = 0.6
    self.assertTrue(torch.allclose(a["db"], b["db"], atol=1e-4))
    self.assertTrue(torch.allclose(a["contact_speed"], torch.full((4,), 0.6), atol=1e-6))

  def test_contact_time_follows_hertz(self):
    t1, t2 = self.db(-0.4)["tau_ms"], self.db(-0.8)["tau_ms"]  # 속도 2배 → τ × 2^(−0.2) (클램프 안쪽)
    self.assertTrue(torch.allclose(t2 / t1, torch.full((4,), 2 ** -0.2), rtol=1e-3), (t1, t2))

  def test_gentle_contact_floor(self):
    # v → 0 이어도 하중 소리 A0 가 남아 유한한 값에서 멈춤
    d0 = self.db(0.0)["db"]
    self.assertTrue(torch.all(torch.isfinite(d0)))
    self.assertTrue(torch.all(d0 < self.db(-0.6)["db"] - 1.0))

  def test_other_features_do_not_change_prediction(self):
    k = self.nm.feature_index("foot_z")
    out = self.energy({"foot_z": self.nm.lo[:, k].min() - 0.05})
    self.assertTrue(torch.allclose(out["db"], self.energy()["db"]))
    self.assertTrue(torch.all(out["ood"] == 0))  # 자세는 ood 합에서 제외
    self.assertGreater(out["ood_frac"][k].item(), 0)  # 감시용 비율에는 남음

  def test_spl_offset(self):
    out = self.energy()
    self.assertTrue(torch.allclose(out["db_spl"], out["db"] + 118.0))
    self.assertTrue(torch.all((out["db_spl"] > 30) & (out["db_spl"] < 90)))  # 마이크 위치 착지 소리, 상식 범위

  def test_offset_inside_window(self):
    first = self.energy(offset=torch.zeros(4))["energy"]
    later = self.energy(offset=torch.full((4,), 0.01))["energy"]
    self.assertTrue(torch.all(torch.isfinite(later)))
    self.assertFalse(torch.allclose(first, later))


class TrackerTest(unittest.TestCase):
  """MuJoCo 입력 → 특징. 학습 데이터와의 수치 일치는 로컬 검증 스크립트로 확인했다."""

  def test_leg_kinematics_matches_urdf(self):
    p, jac = leg_kinematics(torch.zeros(1, 12))
    self.assertTrue(torch.allclose(p[0, 0], torch.tensor([0.1934, -0.142, -0.426]), atol=1e-4))
    self.assertTrue(torch.allclose(p[0, 3], torch.tensor([-0.1934, 0.142, -0.426]), atol=1e-4))
    q = torch.randn(1, 12) * 0.3  # 야코비안 = 수치 미분
    eps = 1e-3
    for j in range(3):
      dq = torch.zeros(1, 12); dq[0, j] = eps
      num = (leg_kinematics(q + dq)[0] - leg_kinematics(q - dq)[0])[0, 0] / (2 * eps)
      self.assertTrue(torch.allclose(num, leg_kinematics(q)[1][0, 0, :, j], atol=1e-3))

  def test_torque_grf_supports_weight(self):
    # 정지 자세에서 발에 위로 50 N 을 주는 토크 τ = −Jᵀ F 면 추정 Fz = 50 N
    q = torch.tensor([[0.0, 0.8, -1.6] * 4])
    _, jac = leg_kinematics(q)
    f = torch.zeros(1, 4, 3); f[..., 2] = 50.0
    tau = -(jac.transpose(-1, -2) @ f[..., None])[..., 0].reshape(1, 12)
    fz = torque_grf_z(q, tau, torch.tensor([[1.0, 0, 0, 0]]))
    self.assertTrue(torch.allclose(fz, torch.full((1, 4), 50.0), atol=1e-3))

  # ---- 착지 판정: go2_noise_aware 와 같은 규칙 (접촉력 > 1 N 으로 바뀐 substep, 20 ms 뒤 확정) ----
  @staticmethod
  def reference_events(f, threshold=1.0):
    """기준 구현: 접촉력이 threshold 이하 → 초과로 바뀐 substep 인덱스 목록 (첫 substep 앞은 공중으로 본다)."""
    c = np.asarray(f) > threshold
    return [i for i in range(len(c)) if c[i] and (i == 0 or not c[i - 1])]

  def run_force(self, forces, leg=0):
    """한 다리에 힘 시퀀스를 넣고 확정된 착지의 (확정 substep, 착지 substep, foot_vz_pre) 목록."""
    names = DiffImpactNoiseModel().features
    tr = TouchdownFeatureTracker(1, names, "cpu")
    q = torch.tensor([[0.0, 0.8, -1.6] * 4]); pos, _ = leg_kinematics(q)
    out, starts = [], []  # starts: 아직 확정 안 된 착지 substep (기준 구현으로 계산)
    for i, fi in enumerate(forces):
      vel = torch.zeros(1, 4, 3); vel[..., 2] = -0.01 * i  # substep 마다 다른 속도 → 어느 착지의 특징인지 구분
      contact = torch.zeros(1, 4); contact[0, leg] = float(fi)
      ready = tr.sample(vel, pos, contact, q, torch.zeros(1, 12), torch.tensor([[1.0, 0, 0, 0]]),
                        torch.tensor([[0.5, 0.0, 0.0]]))
      if ready[0, leg]:
        out.append((i, starts.pop(0), tr.feats[0, leg, names.index("foot_vz_pre")].item()))
      if fi > 1.0 and (i == 0 or forces[i - 1] <= 1.0):
        starts.append(i)
      self.assertLessEqual(len(starts), 1)  # 한 발에 진행 중인 착지는 하나뿐
    return out

  def test_touchdown_rule_matches_noise_aware(self):
    rng = np.random.default_rng(0)
    seq = [0.] * 20
    for swing, stance in [(16, 40), (8, 40), (20, 6), (14, 30), (12, 9), (30, 50)]:  # 짧은 유각기·입각기 포함
      seq += [0.] * swing + [60.] * stance
    seq += [0.] * 10 + [0.5, 0.9, 1.0, 1.5, 60.] + [60.] * 10   # 1 N 경계 (1.5 N 에서 착지)
    seq += list(rng.uniform(0, 3, 60))         # 1 N 근처 무작위
    seq += [0.] * 15 + [60.] * 20
    f = np.array(seq)
    expected = self.reference_events(f)
    got = self.run_force(f)
    # 모든 착지가 정확히 한 번씩 확정된다 (짧은 접촉 포함, 빠른 재착지는 조기 확정)
    self.assertEqual(sorted(j for _, j, _ in got), expected)
    self.assertGreater(len(expected), 10)
    for i, j, vz in got:
      self.assertTrue(1 <= i - j <= 4, (i, j))  # 20 ms 뒤 확정, 재착지면 그보다 일찍
      # foot_vz_pre = 착지 substep 기준 (-10, -5, 0 ms) 가중 평균 (-10 ms 이전 substep 은 reset 후 0)
      w = [(0.3, j - 2), (0.5, j - 1), (0.2, j)]
      ref = sum(c * (-0.01 * k) for c, k in w if k >= 0)
      self.assertAlmostEqual(vz, ref, places=5)

  def test_normal_touchdown_confirms_after_20ms(self):
    got = self.run_force([0.] * 20 + [60.] * 20)
    self.assertEqual([(i, j) for i, j, _ in got], [(24, 20)])

  def test_initial_contact_is_a_touchdown(self):
    # noise_aware 와 같다: reset 직후 이미 닿아 있어도 첫 접촉을 착지로 센다
    self.assertEqual([(i, j) for i, j, _ in self.run_force([60.] * 40)], [(4, 0)])

  def test_fast_tapping_is_not_lost(self):
    # 10 ms 주기 두드리기: 20 ms 확정 전에 다시 닿으므로 매번 조기 확정되어야 한다
    seq = [0.] * 20 + [60., 0.] * 10 + [0.] * 10
    got = self.run_force(seq)
    self.assertEqual(sorted(j for _, j, _ in got), self.reference_events(seq))
    self.assertEqual(len(got), 10)

  def test_step_noise_counts_every_tap(self):
    q = torch.tensor([[0.0, 0.8, -1.6] * 4]); pos, _ = leg_kinematics(q)
    vel = torch.zeros(1, 4, 3); vel[..., 2] = -0.6
    seq = [0.] * 20 + [60., 0.] * 12 + [0.] * 8  # 두드리기 12 번, 한 정책 스텝 안에 같은 발 2 번씩
    noise = DiffImpactStepNoise(1, "cpu", foot_floor_db=float("-inf"))
    e, n = 0.0, 0.0
    for k in range(len(seq) // 4):
      noise.begin_step()
      for i in range(4):
        contact = torch.zeros(1, 4); contact[0, 0] = seq[4 * k + i]
        noise.sample(vel, pos, contact, q, torch.zeros(1, 12), torch.tensor([[1.0, 0, 0, 0]]),
                     torch.tensor([[0.5, 0.0, 0.0]]))
      out = noise.end_step()
      e += out["energy"].item(); n += out["log"]["touchdowns"].item()
    self.assertEqual(n, 12)
    self.assertGreater(e, 0)

  def test_uncertainty_penalty_raises_energy(self):
    q = torch.tensor([[0.0, 0.8, -1.6] * 4]); pos, _ = leg_kinematics(q)
    vel = torch.zeros(1, 4, 3); vel[..., 2] = -0.6
    seq = [0.] * 20 + [60.] * 20 + ([0.] * 2 + [60.] * 2) * 5

    def total(k, cap=3.0):
      noise = DiffImpactStepNoise(1, "cpu", uncertainty_k=k, uncertainty_max_db=cap, foot_floor_db=float("-inf"))
      e = 0.0
      for j in range(len(seq) // 4):
        noise.begin_step()
        for i in range(4):
          contact = torch.zeros(1, 4); contact[0, 0] = seq[4 * j + i]
          noise.sample(vel, pos, contact, q, torch.zeros(1, 12), torch.tensor([[1.0, 0, 0, 0]]),
                       torch.tensor([[0.5, 0.0, 0.0]]))
        e += noise.end_step()["energy"].item()
      return e

    e0, e1, e2 = total(0.0), total(1.0), total(2.0)
    self.assertGreater(e0, 0)
    self.assertTrue(e0 < e1 < e2)
    # 가산 상한: k 가 아무리 커도 에너지는 10^(cap/10) 배를 넘지 않는다
    self.assertLessEqual(total(100.0, cap=1.0), e0 * 10 ** 0.1 * (1 + 1e-6))

  def test_step_noise_sums_energy(self):
    noise = DiffImpactStepNoise(1, "cpu")
    q = torch.tensor([[0.0, 0.8, -1.6] * 4]); pos, _ = leg_kinematics(q)
    vel = torch.zeros(1, 4, 3); vel[..., 2] = -0.6
    steps = []
    for k in range(10):  # 정책 스텝 10 개 × substep 4
      noise.begin_step()
      for i in range(4):
        n = 4 * k + i
        contact = torch.zeros(1, 4)
        if n >= 20:  # 100 ms 공중 뒤 FR·RL 동시 착지 (substep 20), 20 ms 뒤 substep 24 = 스텝 6 에서 확정
          contact[0, [0, 3]] = 100.0
        noise.sample(vel, pos, contact, q, torch.zeros(1, 12), torch.tensor([[1.0, 0, 0, 0]]),
                     torch.tensor([[0.5, 0.0, 0.0]]))
      steps.append(noise.end_step())
    for k, out in enumerate(steps):
      if k != 6:
        self.assertFalse(out["touchdown"].item(), k)
        self.assertEqual(out["energy"].item(), 0.0)
    out = steps[6]
    self.assertEqual(out["log"]["touchdowns"].item(), 2.0)
    fe = out["foot_energy"][0]
    self.assertEqual((fe > 0).tolist(), [True, False, False, True])
    self.assertAlmostEqual(out["energy"].item(), fe.sum().item(), places=10)
    self.assertAlmostEqual(out["db"].item(), 10 * torch.log10(fe.sum()).item(), places=4)
    self.assertGreater(out["db"].item(), out["foot_db"][0].max().item())  # 합 > 가장 큰 발
    nt = DiffImpactStepNoise(1, "cpu", model=noise.model, no_touchdown_db=-100.0)
    nt.begin_step()
    self.assertEqual(nt.end_step()["db"].item(), -100.0)


if __name__ == "__main__":
  unittest.main()
