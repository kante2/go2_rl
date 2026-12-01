"""MuJoCo 시뮬레이션 상태 → QPace 학습용 소음 모델(DiffImpact) → 실시간 dB 웹 UI.

simulation.py --state-port 9881 이 물리 스텝(200 Hz)마다 보내는 UDP 상태를 받아, 학습 환경(cncp_env.py)과
같은 입력·같은 착지 판정·같은 계산(DiffImpactStepNoise, 불확실성 반영, 발별 하한)으로 착지 에너지를 구한다.

표시 값
  로봇 소음 [dB]  = 10·log10(Σ 착지 에너지 / 구간 길이)  — 학습 로그 QPace/robot_power_db, 목표 dB 와 같은 단위
  착지 dB         = 착지 한 번의 에너지 10·log10(E_i)        — 학습 로그 QPace/touchdown_step_db 와 같은 단위
  (dB re FS², A-가중, 배경 제외, 마이크 미보정)

실행 (저장소 루트):  bash sh_folder/sim_qpace_noise.sh   → http://localhost:8082
predict_sim.py, sim_record.sh 와는 같은 UDP 포트를 함께 쓸 수 없다.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from ..step_02_learning.costs import NoiseCostCfg
from ..step_02_learning.mdp.noise_condition import NoiseConditionCfg
from ..step_02_learning.noise_model import DEFAULT_TABLE, LEGS, DiffImpactNoiseModel, DiffImpactStepNoise
from ..step_02_learning.noise_model.touchdown_features import quat_rotate

HTML = Path(__file__).with_name("noise_live.html")
HISTORY_S = 30.0  # UI 에 보내는 기록 길이 [s]
LEVEL_EVERY_S = 0.05  # 소음 곡선 점 간격 [s]


def parse_packet(packet):
  """simulation.py NoiseStateSender 패킷 → DiffImpactStepNoise.sample 인자 (B = 1, Unitree FR, FL, RR, RL 순서)."""
  low, raw = packet["low"], packet["raw"]
  t = lambda values, *shape: torch.tensor(values, dtype=torch.float32).reshape(1, *shape)  # noqa: E731
  quat = t(low[4:8], 4)
  foot_vel_b = t(raw["foot_vel_b"], 4, 3)  # 발 − 몸통 속도, 몸체 좌표
  foot_vel_rel_w = quat_rotate(quat, foot_vel_b)  # 학습과 같은 월드 좌표로 되돌린다
  force = t(raw["foot_force_vec"], 4, 3).norm(dim=-1)  # MuJoCo 접촉력 크기 (공중 보정값 없음, 학습과 같음)
  return (foot_vel_rel_w, t(raw["foot_pos_b"], 4, 3), force, t(low[11:23], 12), t(raw["tau"], 12), quat,
          t(raw["command"], 3))


class LiveNoise:
  """착지별 에너지를 받아 시뮬레이션 시각 기준으로 구간 소음을 계산하고 UI 상태를 보관한다."""

  def __init__(self, windows, target_db, condition: NoiseConditionCfg, model_path: str | None):
    cost = NoiseCostCfg()
    model = DiffImpactNoiseModel(model_path or DEFAULT_TABLE, "cpu")
    self.noise = DiffImpactStepNoise(
      1, "cpu", model=model, foot_floor_db=cost.foot_floor_db, uncertainty_k=cost.uncertainty_k,
      uncertainty_max_db=cost.uncertainty_max_db, contact_threshold=cost.contact_force_threshold)
    self.windows = tuple(windows)
    self.lock = threading.Lock()
    self.meta = {
      "target_db": target_db, "min_db": condition.min_db, "max_db": condition.max_db,
      "reference_db": condition.reference_db, "windows": list(self.windows),
      "model": Path(model_path or DEFAULT_TABLE).name,
      "features": list(model.features),
    }
    self.restart(None)

  def restart(self, session):
    self.session, self.tick = session, None
    self.noise.reset(slice(None))
    self.energy = deque()  # (sim_time, energy) — 착지가 있었던 물리 스텝만
    self.levels = deque()  # (sim_time, [window 별 dB])
    self.touchdowns = deque()  # (sim_time, leg, dB, σ, ood, speed)
    self.next_level = 0.0
    self.sim_time = 0.0
    self.start_time = None
    self.total_touchdowns = 0
    self.command = [0.0, 0.0, 0.0]
    self.received_wall = None
    self.base_speed = 0.0

  def add(self, packet):
    session, tick, sim_time = packet["session"], int(packet["tick"]), float(packet["sim_time"])
    if session != self.session or (self.tick is not None and tick != self.tick + 1):
      # 새 실행 또는 패킷 손실: 착지 이력이 끊겼으므로 처음부터 다시 추적한다.
      self.restart(session)
    self.tick = tick
    if self.start_time is None:
      self.start_time = sim_time
    self.noise.begin_step()
    self.noise.sample(*parse_packet(packet))
    out = self.noise.end_step()
    self.sim_time, self.received_wall = sim_time, time.time()
    self.command = list(packet["raw"]["command"])
    vel = packet["raw"]["base_lin_vel_w"]
    self.base_speed = math.hypot(vel[0], vel[1])
    if bool(out["touchdown"][0]):
      energy = float(out["energy"][0])
      self.energy.append((sim_time, energy))
      n = self.noise.count[0]
      for leg in range(4):
        if n[leg] > 0:
          self.touchdowns.append((sim_time, LEGS[leg], float(out["foot_db"][0, leg]), float(self.noise.db_std[0, leg]),
                                  float(self.noise.ood[0, leg]), float(self.noise.speed[0, leg])))
          self.total_touchdowns += 1
    while self.energy and self.energy[0][0] < sim_time - max(self.windows + (HISTORY_S,)):
      self.energy.popleft()
    while self.touchdowns and self.touchdowns[0][0] < sim_time - HISTORY_S:
      self.touchdowns.popleft()
    if sim_time >= self.next_level:
      self.levels.append((sim_time, [self.level(w) for w in self.windows]))
      self.next_level = sim_time + LEVEL_EVERY_S
      while self.levels and self.levels[0][0] < sim_time - HISTORY_S:
        self.levels.popleft()

  def level(self, window):
    """최근 window 초의 로봇 소음 dB = 10·log10(Σ E / T). 시작 직후에는 지난 시간만큼으로 나눈다."""
    span = min(window, self.sim_time - self.start_time + 0.005)
    total = sum(e for t, e in self.energy if t > self.sim_time - window)
    return 10.0 * math.log10(total / span) if total > 0 else None

  def snapshot(self):
    with self.lock:
      recent = [td for td in self.touchdowns if td[0] > self.sim_time - 5.0]
      span = min(5.0, self.sim_time - (self.start_time or 0.0) + 0.005)
      stats = {
        "contacts_per_s": len(recent) / span if span > 0 else 0.0,
        "mean_td_db": sum(td[2] for td in recent) / len(recent) if recent else None,
        "mean_std_db": sum(td[3] for td in recent) / len(recent) if recent else None,
        "ood_frac": sum(td[4] > 0 for td in recent) / len(recent) if recent else None,
        "contact_speed": sum(td[5] for td in recent) / len(recent) if recent else None,
      }
      return {
        "meta": self.meta, "connected": self.received_wall is not None and time.time() - self.received_wall < 1.0,
        "sim_time": self.sim_time, "command": self.command, "base_speed": self.base_speed,
        "total_touchdowns": self.total_touchdowns, "stats": stats,
        "levels": [[round(t, 3), *[None if v is None else round(v, 2) for v in vals]] for t, vals in self.levels],
        "touchdowns": [[round(t, 3), leg, round(db, 2), round(sd, 2)] for t, leg, db, sd, _, _ in self.touchdowns],
      }


def serve(live: LiveNoise, host: str, port: int):
  class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
      if self.path.startswith("/data"):
        body, kind = json.dumps(live.snapshot(), allow_nan=False).encode(), "application/json"
      elif self.path in ("/", "/index.html"):
        body, kind = HTML.read_bytes(), "text/html; charset=utf-8"
      else:
        self.send_error(404)
        return
      self.send_response(200)
      self.send_header("Content-Type", kind)
      self.send_header("Cache-Control", "no-store")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def log_message(self, *args):
      pass

  server = ThreadingHTTPServer((host, port), Handler)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  return server


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--state-port", type=int, default=9881, help="simulation.py --state-port 와 같은 값")
  parser.add_argument("--web-port", type=int, default=8082)
  parser.add_argument("--web-host", default="127.0.0.1")
  parser.add_argument("--target-db", type=float, help="그래프에 표시할 목표 dB (시뮬레이션 --target-db 와 같게). 기본 reference_db")
  parser.add_argument("--windows", type=float, nargs="+", default=[2.0, 5.0], help="소음 평균 구간 [s]")
  parser.add_argument("--model", help="DiffImpact 앙상블 .pt (기본: 학습에 쓴 noise_model/diffimpact_ensemble.pt)")
  args = parser.parse_args()

  torch.set_num_threads(1)
  condition = NoiseConditionCfg()
  target = condition.reference_db if args.target_db is None else args.target_db
  live = LiveNoise(args.windows, target, condition, args.model)
  serve(live, args.web_host, args.web_port)
  receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  receiver.bind(("127.0.0.1", args.state_port))
  receiver.settimeout(0.2)
  print(f"DiffImpact (QPace 학습 소음 모델) · UDP {args.state_port} 대기 중\n"
        f"UI: http://localhost:{args.web_port}   목표 {target:g} dB (학습 범위 {condition.min_db:g}..{condition.max_db:g})\n"
        f"Ctrl+C 로 종료.", flush=True)
  last_print = 0.0
  try:
    while True:
      try:
        payload, _ = receiver.recvfrom(65536)
      except socket.timeout:
        continue
      try:
        packet = json.loads(payload)
        with live.lock:
          live.add(packet)
      except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        print(f"bad packet: {error}", flush=True)
        continue
      now = time.monotonic()
      if now - last_print >= 2.0:
        last_print = now
        level = live.level(live.windows[0])
        text = "착지 없음" if level is None else f"{level:.1f} dB"
        print(f"t={live.sim_time:7.1f}s  소음({live.windows[0]:g}s)={text}  착지 {live.total_touchdowns}", flush=True)
  except KeyboardInterrupt:
    pass
  finally:
    receiver.close()


if __name__ == "__main__":
  main()
