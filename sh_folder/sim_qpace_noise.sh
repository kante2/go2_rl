#!/usr/bin/env bash
# QPace 학습 소음 모델(DiffImpact)로 시뮬레이션 소음 dB 를 실시간 예측 -> http://localhost:8082.
# terminal2_simulation.sh 를 --state-port 9881 로 켠 뒤 실행한다.
# 옵션: --target-db (시뮬레이션과 같은 값, 그래프 목표선), --state-port, --web-port, --windows 2 5.
# sim_noise_prediction.sh, sim_record.sh 와는 같은 UDP 포트를 함께 쓸 수 없다.
set -euo pipefail
go2_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$go2_project/scripts/run_go2_docker.sh" \
  python -m src.locomotion_rl.go2_qpace.step_04_evaluation.noise_live "$@"
