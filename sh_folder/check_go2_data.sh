#!/usr/bin/env bash
# PC 호스트 또는 프로젝트 컨테이너에서 Jetson Wi-Fi의 토픽을 구독하고 수신 메시지의 모든 필드를 출력한다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_go2_docker.sh env GO2_DOMAIN_ID="${GO2_DOMAIN_ID:-23}" GO2_TOPIC="${GO2_TOPIC:-/go2/lowstate}" \
  go2-real-python src/db_collector/scripts/jetson_lowstate.py echo "$@"
