#!/usr/bin/env bash
# Run on the PC. Record the Jetson Wi-Fi topic directly over DDS.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
seconds=${1:-10}
if [[ ! $seconds =~ ^[1-9][0-9]*$ || $# -gt 1 ]]; then
  echo 'Usage: bash scripts/record_go2_jetson.sh [positive integer seconds]' >&2
  exit 2
fi
exec bash scripts/run_go2_docker.sh env GO2_DOMAIN_ID="${GO2_DOMAIN_ID:-23}" GO2_TOPIC="${GO2_TOPIC:-/go2/lowstate}" \
  go2-real-python src/db_collector/scripts/jetson_lowstate.py record "$seconds"
