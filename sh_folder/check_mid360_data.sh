#!/usr/bin/env bash
# PC Docker에서 MID-360 포인트클라우드와 내장 IMU를 함께 구독한다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec bash scripts/run_go2_docker.sh go2-real-python src/db_collector/scripts/mid360_echo.py \
  "${MID360_DOMAIN_ID:-0}" "$@"
