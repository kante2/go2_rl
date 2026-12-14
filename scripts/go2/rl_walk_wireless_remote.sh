#!/usr/bin/env bash
# Without --execute this only samples the robot and runs inference.
set -euo pipefail
scripts_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$scripts_dir/run_go2_real_closed_loop.sh" "$@" --input-source wireless
