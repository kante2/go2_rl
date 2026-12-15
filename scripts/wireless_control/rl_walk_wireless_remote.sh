#!/usr/bin/env bash
# Without --execute this only samples the robot and runs inference.
set -euo pipefail
scripts_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GO2_NETWORK_INTERFACE="${GO2_NETWORK_INTERFACE:-${O2_NETWORK_INTERFACE:-}}"
# Prefer the single interface on the Go2 subnet, including USB Ethernet adapters.
if [[ -z "${GO2_NETWORK_INTERFACE:-}" ]] && command -v ip >/dev/null; then
  mapfile -t interfaces < <(ip -o -4 addr show up | awk '$4 ~ /^192\.168\.123\./ {print $2}' | sort -u)
  if (( ${#interfaces[@]} > 1 )); then
    echo "Multiple Go2 interfaces: ${interfaces[*]}. Set GO2_NETWORK_INTERFACE." >&2
    exit 2
  fi
  if (( ${#interfaces[@]} == 1 )); then
    export GO2_NETWORK_INTERFACE="${interfaces[0]}"
  fi
fi
echo "Go2 network interface: ${GO2_NETWORK_INTERFACE:-enp3s0}"
runner=(bash "$scripts_dir/run_go2_real_closed_loop.sh")
args=()
for arg in "$@"; do
  if [[ "$arg" == --record ]]; then
    runner=(python3 "$scripts_dir/../src/db_collector/wireless_recorder.py"
            bash "$scripts_dir/run_go2_real_closed_loop.sh")
  else
    if [[ "$arg" == --help || "$arg" == -h ]]; then
      echo 'Wireless launcher option: --record  START begins/saves a UMIK-1 and velocity recording.'
      echo 'After READY: center both sticks and hold SELECT alone for 2 s to return to Sport Mode.'
    fi
    args+=("$arg")
  fi
done
# argparse uses the last value when the operator supplies an explicit speed limit.
exec "${runner[@]}" --speed 1.0 --lateral-speed 0.3 --yaw-rate 0.5 "${args[@]}" --input-source wireless
