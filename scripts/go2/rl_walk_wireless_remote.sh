#!/usr/bin/env bash
# Without --execute this only samples the robot and runs inference.
set -euo pipefail
scripts_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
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
exec bash "$scripts_dir/run_go2_real_closed_loop.sh" "$@" --input-source wireless
