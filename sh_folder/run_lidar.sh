#!/usr/bin/env bash
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run_go2_lidar.sh" local_ip:=192.168.1.50 start_go2:=false "$@"
