#!/usr/bin/env bash
# Publish MID-360 /livox/lidar and /livox/imu on the Jetson Wi-Fi (DDS domain 0).
set -e
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_go2_lidar.sh" start_go2:=false local_ip:=192.168.0.54 "$@"
