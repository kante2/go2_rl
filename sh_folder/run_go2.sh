#!/usr/bin/env bash
set -e

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
exec ros2 launch "$project_dir/src/launch/go2_lowstate.launch.py" "$@"
