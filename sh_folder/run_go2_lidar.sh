#!/usr/bin/env bash
set -e

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
livox_setup="$project_dir/build/livox-install/local_setup.bash"
livox_node="$project_dir/build/livox-install/livox_ros_driver2/lib/livox_ros_driver2/livox_ros_driver2_node"
if [[ ! -f "$livox_setup" || ! -x "$livox_node" ]]; then
    printf 'Build livox_ros_driver2 first. See %s/README.md.\n' "$project_dir" >&2
    exit 1
fi

source /opt/ros/humble/setup.bash
source "$livox_setup"
exec ros2 launch "$project_dir/src/launch/go2_mid360.launch.py" "$@"
