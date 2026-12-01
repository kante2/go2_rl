#!/usr/bin/env bash
# Jetson에서 실행. Go2 유선 LowState를 Wi-Fi ROS 2 토픽으로 발행한다.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /opt/ros/humble/setup.bash
source "$HOME/unitree_ros2/cyclonedds_ws/install/local_setup.bash"
exec /usr/bin/python3 src/db_collector/scripts/jetson_lowstate.py publish
