#!/usr/bin/env bash
# 마이크 소음 dB 실시간 UI (호스트, ROS 없음 → R2에 영향 없음). 브라우저: http://localhost:8083
#
#   bash sh_folder/mic_db_ui.sh --target-db "$TARGET_DB"
#       로봇 UMIK-1 마이크를 직접 연다. record_session.sh 녹화와 동시에 쓰지 말 것 (마이크 충돌).
#   bash sh_folder/mic_db_ui.sh --follow --target-db "$TARGET_DB" --data-dir "$DATA_DIR"
#       마이크를 열지 않고 record_session.sh가 녹화 중인 소리를 따라 읽는다 (녹화와 함께 사용).
#       record_session이 켜져 있으면 녹화 대기 중에도 실시간 dB가 나오고 (record_session의 실시간 마이크 모니터),
#       녹화(Enter)마다 평균을 표에 남긴다. record_session이 꺼져 있으면 아무 값도 안 나온다.
#
# 로봇 상태(발 접촉력·속도·자세, 실로봇/시뮬 따로)는 record_session.sh가 켜져 있으면 함께 표시된다
# (record_session --ui-port 9921 → 이 UI --state-port 9921; 이 UI는 ROS/DDS에 붙지 않는다).
#
# 그 밖의 옵션: --web-port 8084, --background-db -63.2, --state-port 9921, --host / --card / --device (mic 방식)
set -euo pipefail
go2_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$go2_project"
exec python3 src/db_collector/live_db/server.py --host unitree@192.168.123.18 --card UMIK1 "$@"
