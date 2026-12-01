# Go2와 MID-360 실시간 데이터 수신

Jetson에서 센서 발행기를 직접 실행하고, PC에서는 이 폴더의 `check_*.sh`로 구독한다. 센서 데이터는 **센서 → Jetson 유선 LAN → Jetson Wi-Fi → PC Docker** 경로로 전달된다. SSH는 Jetson 터미널에 접속할 때 사용하고, Wi-Fi 구간의 데이터 전송은 ROS 2 DDS가 담당한다.

| 센서 | PC가 구독하는 토픽 | 메시지 타입 | Wi-Fi DDS 도메인 |
|---|---|---|---|
| Go2 로봇 상태 | `/go2/lowstate` | `unitree_go/msg/LowState` | `23` |
| MID-360 포인트클라우드 | `/livox/lidar` | `sensor_msgs/msg/PointCloud2` | `0` |
| MID-360 내장 IMU | `/livox/imu` | `sensor_msgs/msg/Imu` | `0` |

PC 터미널 하나에서 `ssh cora_1@192.168.0.54`로 접속한 뒤 아래 **Jetson** 명령을 실행한다. 발행기를 실행한 터미널은 열어 둔다. **PC** 명령은 별도의 PC 호스트 터미널에서 실행한다. 구독 스크립트가 프로젝트 컨테이너 `unitree-rl-mjlab`을 사용하므로 Docker 셸에 따로 들어갈 필요는 없다. 처음 컨테이너를 준비할 때는 [Docker 설정 문서](../docker/README.md)를 참고한다.

## Go2 상태

**Jetson에서 발행**

```bash
~/go2_rl/sh_folder/publish_go2_data.sh
```

Jetson은 Go2 측 유선 주소 `192.168.123.99`에서 도메인 `0`의 `/lowstate`를 받고, Wi-Fi 주소 `192.168.0.54`에서 도메인 `23`의 `/go2/lowstate`로 발행한다.

**PC에서 확인**

```bash
# 연결 확인용으로 로봇 tick 한 건 출력
~/go2_rl/sh_folder/check_go2_data.sh --once --field tick

# 전체 메시지를 연속 출력. Ctrl+C로 종료
~/go2_rl/sh_folder/check_go2_data.sh
```

기본 출력에는 IMU, 전체 `motor_state` 배열, 발 힘, 배터리, 무선 리모컨, CRC 등 `LowState`의 모든 필드가 포함된다. `--once`만 붙이면 전체 메시지 한 건을 볼 수 있다. [Go2 구독 스크립트](check_go2_data.sh)

**PC에 MCAP으로 기록**

```bash
~/go2_rl/scripts/record_go2_jetson.sh 30
```

첫 메시지를 받은 뒤 30초 동안 기록한다. 시간을 생략하면 10초다. 결과는 PC의 `~/go2_rl/src/db_collector/data/jetson_lowstate_*/`에 저장되고, rosbag의 기록 시각은 PC 컨테이너 수신 시각이다. [Go2 기록 스크립트](../scripts/record_go2_jetson.sh)

## MID-360 포인트클라우드와 내장 IMU

**Jetson에서 발행**

```bash
~/go2_rl/sh_folder/publish_mid360_data.sh
```

이 명령 하나가 LiDAR와 내장 IMU를 함께 발행한다. Go2 전원이 꺼져 있어도 사용할 수 있다. 센서 `192.168.1.164`의 데이터는 Jetson 유선 주소 `192.168.1.50`으로 들어오고, ROS 토픽은 Jetson Wi-Fi 주소 `192.168.0.54`로 발행된다.

**PC에서 확인**

```bash
# 두 토픽에서 헤더를 한 건씩 받아 연결 확인
~/go2_rl/sh_folder/check_mid360_data.sh --once --field header

# 포인트클라우드와 IMU의 전체 메시지를 연속 출력
~/go2_rl/sh_folder/check_mid360_data.sh
```

출력 앞의 `# /livox/lidar`와 `# /livox/imu`로 메시지를 구분한다. 실장비 확인에서는 두 헤더 모두 `frame_id: livox_frame`이었다. 한 토픽만 볼 때는 선택 옵션을 **첫 번째 인자**로 넣는다. [MID-360 구독 스크립트](check_mid360_data.sh)

```bash
# 포인트클라우드 한 건의 너비 확인. 원본 데이터 바이트까지 보려면 --field width를 생략
~/go2_rl/sh_folder/check_mid360_data.sh --lidar-only --once --field width

# MID-360 IMU 각속도 세 축을 연속 출력
~/go2_rl/sh_folder/check_mid360_data.sh --imu-only --field angular_velocity
```

## 출력이 없을 때

1. **Jetson 발행 터미널**에서 해당 `publish_*.sh`가 계속 실행 중인지 확인한다. Jetson에서 `ros2 topic echo /lowstate`로 값이 보이는 것은 로봇에서 Jetson까지의 수신을 확인한 것이다. PC에서 보려면 Wi-Fi 발행기도 실행 중이어야 한다.
2. **Jetson에서** `ip -br -4 addr`로 Wi-Fi 주소와 사용 중인 센서의 유선 주소를 확인한다. MID-360 드라이버를 유선 DDS 주소로만 실행했다면 해당 드라이버를 `Ctrl+C`로 종료한 뒤 `publish_mid360_data.sh`로 실행한다.
3. **PC에서** `ip route get 192.168.0.54`로 Jetson까지의 경로를 확인하고 위의 한 건 수신 명령을 다시 실행한다. 발행 설정을 직접 바꾼 경우 Go2는 `GO2_DOMAIN_ID`와 `GO2_TOPIC`, MID-360은 `MID360_DOMAIN_ID`를 발행기와 맞춘다.

PC에서 `Ctrl+C`를 누르면 해당 구독이 끝난다. Jetson 발행을 종료할 때는 Jetson 발행 터미널에서 `Ctrl+C`를 누른다.
