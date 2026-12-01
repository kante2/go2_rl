# Unitree Go2 상태 수신

Jetson에서 Unitree SDK2로 DDS 도메인 `0`의 `rt/lowstate`를 구독합니다. 이 토픽은 ROS 2에서 `/lowstate`로 표시됩니다. 수신기는 전체 LowState 메시지를 Jetson의 `/go2/lowstate` 토픽으로 계속 발행합니다. 모터 명령은 발행하지 않습니다.

## 소스 위치

| 경로 | 용도 |
| --- | --- |
| `src/unitree_sdk2/` | C++ 수신기에 사용하는 Unitree SDK2 |
| `src/unitree_go/` | ROS 2에서 `unitree_go/msg/LowState`를 쓰기 위한 메시지 패키지 |
| `src/go2_lowstate.cpp` | Go2 상태 수신기 |

두 의존성 소스는 이 Jetson의 `src/`에 있으며 Git에서는 제외됩니다. 새 체크아웃에서 폴더가 없다면 저장소 루트에서 아래 명령으로 준비하세요. 두 번째 명령은 Jetson에 이미 있는 `~/unitree_ros2`에서 메시지 패키지만 복사합니다.

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2.git src/unitree_sdk2
cp -a "$HOME/unitree_ros2/cyclonedds_ws/src/unitree/unitree_go" src/unitree_go
```

## C++ 수신기 빌드

저장소 루트에서 실행합니다. SDK2 설치 결과와 수신기 실행 파일은 모두 `build/`에 생성됩니다.

```bash
cmake -S src/unitree_sdk2 -B build/sdk2-build \
  -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/sdk2-install"
cmake --install build/sdk2-build
cmake -S . -B build -Dunitree_sdk2_DIR="$PWD/build/sdk2-install/lib/cmake/unitree_sdk2"
cmake --build build
```

## Jetson에서 실행

Go2의 전원을 켜고 Jetson과 이더넷으로 연결합니다. 이 Jetson에서는 Go2 대역의 Jetson 로컬 IPv4 주소인 `192.168.123.99`를 지정합니다.

```bash
source /opt/ros/humble/setup.bash
ros2 launch ./src/launch/go2_lowstate.launch.py local_ip:=192.168.123.99
```

직접 실행하려면 `./build/go2_lowstate 192.168.123.99`를 사용합니다. 수신기는 `Ctrl+C`로 종료할 때까지 실행됩니다.

## ROS 2 메시지 패키지 빌드

`ros2 topic echo` 등에서 `unitree_go` 메시지 타입을 사용할 때 실행합니다. ROS 2 Humble과 `ros-humble-rosidl-generator-dds-idl`이 필요합니다.

```bash
source /opt/ros/humble/setup.bash
colcon --log-base build/ros-log build --base-paths src/unitree_go \
  --build-base build/ros-build --install-base build/ros-install \
  --packages-select unitree_go
source build/ros-install/local_setup.bash
ros2 interface show unitree_go/msg/LowState
```

## Go2와 Livox MID-360 함께 수신

MID-360 드라이버 소스는 `src/livox_ros_driver2/`, Livox SDK는
`src/Livox-SDK2/`에 둡니다. 드라이버는 빌드할 때 바로 옆의 SDK를
함께 컴파일합니다. 이 Jetson에는 두 폴더가 이미 준비되어 있습니다.
새 체크아웃에서 소스가 없다면 저장소 루트에서 다음 명령을 실행하세요.

```bash
mkdir -p build
git clone --single-branch --branch LiDAR \
  https://github.com/hajaemingood/lidar-camera-odometry.git build/lidar-camera-odometry-upstream
cp -a build/lidar-camera-odometry-upstream/src/livox_ros_driver2 \
  build/lidar-camera-odometry-upstream/src/Livox-SDK2 src/
```

드라이버를 빌드합니다.

```bash
sudo apt install libpcl-dev ros-humble-pcl-conversions
source /opt/ros/humble/setup.bash
colcon --log-base build/livox-log build \
  --base-paths src/livox_ros_driver2 \
  --build-base build/livox-build --install-base build/livox-install \
  --packages-select livox_ros_driver2 --cmake-clean-cache --cmake-args -DBUILD_TESTING=OFF
```

Jetson의 MID-360 수신 IP는 `enP8p1s0`에 설정된 `192.168.1.50`입니다.
센서 IP는 원본 저장소 설정의 `192.168.1.164`를 사용합니다. 실제 센서 IP가
다르면 [MID-360 설정](src/launch/config/mid360.json)의 `lidar_configs[0].ip`를
수정하세요. Go2와 MID-360을 한 포트에 연결하는 경우 두 센서가 같은 유선
스위치에 연결되어 있어야 합니다.

```bash
source /opt/ros/humble/setup.bash
source build/livox-install/local_setup.bash
ros2 launch ./src/launch/go2_mid360.launch.py
```

런치는 Go2 상태를 `/go2/lowstate`에 계속 발행하고, MID-360 드라이버는
`/livox/lidar`와 `/livox/imu`를 계속 발행합니다. 다른 터미널에서
아래와 같이 확인할 수 있습니다.

```bash
source /opt/ros/humble/setup.bash
source build/ros-install/local_setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="192.168.123.99"/></Interfaces></General></Domain></CycloneDDS>'

ros2 topic list --no-daemon --spin-time 3 -t
ros2 topic echo /go2/lowstate --qos-reliability best_effort --field foot_force --once
ros2 topic echo /livox/lidar --qos-reliability best_effort --field width --once
```

## 셸 스크립트로 실행

저장소 루트에서 필요한 스크립트 하나를 실행합니다.

```bash
./sh_folder/run_lidar.sh       # MID-360만 실행
./sh_folder/run_go2.sh         # Go2 상태 스트리밍
./sh_folder/run_go2_lidar.sh   # Go2와 MID-360 스트리밍
```

스트리밍을 종료하려면 `Ctrl+C`를 누릅니다.
`local_ip:=192.168.123.99` 등 런치 인자를 스크립트 뒤에 추가할 수 있습니다.

LiDAR만 연결할 때 `run_lidar.sh`는 Jetson의 LiDAR 주소 `192.168.1.50`를 DDS에도 사용합니다. Go2 전용 및 동시 런치는 DDS에 Go2 대역 주소 `192.168.123.99`를 사용합니다.

## MID-360 데이터를 Wi-Fi로 발행

MID-360 센서(`192.168.1.164`)는 Jetson의 유선 주소(`192.168.1.50`)로 데이터를 보냅니다. Jetson은 Wi-Fi 주소(`192.168.0.54`)에서 ROS 2 도메인 `0`으로 `/livox/lidar`와 `/livox/imu`를 계속 발행합니다. Go2는 꺼 둔 상태에서도 실행할 수 있습니다.

저장소 루트에서 다음 명령을 실행합니다.

```bash
bash sh_folder/publish_mid360_data.sh
```

같은 설정을 직접 지정하려면 `./sh_folder/run_lidar.sh local_ip:=192.168.0.54`를 사용합니다. `local_ip`는 ROS 2 DDS의 발행 주소이고, 센서 데이터를 받는 유선 주소는 [MID-360 설정](src/launch/config/mid360.json)에 있습니다.

Jetson의 다른 터미널에서 Wi-Fi 인터페이스를 선택해 확인합니다.

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="192.168.0.54"/></Interfaces></General></Domain></CycloneDDS>'

ros2 topic list --no-daemon --spin-time 3 -t
ros2 topic echo /livox/lidar sensor_msgs/msg/PointCloud2 --qos-reliability best_effort --field width --once
ros2 topic echo /livox/imu sensor_msgs/msg/Imu --qos-reliability best_effort --field angular_velocity --once
```

같은 Wi-Fi에 연결된 다른 PC에서 구독할 때도 도메인 `0`을 사용하고, 위 DDS 설정의 주소에는 그 PC의 Wi-Fi IPv4를 넣습니다. 두 토픽의 실제 데이터 수신은 Jetson에서 확인했습니다.
