"""Bridge Go2 LowState on the Jetson and subscribe on the PC over ROS 2 DDS."""
import os
import socket
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from unitree_go.msg import LowState


JETSON_WIFI = "192.168.0.54"
ROBOT_IP_LOCAL = "192.168.123.99"
WIFI_DOMAIN = 23
TOPIC = "/go2/lowstate"
TYPE = "unitree_go/msg/LowState"


def configure_dds(on_jetson):
    if on_jetson:
        local_ip = JETSON_WIFI
        peers = ""
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((JETSON_WIFI, 9))
            local_ip = sock.getsockname()[0]
        peers = f'<Peers><Peer address="{JETSON_WIFI}"/></Peers>'
    wifi = (
        f'<Domain Id="{WIFI_DOMAIN}"><General><Interfaces><NetworkInterface address="{local_ip}"/>'
        '</Interfaces><AllowMulticast>false</AllowMulticast></General>'
        f'<Discovery><ParticipantIndex>auto</ParticipantIndex>{peers}</Discovery></Domain>'
    )
    robot = (
        f'<Domain Id="0"><General><Interfaces><NetworkInterface address="{ROBOT_IP_LOCAL}"/>'
        '</Interfaces></General></Domain>' if on_jetson else ""
    )
    os.environ.pop("ROS_LOCALHOST_ONLY", None)
    os.environ.update(RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
                      CYCLONEDDS_URI=f"<CycloneDDS>{robot}{wifi}</CycloneDDS>")


@contextmanager
def ros_node(name, domain):
    context = Context()
    context.init(domain_id=domain)
    try:
        node = rclpy.create_node(name, context=context, enable_rosout=False,
                                 start_parameter_services=False)
        try:
            yield node
        finally:
            node.destroy_node()
    finally:
        context.try_shutdown()


@contextmanager
def executor_for(node):
    executor = SingleThreadedExecutor(context=node.context)
    executor.add_node(node)
    try:
        yield executor
    finally:
        executor.shutdown()


def publish():
    configure_dds(on_jetson=True)
    with ros_node("go2_wired_receiver", 0) as wired, ros_node("go2_jetson_publisher", WIFI_DOMAIN) as wifi:
        publisher = wifi.create_publisher(LowState, TOPIC, qos_profile_sensor_data)
        wired.create_subscription(LowState, "/lowstate", publisher.publish, qos_profile_sensor_data, raw=True)
        print(f"Jetson: /lowstate (유선, domain 0) → {TOPIC} (Wi-Fi, domain {WIFI_DOMAIN})", flush=True)
        with executor_for(wired) as executor:
            executor.spin()


def record(node, seconds):
    import rosbag2_py as bag

    output = Path(__file__).resolve().parents[1] / "data"
    path = output / ("jetson_lowstate_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    writer = None
    first = None
    count = 0

    def save(message):
        nonlocal writer, first, count
        stamp = time.time_ns()  # Unix receive time in the PC container.
        if writer is None:
            output.mkdir(parents=True, exist_ok=True)
            writer = bag.SequentialWriter()
            writer.open(bag.StorageOptions(uri=str(path), storage_id="mcap"), bag.ConverterOptions("", ""))
            writer.create_topic(bag.TopicMetadata(id=0, name=TOPIC, type=TYPE, serialization_format="cdr"))
            first = time.monotonic()
        writer.write(TOPIC, message, stamp)
        count += 1

    node.create_subscription(LowState, TOPIC, save, qos_profile_sensor_data, raw=True)
    start = time.monotonic()
    try:
        with executor_for(node) as executor:
            while first is None or time.monotonic() - first < seconds:
                executor.spin_once(timeout_sec=0.2)
                if first is None and time.monotonic() - start >= 10:
                    raise SystemExit(f"Docker: {TOPIC} 메시지가 10초 동안 도착하지 않았습니다.")
    finally:
        if writer is not None:
            writer.close()
            print(f"{count} LowState messages saved to {path}", flush=True)


def view(node, screen):
    latest = None
    arrival = None
    total = 0

    def receive(data):
        nonlocal latest, arrival, total
        latest = data
        arrival = time.monotonic()
        total += 1

    node.create_subscription(LowState, TOPIC, receive, qos_profile_sensor_data, raw=True)
    rate_start = time.monotonic()
    base_count = 0
    hz = None
    last_tick = None
    tick_changed_at = rate_start

    def display():
        nonlocal rate_start, base_count, hz, last_tick, tick_changed_at
        now = time.monotonic()
        if now - rate_start >= 1:
            hz = (total - base_count) / (now - rate_start)
            rate_start, base_count = now, total
        lines = [f"{TOPIC}   |   Jetson 발행 → PC Docker 구독   |   Ctrl+C 종료"]
        if latest is None:
            lines.append("첫 메시지 대기 중…")
        else:
            state = deserialize_message(latest, LowState)
            if state.tick != last_tick:
                last_tick, tick_changed_at = state.tick, now
            age = now - arrival
            if age >= 1:
                status = f"수신 중단 · 마지막 샘플 {age:.1f}초 전"
            elif now - tick_changed_at >= 1:
                status = "tick 갱신 대기"
            else:
                status = "수신 중"
            rate = "측정 중" if hz is None else f"{hz:.1f} Hz"
            lines.extend([
                f"{status}   |   {rate}   |   누적 {total}건   |   tick {state.tick}",
                "IMU RPY (rad)   " + "  ".join(f"{v:+.3f}" for v in state.imu_state.rpy),
                "다리    발 힘     hip(rad)   thigh(rad)   calf(rad)",
            ])
            for i, leg in enumerate(("FR", "FL", "RR", "RL")):
                motors = state.motor_state[3 * i:3 * i + 3]
                angles = "  ".join(f"{motor.q:+10.3f}" for motor in motors)
                lines.append(f"{leg}     {state.foot_force[i]:4d}   {angles}")
        print(("\033[H\033[J" if screen else "") + "\n".join(lines), flush=True)

    node.create_timer(0.2, display)
    with executor_for(node) as executor:
        executor.spin()


def main(args):
    if args == ["publish"]:
        publish()
        return
    configure_dds(on_jetson=False)
    with ros_node("go2_pc_subscriber", WIFI_DOMAIN) as node:
        if args in (["view"], ["view", "--screen"]):
            view(node, "--screen" in args)
        elif len(args) == 2 and args[0] == "record" and int(args[1]) > 0:
            record(node, int(args[1]))
        else:
            raise SystemExit("Usage: publish | view [--screen] | record SECONDS")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
