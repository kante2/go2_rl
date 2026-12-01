"""Subscribe to the Jetson's Go2 LowState from the PC over ROS 2 DDS."""
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from unitree_go.msg import LowState

from jetson_dds import configure_dds, echo_topic


WIFI_DOMAIN = int(os.environ.get("GO2_DOMAIN_ID", "23"))
TOPIC = os.environ.get("GO2_TOPIC", "/go2/lowstate")
TYPE = "unitree_go/msg/LowState"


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


def main(args):
    if args[:1] == ["echo"]:
        echo_topic(WIFI_DOMAIN, TOPIC, TYPE, args[1:])
    elif len(args) == 2 and args[0] == "record" and int(args[1]) > 0:
        configure_dds(WIFI_DOMAIN)
        with ros_node("go2_pc_subscriber", WIFI_DOMAIN) as node:
            record(node, int(args[1]))
    else:
        raise SystemExit("Usage: echo [ros2 topic echo options] | record SECONDS")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
