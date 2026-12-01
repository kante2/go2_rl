"""Echo both MID-360 topics, keeping each complete ROS message together."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from jetson_dds import configure_dds, echo_topic


TOPICS = {"/livox/lidar": "sensor_msgs/msg/PointCloud2", "/livox/imu": "sensor_msgs/msg/Imu"}


def echo_output(topic, process, csv, output_lock):
    output = sys.stdout.buffer
    label = f"# {topic}\n".encode()
    message = bytearray()
    for line in process.stdout:
        message.extend(line)
        if line == b"---\n" or csv:
            with output_lock:
                output.write(label)
                output.write(message)
                output.flush()
            message.clear()
    if message:
        with output_lock:
            output.write(label)
            output.write(message)
            output.flush()
    if process.wait():
        raise SystemExit(f"{topic}: ros2 topic echo exited with code {process.returncode}")


def main(domain, options):
    single_topic = {"--imu-only": "/livox/imu", "--lidar-only": "/livox/lidar"}
    if options and options[0] in single_topic:
        topic = single_topic[options[0]]
        echo_topic(int(domain), topic, TOPICS[topic], options[1:])
    if "--help" in options or "-h" in options:
        print("Usage: check_mid360_data.sh [--imu-only | --lidar-only] [ros2 topic echo options]",
              flush=True)
        os.execlp("ros2", "ros2", "topic", "echo", "--help")
    configure_dds(int(domain))
    os.environ.update(ROS_DOMAIN_ID=domain, PYTHONUNBUFFERED="1")
    output_lock = Lock()
    processes = []
    with ThreadPoolExecutor(max_workers=len(TOPICS)) as workers:
        try:
            readers = []
            for topic, msg_type in TOPICS.items():
                cmd = ["ros2", "topic", "echo", topic, msg_type, "--full-length",
                       "--qos-reliability", "best_effort", "--no-daemon", *options]
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE)
                processes.append(process)
                readers.append(workers.submit(echo_output, topic, process, "--csv" in options, output_lock))
            for reader in as_completed(readers):
                reader.result()
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2:])
    except KeyboardInterrupt:
        pass
