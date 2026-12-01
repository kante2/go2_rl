"""DDS discovery and full-message echo for sensors published by the Jetson."""
import os
import socket
import sys


JETSON_WIFI = "192.168.0.54"


def configure_dds(domain):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((JETSON_WIFI, 9))
        local_ip = sock.getsockname()[0]
    wifi = (
        f'<Domain Id="{domain}"><General><Interfaces><NetworkInterface address="{local_ip}"/>'
        '</Interfaces><AllowMulticast>spdp</AllowMulticast></General>'
        '<Discovery><ParticipantIndex>auto</ParticipantIndex>'
        f'<Peers><Peer address="{JETSON_WIFI}"/></Peers></Discovery></Domain>'
    )
    os.environ.pop("ROS_LOCALHOST_ONLY", None)
    os.environ.update(RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
                      CYCLONEDDS_URI=f"<CycloneDDS>{wifi}</CycloneDDS>")


def echo_topic(domain, topic, msg_type, options):
    configure_dds(domain)
    os.environ["ROS_DOMAIN_ID"] = str(domain)
    os.execvp("ros2", ["ros2", "topic", "echo", topic, msg_type, "--full-length",
                       "--qos-reliability", "best_effort", "--no-daemon", *options])


if __name__ == "__main__":
    domain, topic, msg_type, *options = sys.argv[1:]
    echo_topic(int(domain), topic, msg_type, options)
