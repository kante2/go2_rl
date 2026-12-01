from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    receiver = Path(__file__).resolve().parents[2] / 'build' / 'go2_lowstate'
    return LaunchDescription([
        DeclareLaunchArgument(
            'local_ip',
            default_value='192.168.123.99',
            description='Jetson IPv4 address on the Go2 Ethernet network',
        ),
        ExecuteProcess(
            cmd=[str(receiver), LaunchConfiguration('local_ip')],
            output='screen',
        ),
    ])
