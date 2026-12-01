from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    launch_dir = Path(__file__).resolve().parent
    local_ip = LaunchConfiguration('local_ip')
    return LaunchDescription([
        DeclareLaunchArgument('local_ip', default_value='192.168.123.99'),
        DeclareLaunchArgument('start_go2', default_value='true'),
        DeclareLaunchArgument(
            'lidar_config',
            default_value=str(launch_dir / 'config' / 'mid360.json'),
        ),
        SetEnvironmentVariable('ROS_DOMAIN_ID', '0'),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '0'),
        SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp'),
        SetEnvironmentVariable('CYCLONEDDS_URI', [
            '<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="',
            local_ip,
            '"/></Interfaces></General></Domain></CycloneDDS>',
        ]),
        Node(
            package='livox_ros_driver2',
            executable='livox_ros_driver2_node',
            name='livox_lidar_publisher',
            output='screen',
            parameters=[{
                'xfer_format': 0,
                'frame_id': 'livox_frame',
                'user_config_path': LaunchConfiguration('lidar_config'),
            }],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / 'go2_lowstate.launch.py')),
            launch_arguments={'local_ip': local_ip}.items(),
            condition=IfCondition(LaunchConfiguration('start_go2')),
        ),
    ])
