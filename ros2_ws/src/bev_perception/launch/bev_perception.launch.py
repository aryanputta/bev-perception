"""
ROS2 launch file for BEV perception node.

Usage:
    ros2 launch bev_perception bev_perception.launch.py \
        model_path:=/path/to/bevnet_traced.pt \
        device:=cuda
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model_path",    default_value=""),
        DeclareLaunchArgument("device",        default_value="cuda"),
        DeclareLaunchArgument("score_thresh",  default_value="0.15"),

        Node(
            package="bev_perception",
            executable="bev_perception_node",
            name="bev_perception",
            parameters=[{
                "model_path":   LaunchConfiguration("model_path"),
                "device":       LaunchConfiguration("device"),
                "score_thresh": LaunchConfiguration("score_thresh"),
                "publish_bev_image": True,
            }],
            remappings=[
                ("/camera/front/image_raw",       "/sensors/camera_front/image_raw"),
                ("/camera/front_left/image_raw",  "/sensors/camera_front_left/image_raw"),
                ("/camera/front_right/image_raw", "/sensors/camera_front_right/image_raw"),
                ("/camera/back/image_raw",        "/sensors/camera_back/image_raw"),
                ("/camera/back_left/image_raw",   "/sensors/camera_back_left/image_raw"),
                ("/camera/back_right/image_raw",  "/sensors/camera_back_right/image_raw"),
            ],
            output="screen",
        ),
    ])
