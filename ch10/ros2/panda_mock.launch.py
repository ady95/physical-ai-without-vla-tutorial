"""10-4. MoveIt 2 Panda 데모(moveit_resources_panda_moveit_config/demo.launch.py)에서 RViz와 DB를 뺀 화면 없는 실행.

ros2_control의 mock_components(가상 하드웨어)가 관절 명령을 그대로 따라간다. 물리·충돌·물체는 없다.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    cfg = (MoveItConfigsBuilder("moveit_resources_panda")
           .robot_description(file_path="config/panda.urdf.xacro",
                              mappings={"ros2_control_hardware_type": "mock_components"})
           .robot_description_semantic(file_path="config/panda.srdf")
           .trajectory_execution(file_path="config/gripper_moveit_controllers.yaml")
           .planning_pipelines(pipelines=["ompl", "pilz_industrial_motion_planner"])
           .to_moveit_configs())
    controllers = os.path.join(get_package_share_directory("moveit_resources_panda_moveit_config"), "config",
                               "ros2_controllers.yaml")
    spawn = lambda name: Node(package="controller_manager", executable="spawner",  # noqa: E731
                              arguments=[name, "-c", "/controller_manager"])
    return LaunchDescription([
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["0", "0", "0", "0", "0", "0", "world", "panda_link0"]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[cfg.robot_description]),
        Node(package="moveit_ros_move_group", executable="move_group", output="screen", parameters=[cfg.to_dict()]),
        Node(package="controller_manager", executable="ros2_control_node", parameters=[controllers],
             remappings=[("/controller_manager/robot_description", "/robot_description")], output="screen"),
        spawn("joint_state_broadcaster"), spawn("panda_arm_controller"), spawn("panda_hand_controller"),
    ])
