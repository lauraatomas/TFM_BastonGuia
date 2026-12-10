#!/usr/bin/env python3
"""Run the mapless stack on an existing Gazebo session or rosbag."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    use_sim_time = LaunchConfiguration('use_sim_time')
    use_sim_imu = LaunchConfiguration('use_sim_imu')
    run_debug_visualizer = LaunchConfiguration('run_debug_visualizer')
    rviz = LaunchConfiguration('rviz')
    params_file = PathJoinSubstitution(
        [FindPackageShare('mapless_cane_sim'), 'config', 'mapless_sim.yaml']
    )
    rviz_file = PathJoinSubstitution(
        [FindPackageShare('mapless_cane_sim'), 'rviz', 'mapless_debug.rviz']
    )
    common = [params_file, {'use_sim_time': use_sim_time}]

    return LaunchDescription(
        [
            DeclareLaunchArgument('use_sim_time', default_value='true'),
            DeclareLaunchArgument('use_sim_imu', default_value='true'),
            DeclareLaunchArgument('run_debug_visualizer', default_value='true'),
            DeclareLaunchArgument('rviz', default_value='false'),
            Node(
                package='mapless_cane_sim',
                executable='sim_ultrasound_adapter_node',
                parameters=common,
                output='screen',
            ),
            Node(
                package='mapless_cane_sim',
                executable='side_range_filter_node',
                parameters=common,
                output='screen',
            ),
            Node(
                package='mapless_cane_sim',
                executable='rgbd_imu_local_odometry_node',
                parameters=[
                    params_file,
                    {
                        'use_sim_time': use_sim_time,
                        'use_imu': use_sim_imu,
                        'imu_yaw_weight': 0.98,
                    },
                ],
                output='screen',
            ),
            Node(
                package='mapless_cane_sim',
                executable='traversability_arc_planner_node',
                parameters=common,
                output='screen',
            ),
            Node(
                package='mapless_cane_sim',
                executable='mapless_bypass_controller_node',
                parameters=common,
                output='screen',
            ),
            Node(
                package='mapless_cane_sim',
                executable='mapless_debug_visualizer_node',
                condition=IfCondition(run_debug_visualizer),
                parameters=common,
                output='screen',
            ),
            Node(
                package='rviz2',
                executable='rviz2',
                condition=IfCondition(rviz),
                arguments=['-d', rviz_file],
                parameters=[{'use_sim_time': use_sim_time}],
                output='screen',
            ),
        ]
    )
