#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('mapless_cane_sim')
    ros_gz_share = get_package_share_directory('ros_gz_sim')

    use_sim_time = LaunchConfiguration('use_sim_time')
    use_sim_imu = LaunchConfiguration('use_sim_imu')
    run_evaluator = LaunchConfiguration('run_evaluator')
    run_debug_visualizer = LaunchConfiguration('run_debug_visualizer')
    rviz = LaunchConfiguration('rviz')
    world = LaunchConfiguration('world')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    z = LaunchConfiguration('z')
    yaw = LaunchConfiguration('yaw')

    params_file = PathJoinSubstitution(
        [FindPackageShare('mapless_cane_sim'), 'config', 'mapless_sim.yaml']
    )
    rviz_file = PathJoinSubstitution(
        [FindPackageShare('mapless_cane_sim'), 'rviz', 'mapless_debug.rviz']
    )
    model_file = PathJoinSubstitution(
        [FindPackageShare('mapless_cane_sim'), 'urdf', 'mogi_bot_mapless.urdf.xacro']
    )
    robot_description = ParameterValue(
        Command(['xacro ', model_file, ' enable_imu:=', use_sim_imu]),
        value_type=str,
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': ['-r -v 3 ', world],
            'on_exit_shutdown': 'true',
        }.items(),
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='mapless_sim_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/sim_ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/ultrasound_left/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/ultrasound_right/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/sim/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/steering_pos_cmd@std_msgs/msg/Float64]gz.msgs.Double',
            '/world/urban_sidewalk_world/wrench/persistent@ros_gz_interfaces/msg/EntityWrench]gz.msgs.EntityWrench',
            '/world/urban_sidewalk_world/wrench/clear@ros_gz_interfaces/msg/Entity]gz.msgs.Entity',
        ],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'robot_description': robot_description,
                'use_sim_time': use_sim_time,
            }
        ],
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_mogi_bot',
        output='screen',
        arguments=[
            '-name', 'mogi_bot',
            '-topic', 'robot_description',
            '-x', x,
            '-y', y,
            '-z', z,
            '-Y', yaw,
        ],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    common = [params_file, {'use_sim_time': use_sim_time}]

    nodes = [
        Node(
            package='mapless_cane_sim',
            executable='manual_command_node',
            name='manual_command_node',
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'manual_topic': '/cmd_vel_manual',
                    'push_topic': '/hardware/user_push_hint',
                    'human_steer_topic': '/hardware/human_steer_cmd',
                    'manual_turn_active_topic': '/hardware/manual_turn_active',
                },
            ],
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='sim_ultrasound_adapter_node',
            name='sim_ultrasound_adapter_node',
            parameters=common,
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='side_range_filter_node',
            name='side_range_filter_node',
            parameters=common,
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='rgbd_imu_local_odometry_node',
            name='rgbd_imu_local_odometry_node',
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'use_imu': use_sim_imu,
                    'imu_yaw_weight': 0.98,
                    'auto_calibrate_gyro': False,
                    'motion_hint_topic': '/hardware/user_push_hint',
                },
            ],
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='traversability_arc_planner_node',
            name='traversability_arc_planner_node',
            parameters=common,
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='mapless_bypass_controller_node',
            name='mapless_bypass_controller_node',
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'human_steer_topic': '/hardware/human_steer_cmd',
                    'human_push_topic': '/hardware/user_push_hint',
                    'manual_turn_active_topic': '/hardware/manual_turn_active',
                },
            ],
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='steering_command_mux_node',
            name='steering_command_mux_node',
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'human_steer_topic': '/hardware/human_steer_cmd',
                    'human_push_topic': '/hardware/user_push_hint',
                    'manual_turn_active_topic': '/hardware/manual_turn_active',
                },
            ],
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='push_entity_wrench_bridge_node',
            name='push_entity_wrench_bridge_node',
            parameters=[
                params_file,
                {
                    'use_sim_time': use_sim_time,
                    'push_topic': '/hardware/user_push_hint',
                },
            ],
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='localization_evaluator_node',
            name='localization_evaluator_node',
            condition=IfCondition(run_evaluator),
            parameters=common,
            output='screen',
        ),
        Node(
            package='mapless_cane_sim',
            executable='mapless_debug_visualizer_node',
            name='mapless_debug_visualizer_node',
            condition=IfCondition(run_debug_visualizer),
            parameters=common,
            output='screen',
        ),
    ]

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        condition=IfCondition(rviz),
        output='screen',
        arguments=['-d', rviz_file],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument('use_sim_time', default_value='true'),
            DeclareLaunchArgument('use_sim_imu', default_value='true'),
            DeclareLaunchArgument('run_evaluator', default_value='true'),
            DeclareLaunchArgument('run_debug_visualizer', default_value='true'),
            DeclareLaunchArgument('rviz', default_value='true'),
            DeclareLaunchArgument(
                'world',
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare('mapless_cane_sim'),
                        'worlds',
                        'street_world_turn_right_mapless.sdf',
                    ]
                ),
            ),
            DeclareLaunchArgument('x', default_value='-14.0'),
            DeclareLaunchArgument('y', default_value='3.7'),
            DeclareLaunchArgument('z', default_value='0.22'),
            DeclareLaunchArgument('yaw', default_value='0.0'),
            SetEnvironmentVariable(
                'GZ_SIM_RESOURCE_PATH',
                os.pathsep.join(
                    [pkg_share, os.environ.get('GZ_SIM_RESOURCE_PATH', '')]
                ),
            ),
            gz_sim,
            robot_state_publisher,
            spawn,
            bridge,
            *nodes,
            rviz_node,
        ]
    )
