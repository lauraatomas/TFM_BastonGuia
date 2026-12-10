#!/usr/bin/env python3
"""Compare RGB-D local odometry with Gazebo truth without feeding control.

The comparison is relative to the first synchronized pair, so the local odometry
may start at (0, 0, 0) while the Gazebo model starts anywhere in the world.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, String


def wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class LocalizationEvaluatorNode(Node):
    def __init__(self) -> None:
        super().__init__('localization_evaluator_node')

        self.declare_parameter('local_odom_topic', '/local_odom')
        self.declare_parameter('ground_truth_topic', '/sim_ground_truth/odom')
        self.declare_parameter('publish_rate_hz', 10.0)
        self.declare_parameter('data_timeout_s', 0.40)

        self.local_topic = str(self.get_parameter('local_odom_topic').value)
        self.gt_topic = str(self.get_parameter('ground_truth_topic').value)
        self.timeout_s = float(self.get_parameter('data_timeout_s').value)

        self.local_pose: Optional[Tuple[float, float, float]] = None
        self.gt_pose: Optional[Tuple[float, float, float]] = None
        self.local_stamp: Optional[float] = None
        self.gt_stamp: Optional[float] = None
        self.local_origin: Optional[Tuple[float, float, float]] = None
        self.gt_origin: Optional[Tuple[float, float, float]] = None
        self.last_debug_stamp = self.now_seconds()
        self.pending_rebase = False
        self.segment_id = 0

        self.create_subscription(Odometry, self.local_topic, self.local_callback, 10)
        self.create_subscription(Odometry, self.gt_topic, self.gt_callback, 10)
        self.create_subscription(Bool, '/local_odom_reset_event', self.reset_event_callback, 10)

        self.position_error_pub = self.create_publisher(
            Float64, '/sim_eval/local_odom_position_error', 10
        )
        self.yaw_error_pub = self.create_publisher(
            Float64, '/sim_eval/local_odom_yaw_error', 10
        )
        self.distance_gt_pub = self.create_publisher(
            Float64, '/sim_eval/ground_truth_distance_from_origin', 10
        )
        self.distance_local_pub = self.create_publisher(
            Float64, '/sim_eval/local_distance_from_origin', 10
        )
        self.along_error_pub = self.create_publisher(
            Float64, '/sim_eval/local_odom_along_error', 10
        )
        self.lateral_error_pub = self.create_publisher(
            Float64, '/sim_eval/local_odom_lateral_error', 10
        )
        self.debug_pub = self.create_publisher(String, '/sim_eval/debug', 10)

        rate = float(self.get_parameter('publish_rate_hz').value)
        self.timer = self.create_timer(1.0 / max(rate, 1.0), self.timer_callback)
        self.get_logger().info(
            f'Localization evaluator v10 started | local={self.local_topic} gt={self.gt_topic}'
        )

    def local_callback(self, msg: Odometry) -> None:
        self.local_pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quaternion(msg.pose.pose.orientation),
        )
        self.local_stamp = self.now_seconds()

    def gt_callback(self, msg: Odometry) -> None:
        self.gt_pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quaternion(msg.pose.pose.orientation),
        )
        self.gt_stamp = self.now_seconds()

    def reset_event_callback(self, msg: Bool) -> None:
        if bool(msg.data):
            self.pending_rebase = True

    def timer_callback(self) -> None:
        now = self.now_seconds()
        if (
            self.local_pose is None
            or self.gt_pose is None
            or self.local_stamp is None
            or self.gt_stamp is None
            or (now - self.local_stamp) > self.timeout_s
            or (now - self.gt_stamp) > self.timeout_s
        ):
            return

        if self.local_origin is None or self.gt_origin is None or self.pending_rebase:
            self.local_origin = self.local_pose
            self.gt_origin = self.gt_pose
            self.pending_rebase = False
            self.segment_id += 1
            self.get_logger().info(
                f'Localization evaluation rebased for route segment {self.segment_id}.'
            )
            return

        lx, ly, lyaw = self.relative_pose(self.local_pose, self.local_origin)
        gx, gy, gyaw = self.relative_pose(self.gt_pose, self.gt_origin)
        error_x = lx - gx
        error_y = ly - gy
        position_error = math.hypot(error_x, error_y)
        yaw_error = abs(wrap_angle(lyaw - gyaw))
        local_distance = math.hypot(lx, ly)
        gt_distance = math.hypot(gx, gy)

        # Express position error in the current ground-truth heading frame.
        # This is diagnostic only and is never fed back to navigation.
        cg = math.cos(gyaw)
        sg = math.sin(gyaw)
        along_error = cg * error_x + sg * error_y
        lateral_error = -sg * error_x + cg * error_y

        self.position_error_pub.publish(Float64(data=float(position_error)))
        self.yaw_error_pub.publish(Float64(data=float(yaw_error)))
        self.distance_local_pub.publish(Float64(data=float(local_distance)))
        self.distance_gt_pub.publish(Float64(data=float(gt_distance)))
        self.along_error_pub.publish(Float64(data=float(along_error)))
        self.lateral_error_pub.publish(Float64(data=float(lateral_error)))

        debug = (
            f'segment={self.segment_id} pos_error={position_error:.3f}m '
            f'along_error={along_error:+.3f}m lateral_error={lateral_error:+.3f}m '
            f'yaw_error={yaw_error:.3f}rad '
            f'local=({lx:.2f},{ly:.2f},{lyaw:.2f}) '
            f'gt=({gx:.2f},{gy:.2f},{gyaw:.2f})'
        )
        self.debug_pub.publish(String(data=debug))
        if (now - self.last_debug_stamp) > 0.75:
            self.get_logger().info(debug)
            self.last_debug_stamp = now

    @staticmethod
    def relative_pose(
        pose: Tuple[float, float, float],
        origin: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        x, y, yaw = pose
        x0, y0, yaw0 = origin
        dx = x - x0
        dy = y - y0
        c = math.cos(yaw0)
        s = math.sin(yaw0)
        return (
            c * dx + s * dy,
            -s * dx + c * dy,
            wrap_angle(yaw - yaw0),
        )

    def now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LocalizationEvaluatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        # rclpy/Jazzy may raise this exact pybind error while a subscription is
        # being torn down after SIGINT.  Other RuntimeError instances propagate.
        if 'Unable to convert call argument' not in str(exc):
            raise
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
