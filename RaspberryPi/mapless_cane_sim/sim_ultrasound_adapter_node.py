#!/usr/bin/env python3
"""Convert Gazebo LaserScan side sensors to Range messages used by real code."""

from __future__ import annotations

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import String


class SimUltrasoundAdapterNode(Node):
    def __init__(self) -> None:
        super().__init__('sim_ultrasound_adapter_node')

        self.declare_parameter('left_scan_topic', '/ultrasound_left/scan')
        self.declare_parameter('right_scan_topic', '/ultrasound_right/scan')
        self.declare_parameter('left_range_topic', '/sim/ultrasound_left/range')
        self.declare_parameter('right_range_topic', '/sim/ultrasound_right/range')
        self.declare_parameter('left_frame_id', 'ultrasound_left_link')
        self.declare_parameter('right_frame_id', 'ultrasound_right_link')
        self.declare_parameter('field_of_view_rad', 0.26)
        self.declare_parameter('radiation_type', int(Range.ULTRASOUND))
        self.declare_parameter('percentile', 20.0)

        self.left_scan_topic = str(self.get_parameter('left_scan_topic').value)
        self.right_scan_topic = str(self.get_parameter('right_scan_topic').value)
        self.left_range_topic = str(self.get_parameter('left_range_topic').value)
        self.right_range_topic = str(self.get_parameter('right_range_topic').value)
        self.left_frame_id = str(self.get_parameter('left_frame_id').value)
        self.right_frame_id = str(self.get_parameter('right_frame_id').value)
        self.field_of_view_rad = float(self.get_parameter('field_of_view_rad').value)
        self.radiation_type = int(self.get_parameter('radiation_type').value)
        self.percentile = float(self.get_parameter('percentile').value)

        self.left_pub = self.create_publisher(
            Range, self.left_range_topic, qos_profile_sensor_data
        )
        self.right_pub = self.create_publisher(
            Range, self.right_range_topic, qos_profile_sensor_data
        )
        self.debug_pub = self.create_publisher(String, '/sim/ultrasound_adapter_debug', 10)

        self.create_subscription(
            LaserScan, self.left_scan_topic, self.left_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, self.right_scan_topic, self.right_callback, qos_profile_sensor_data
        )
        self.get_logger().info(
            f'Ultrasound adapter started | left={self.left_scan_topic} '
            f'right={self.right_scan_topic}'
        )

    def left_callback(self, msg: LaserScan) -> None:
        self.left_pub.publish(self.convert(msg, self.left_frame_id))

    def right_callback(self, msg: LaserScan) -> None:
        self.right_pub.publish(self.convert(msg, self.right_frame_id))

    def convert(self, scan: LaserScan, frame_id: str) -> Range:
        out = Range()
        out.header = scan.header
        out.header.frame_id = frame_id
        out.radiation_type = self.radiation_type
        out.field_of_view = self.field_of_view_rad
        out.min_range = float(scan.range_min)
        out.max_range = float(scan.range_max)

        values = np.asarray(scan.ranges, dtype=np.float32)
        valid = np.isfinite(values)
        valid &= values >= float(scan.range_min)
        valid &= values <= float(scan.range_max)
        if np.any(valid):
            out.range = float(np.percentile(values[valid], self.percentile))
        else:
            # A real HC-SR04 timeout is unknown, not guaranteed free space.
            out.range = math.inf
        return out


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimUltrasoundAdapterNode()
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
