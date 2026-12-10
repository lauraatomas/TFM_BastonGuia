#!/usr/bin/env python3
"""Adaptador del teclado/teleop de Gazebo a las interfaces del bastón real.

Publica exactamente los mismos topics que el bridge del ESP32:
  /hardware/user_push_hint
  /hardware/human_steer_cmd
  /hardware/manual_turn_active

El centrado progresivo y el mantenimiento de rumbo NO se realizan aquí. Los
realiza steering_command_mux_node.py para que simulación y Raspberry ejecuten
la misma máquina de estados.
"""

from __future__ import annotations

from typing import Optional

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, String


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def move_towards(
    current: float,
    target: float,
    max_delta: float,
) -> float:
    if target > current:
        return min(target, current + max_delta)
    return max(target, current - max_delta)


class ManualCommandNode(Node):
    def __init__(self) -> None:
        super().__init__('manual_command_node')

        self.declare_parameter(
            'manual_topic',
            '/cmd_vel_manual',
        )
        self.declare_parameter(
            'push_topic',
            '/hardware/user_push_hint',
        )
        self.declare_parameter(
            'human_steer_topic',
            '/hardware/human_steer_cmd',
        )
        self.declare_parameter(
            'manual_turn_active_topic',
            '/hardware/manual_turn_active',
        )

        self.declare_parameter(
            'control_rate_hz',
            40.0,
        )
        self.declare_parameter(
            'command_timeout_s',
            0.80,
        )
        self.declare_parameter(
            'max_push',
            1.0,
        )
        self.declare_parameter(
            'max_steer_rad',
            0.50,
        )
        self.declare_parameter(
            'angular_full_scale',
            1.0,
        )
        self.declare_parameter(
            'turn_deadband',
            0.08,
        )
        self.declare_parameter(
            'active_slew_rate_rad_s',
            2.20,
        )

        gp = lambda name: self.get_parameter(name).value

        self.manual_topic = str(gp('manual_topic'))
        self.push_topic = str(gp('push_topic'))
        self.human_steer_topic = str(
            gp('human_steer_topic')
        )
        self.manual_turn_active_topic = str(
            gp('manual_turn_active_topic')
        )

        self.control_rate_hz = float(
            gp('control_rate_hz')
        )
        self.command_timeout_s = float(
            gp('command_timeout_s')
        )
        self.max_push = float(gp('max_push'))
        self.max_steer_rad = float(
            gp('max_steer_rad')
        )
        self.angular_full_scale = max(
            1e-6,
            abs(float(gp('angular_full_scale'))),
        )
        self.turn_deadband = float(
            gp('turn_deadband')
        )
        self.active_slew_rate_rad_s = float(
            gp('active_slew_rate_rad_s')
        )

        self.linear_raw = 0.0
        self.angular_raw = 0.0
        self.human_steer = 0.0

        self.last_command_stamp: Optional[float] = None
        self.last_control_time = self.get_clock().now()
        self.last_debug_time = self.get_clock().now()

        self.create_subscription(
            Twist,
            self.manual_topic,
            self.manual_callback,
            10,
        )

        self.push_pub = self.create_publisher(
            Float64,
            self.push_topic,
            10,
        )
        self.steer_pub = self.create_publisher(
            Float64,
            self.human_steer_topic,
            10,
        )
        self.turn_active_pub = self.create_publisher(
            Bool,
            self.manual_turn_active_topic,
            10,
        )
        self.debug_pub = self.create_publisher(
            String,
            '/manual_command_debug',
            10,
        )

        self.timer = self.create_timer(
            1.0 / max(self.control_rate_hz, 1.0),
            self.control_callback,
        )

        self.get_logger().info(
            'ManualCommandNode de simulación iniciado | '
            f'in={self.manual_topic} '
            f'steer={self.human_steer_topic}'
        )

    def now_seconds(self) -> float:
        return (
            self.get_clock().now().nanoseconds
            * 1e-9
        )

    def manual_callback(self, msg: Twist) -> None:
        self.linear_raw = float(msg.linear.x)
        self.angular_raw = float(msg.angular.z)
        self.last_command_stamp = self.now_seconds()

    def control_callback(self) -> None:
        now = self.get_clock().now()
        now_sec = self.now_seconds()

        dt = (
            now - self.last_control_time
        ).nanoseconds * 1e-9
        self.last_control_time = now
        dt = clamp(dt, 1e-3, 0.10)

        fresh = (
            self.last_command_stamp is not None
            and (
                now_sec - self.last_command_stamp
                <= self.command_timeout_s
            )
        )

        linear = (
            self.linear_raw
            if fresh
            else 0.0
        )
        angular = (
            self.angular_raw
            if fresh
            else 0.0
        )

        push = clamp(
            linear,
            -self.max_push,
            self.max_push,
        )
        turn_active = (
            abs(angular)
            >= self.turn_deadband
        )

        if turn_active:
            target = clamp(
                (
                    angular
                    / self.angular_full_scale
                )
                * self.max_steer_rad,
                -self.max_steer_rad,
                self.max_steer_rad,
            )
            self.human_steer = move_towards(
                self.human_steer,
                target,
                self.active_slew_rate_rad_s * dt,
            )
        else:
            # La liberación se publica inmediatamente. El mux conoce el último
            # ángulo enviado y se encarga del centrado sin volantazo.
            self.human_steer = 0.0

        self.push_pub.publish(
            Float64(data=push)
        )
        self.steer_pub.publish(
            Float64(data=self.human_steer)
        )
        self.turn_active_pub.publish(
            Bool(data=turn_active)
        )

        turn_dir = 0
        if turn_active:
            turn_dir = (
                1
                if angular > 0.0
                else -1
            )

        debug = (
            f'fresh={fresh} '
            f'push={push:.2f} '
            f'angular={angular:.2f} '
            f'human_steer={self.human_steer:.3f} '
            f'turn_active={turn_active} '
            f'turn_dir={turn_dir:+d}'
        )
        self.debug_pub.publish(
            String(data=debug)
        )

        if (
            (now - self.last_debug_time).nanoseconds
            * 1e-9
            >= 0.75
        ):
            self.get_logger().info(debug)
            self.last_debug_time = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ManualCommandNode()

    try:
        rclpy.spin(node)
    except (
        KeyboardInterrupt,
        ExternalShutdownException,
    ):
        pass
    finally:
        try:
            node.push_pub.publish(
                Float64(data=0.0)
            )
            node.steer_pub.publish(
                Float64(data=0.0)
            )
            node.turn_active_pub.publish(
                Bool(data=False)
            )
        except Exception:
            pass

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
