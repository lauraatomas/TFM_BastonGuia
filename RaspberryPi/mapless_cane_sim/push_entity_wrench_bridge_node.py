#!/usr/bin/env python3
"""Simulate a person pushing the cane with a persistent Gazebo wrench.

Gazebo's ``/world/<world>/wrench`` topic applies a wrench for one physics step
only.  Publishing there at 50 Hz while the world runs at 1 kHz produces a much
smaller average force than requested.  This node therefore uses the persistent
wrench interface and explicitly clears the previous wrench before installing a
new one.

Important safety / realism constraints:

* the teleoperation value requests a walking speed, not a raw force;
* only positive propulsion is generated; there is no simulated brake;
* increasing teleop increases target speed up to a configurable limit;
* a persistent wrench is published once and kept by Gazebo, rather than being
  appended on every control tick;
* old persistent forces are cleared on startup, command removal, updates and
  shutdown.

Ground-truth odometry is used only by this simulation actuator adapter to
measure forward speed and orient the world-frame force.  Navigation nodes do
not subscribe to ground truth.
"""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity, EntityWrench
from std_msgs.msg import Bool, Float64, String


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def vector_norm(x: float, y: float) -> float:
    return math.hypot(x, y)


class PushEntityWrenchBridgeNode(Node):
    """Convert a user speed request into a no-brake persistent push force."""

    IDLE = 'IDLE'
    CLEARING = 'CLEARING'

    def __init__(self) -> None:
        super().__init__('push_entity_wrench_bridge_node')

        self.declare_parameter('world_name', 'urban_sidewalk_world')
        self.declare_parameter('target_entity_name', 'mogi_bot::base_footprint')
        self.declare_parameter('target_entity_id', 0)
        self.declare_parameter('ground_truth_odom_topic', '/sim_ground_truth/odom')
        self.declare_parameter('push_topic', '/sim/user_push_cmd')
        self.declare_parameter('publish_rate_hz', 100.0)
        self.declare_parameter('odom_timeout_s', 0.35)
        self.declare_parameter('allow_reverse', False)

        # Teleop -> desired walking speed.
        self.declare_parameter('push_to_speed_gain', 0.80)
        self.declare_parameter('max_target_speed_m_s', 0.80)

        # Positive-only speed controller.  The lower force limits are intentional
        # because a persistent wrench acts during every physics step.
        self.declare_parameter('speed_kp_n_per_mps', 22.0)
        self.declare_parameter('rolling_force_n', 1.8)
        self.declare_parameter('max_push_force_n', 12.0)
        self.declare_parameter('max_force_rate_n_s', 28.0)
        self.declare_parameter('overspeed_deadband_m_s', 0.035)

        # Persistent-wrench replacement policy.  Gazebo appends persistent
        # wrench messages, so the previous one must be cleared before publishing
        # the replacement.  A short gap lets the clear cross the ROS-Gazebo
        # bridge before the new wrench is installed.
        self.declare_parameter('force_update_epsilon_n', 1.0)
        self.declare_parameter('yaw_update_epsilon_rad', 0.075)
        self.declare_parameter('persistent_update_min_interval_s', 0.14)
        self.declare_parameter('clear_settle_time_s', 0.035)
        self.declare_parameter('clear_repeat_period_s', 0.012)
        self.declare_parameter('clear_repeat_count', 2)
        self.declare_parameter('minimum_applied_force_n', 0.05)

        gp = lambda name: self.get_parameter(name).value
        self.world_name = str(gp('world_name'))
        self.target_entity_name = str(gp('target_entity_name'))
        self.target_entity_id = int(gp('target_entity_id'))
        self.ground_truth_odom_topic = str(gp('ground_truth_odom_topic'))
        self.push_topic = str(gp('push_topic'))
        self.publish_rate_hz = float(gp('publish_rate_hz'))
        self.odom_timeout_s = float(gp('odom_timeout_s'))
        self.allow_reverse = bool(gp('allow_reverse'))
        self.push_to_speed_gain = float(gp('push_to_speed_gain'))
        self.max_target_speed_m_s = float(gp('max_target_speed_m_s'))
        self.speed_kp_n_per_mps = float(gp('speed_kp_n_per_mps'))
        self.rolling_force_n = float(gp('rolling_force_n'))
        self.max_push_force_n = float(gp('max_push_force_n'))
        self.max_force_rate_n_s = float(gp('max_force_rate_n_s'))
        self.overspeed_deadband_m_s = float(gp('overspeed_deadband_m_s'))
        self.force_update_epsilon_n = float(gp('force_update_epsilon_n'))
        self.yaw_update_epsilon_rad = float(gp('yaw_update_epsilon_rad'))
        self.persistent_update_min_interval_s = float(gp('persistent_update_min_interval_s'))
        self.clear_settle_time_s = float(gp('clear_settle_time_s'))
        self.clear_repeat_period_s = float(gp('clear_repeat_period_s'))
        self.clear_repeat_count = max(1, int(gp('clear_repeat_count')))
        self.minimum_applied_force_n = float(gp('minimum_applied_force_n'))

        self.current_push = 0.0
        self.current_yaw = 0.0
        self.forward_speed = 0.0
        self.odom_stamp: Optional[float] = None
        self.legacy_stop_requested = False

        self.current_force = 0.0
        self.desired_world_fx = 0.0
        self.desired_world_fy = 0.0
        self.applied_world_fx = 0.0
        self.applied_world_fy = 0.0
        self.pending_world_fx = 0.0
        self.pending_world_fy = 0.0

        self.update_state = self.IDLE
        self.clear_started_stamp = 0.0
        self.next_clear_repeat_stamp = 0.0
        self.clear_repeats_remaining = 0
        self.last_persistent_apply_stamp = -math.inf
        self.have_cleared_at_least_once = False

        now = self.now_seconds()
        self.last_timer_stamp = now
        self.last_debug_stamp = now

        self.create_subscription(Float64, self.push_topic, self.push_callback, 10)
        self.create_subscription(Odometry, self.ground_truth_odom_topic, self.odom_callback, 10)
        self.create_subscription(Bool, '/stop_requested', self.stop_callback, 10)

        self.persistent_wrench_pub = self.create_publisher(
            EntityWrench,
            f'/world/{self.world_name}/wrench/persistent',
            10,
        )
        self.clear_wrench_pub = self.create_publisher(
            Entity,
            f'/world/{self.world_name}/wrench/clear',
            10,
        )
        self.debug_pub = self.create_publisher(String, '/sim/push_bridge_debug', 10)

        self.timer = self.create_timer(
            1.0 / max(self.publish_rate_hz, 1.0),
            self.timer_callback,
        )

        # The first update always clears a force that may have survived a node
        # restart while Gazebo kept running.
        self.begin_persistent_replacement(0.0, 0.0, now)

        self.get_logger().info(
            'Push bridge v5 started in HUMAN_SPEED + PERSISTENT_WRENCH mode | '
            f'max_target={self.max_target_speed_m_s:.2f}m/s '
            f'max_force={self.max_push_force_n:.1f}N no_brake=True'
        )

    # ------------------------------------------------------------------
    # Input callbacks
    # ------------------------------------------------------------------
    def push_callback(self, msg: Float64) -> None:
        value = float(msg.data)
        if not self.allow_reverse:
            value = max(0.0, value)
        self.current_push = value

    def odom_callback(self, msg: Odometry) -> None:
        self.current_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        self.forward_speed = vx * math.cos(self.current_yaw) + vy * math.sin(self.current_yaw)
        self.odom_stamp = self.now_seconds()

    def stop_callback(self, msg: Bool) -> None:
        # Compatibility only.  The physical concept has no brake and therefore
        # this topic never generates a negative force.
        self.legacy_stop_requested = bool(msg.data)

    # ------------------------------------------------------------------
    # Persistent wrench helpers
    # ------------------------------------------------------------------
    def fill_entity(self, entity: Entity) -> bool:
        entity.type = entity.LINK
        if self.target_entity_id > 0:
            entity.id = int(self.target_entity_id)
            return True
        if self.target_entity_name:
            entity.name = self.target_entity_name
            return True
        return False

    def make_entity(self) -> Optional[Entity]:
        entity = Entity()
        if not self.fill_entity(entity):
            self.get_logger().error('No valid target entity configured.')
            return None
        return entity

    def publish_clear(self) -> None:
        entity = self.make_entity()
        if entity is not None:
            self.clear_wrench_pub.publish(entity)
            self.have_cleared_at_least_once = True

    def publish_persistent(self, fx: float, fy: float) -> None:
        msg = EntityWrench()
        if not self.fill_entity(msg.entity):
            self.get_logger().error('No valid target entity configured.')
            return
        msg.wrench = Wrench()
        msg.wrench.force.x = float(fx)
        msg.wrench.force.y = float(fy)
        msg.wrench.force.z = 0.0
        self.persistent_wrench_pub.publish(msg)

    def begin_persistent_replacement(self, fx: float, fy: float, now: float) -> None:
        self.pending_world_fx = float(fx)
        self.pending_world_fy = float(fy)
        if self.update_state == self.CLEARING:
            # A newer command supersedes the pending replacement.  The clear
            # already in flight remains valid.
            return
        self.publish_clear()
        self.update_state = self.CLEARING
        self.clear_started_stamp = now
        self.clear_repeats_remaining = self.clear_repeat_count - 1
        self.next_clear_repeat_stamp = now + self.clear_repeat_period_s

    def service_persistent_replacement(self, now: float) -> None:
        if self.update_state != self.CLEARING:
            return

        if self.clear_repeats_remaining > 0 and now >= self.next_clear_repeat_stamp:
            self.publish_clear()
            self.clear_repeats_remaining -= 1
            self.next_clear_repeat_stamp = now + self.clear_repeat_period_s

        if now - self.clear_started_stamp < self.clear_settle_time_s:
            return

        magnitude = vector_norm(self.pending_world_fx, self.pending_world_fy)
        if magnitude >= self.minimum_applied_force_n:
            self.publish_persistent(self.pending_world_fx, self.pending_world_fy)
            self.applied_world_fx = self.pending_world_fx
            self.applied_world_fy = self.pending_world_fy
            self.last_persistent_apply_stamp = now
        else:
            self.applied_world_fx = 0.0
            self.applied_world_fy = 0.0

        self.update_state = self.IDLE

    def persistent_update_required(self, fx: float, fy: float, now: float) -> bool:
        desired_mag = vector_norm(fx, fy)
        applied_mag = vector_norm(self.applied_world_fx, self.applied_world_fy)

        if desired_mag < self.minimum_applied_force_n:
            return applied_mag >= self.minimum_applied_force_n or not self.have_cleared_at_least_once
        if applied_mag < self.minimum_applied_force_n:
            return True
        if now - self.last_persistent_apply_stamp < self.persistent_update_min_interval_s:
            return False

        force_delta = vector_norm(fx - self.applied_world_fx, fy - self.applied_world_fy)
        desired_angle = math.atan2(fy, fx)
        applied_angle = math.atan2(self.applied_world_fy, self.applied_world_fx)
        angle_delta = abs(math.atan2(math.sin(desired_angle - applied_angle), math.cos(desired_angle - applied_angle)))
        return (
            force_delta >= self.force_update_epsilon_n
            or angle_delta >= self.yaw_update_epsilon_rad
        )

    # ------------------------------------------------------------------
    # Main control
    # ------------------------------------------------------------------
    def timer_callback(self) -> None:
        now = self.now_seconds()
        dt = clamp(now - self.last_timer_stamp, 1e-3, 0.10)
        self.last_timer_stamp = now

        odom_fresh = (
            self.odom_stamp is not None
            and (now - self.odom_stamp) <= self.odom_timeout_s
        )

        target_speed = clamp(
            self.current_push * self.push_to_speed_gain,
            -self.max_target_speed_m_s if self.allow_reverse else 0.0,
            self.max_target_speed_m_s,
        )

        if not odom_fresh or abs(target_speed) < 1e-3:
            desired_force = 0.0
        else:
            speed_error = target_speed - self.forward_speed
            # No brake: overspeed only removes propulsion.
            if speed_error <= -self.overspeed_deadband_m_s:
                desired_force = 0.0
            else:
                desired_force = self.speed_kp_n_per_mps * max(0.0, speed_error)
                if target_speed > 0.01:
                    desired_force += self.rolling_force_n
                desired_force = clamp(desired_force, 0.0, self.max_push_force_n)

        max_delta = self.max_force_rate_n_s * dt
        self.current_force += clamp(
            desired_force - self.current_force,
            -max_delta,
            max_delta,
        )
        if abs(target_speed) < 1e-3 or not odom_fresh:
            self.current_force = 0.0

        self.desired_world_fx = self.current_force * math.cos(self.current_yaw)
        self.desired_world_fy = self.current_force * math.sin(self.current_yaw)

        if self.update_state == self.CLEARING:
            # Keep the newest desired vector while the previous persistent force
            # is being removed.
            self.pending_world_fx = self.desired_world_fx
            self.pending_world_fy = self.desired_world_fy
            self.service_persistent_replacement(now)
        elif self.persistent_update_required(
            self.desired_world_fx,
            self.desired_world_fy,
            now,
        ):
            self.begin_persistent_replacement(
                self.desired_world_fx,
                self.desired_world_fy,
                now,
            )

        debug = (
            f'push={self.current_push:.2f} target_v={target_speed:.2f} '
            f'actual_v={self.forward_speed:.2f} yaw_gt={self.current_yaw:.2f} '
            f'odom_fresh={odom_fresh} legacy_stop={self.legacy_stop_requested} ignored=True '
            f'force_cmd={self.current_force:.1f}N '
            f'applied={vector_norm(self.applied_world_fx, self.applied_world_fy):.1f}N '
            f'persistent_state={self.update_state}'
        )
        self.debug_pub.publish(String(data=debug))
        if now - self.last_debug_stamp > 0.75:
            self.get_logger().info(debug)
            self.last_debug_stamp = now

    def now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def clear_before_shutdown(self) -> None:
        # Best-effort cleanup.  ROS may invalidate the context before Python's
        # finally block runs after Ctrl-C, so publishing must be guarded.
        if not rclpy.ok():
            return
        for _ in range(3):
            try:
                self.publish_clear()
            except Exception as exc:  # shutdown race; do not turn Ctrl-C into node failure
                self.get_logger().debug(f'Unable to clear wrench during shutdown: {exc}')
                break


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PushEntityWrenchBridgeNode()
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
        if rclpy.ok():
            node.clear_before_shutdown()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
