#!/usr/bin/env python3
"""Coordinador háptico para Mapless Cane.

Convierte el estado de navegación + dirección final + ultrasonidos laterales
en eventos hápticos espaciales sencillos para el firmware del ESP32.

Lenguaje:
    0 -> ninguno / rearme
    1 -> inicio de giro a la IZQUIERDA
    2 -> inicio de giro a la DERECHA
    3 -> obstáculo confirmado al LADO IZQUIERDO (localmente)
    4 -> obstáculo confirmado al LADO DERECHO   (localmente)
    5 -> maniobra de evasión TERMINADA
    6 -> localización perdida          
    7 -> peligro general                  

Secuencia típica:

    USER_GUIDED
       |
       | obstáculo frontal / planner decide evasión
       v
    AVOID_OPEN
       |
       +--> giro izquierda -> evento 1
       |         o
       +--> giro derecha   -> evento 2
       |
       | ultrasonido del lado del obstáculo lo confirma
       +--> obstáculo izquierda -> evento 3
       |         o
       +--> obstáculo derecha   -> evento 4
       v
    PASS_OBSTACLE
       |
       v
    RETURN_LINE
       |
       | recuperación terminada
       v
    USER_GUIDED
       |
       +--> evento 5 (vibrador inferior)

Traduce eventos explícitos del controlador en códigos hápticos.
No mide distancias, no selecciona trayectorias y no controla el servo.
Los avisos de ultrasonidos son locales al ESP32 (incluidos los laterales).
"""
from __future__ import annotations

from collections import deque

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String, UInt8


class HapticEventCoordinatorNode(Node):
    HAPTIC_NONE = 0
    HAPTIC_TURN_LEFT = 1
    HAPTIC_TURN_RIGHT = 2
    # 3 y 4 reservados: los ultrasonidos laterales avisan localmente.
    HAPTIC_RETURN_COMPLETE = 5
    HAPTIC_LOCALIZATION_LOST = 6
    HAPTIC_DANGER = 7

    # Duraciones nominales de los patrones existentes en el firmware.
    # No controlan los motores: evitan que otro código normal corte el patrón.
    PATTERN_DURATION = {1: .320, 2: .320, 5: .390, 6: 1.020, 7: .600}

    def __init__(self) -> None:
        super().__init__('haptic_event_coordinator_node')
        # Eventos y cancelaciones explícitos: no se interpretan estados ni sensores.
        defaults = {
            'event_topic': '/navigation_event',
            'safety_event_topic': '/navigation_safety_event',
            'output_topic': '/haptic_pattern_final',
            'update_rate_hz': 25.0,
            'event_code_hold_s': .18,
            'rearm_zero_s': .14,
            'enable_safety_haptics': True,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        gp = lambda name: self.get_parameter(name).value
        self.event_code_hold_s = max(.18, float(gp('event_code_hold_s')))
        self.rearm_zero_s = max(.14, float(gp('rearm_zero_s')))
        self.enable_safety_haptics = bool(gp('enable_safety_haptics'))
        self.last_warning_code = 0
        self.event_queue = deque()
        self.active_code = 0
        self.active_until = 0.0
        self.rearm_until = 0.0
        self.create_subscription(String, str(gp('event_topic')), self.navigation_event_cb, 10)
        self.create_subscription(String, str(gp('safety_event_topic')), self.safety_event_cb, 10)
        self.pub = self.create_publisher(UInt8, str(gp('output_topic')), 10)
        self.timer = self.create_timer(1.0 / max(1.0, float(gp('update_rate_hz'))), self.timer_cb)
        self.get_logger().info('Coordinador háptico V5 | sin ultrasonidos ROS | '
                               f'safety={self.enable_safety_haptics}')

    def now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def navigation_event_cb(self, msg: String) -> None:
        codes = {'AVOID_LEFT': 1, 'AVOID_RIGHT': 2, 'AVOIDANCE_COMPLETE': 5}
        event = msg.data.strip()
        if event in ('CANCEL_TURN', 'CANCEL_NAVIGATION'):
            cancelled = (1, 2) if event == 'CANCEL_TURN' else (1, 2, 5)
            self.event_queue = deque(e for e in self.event_queue if e[0] not in cancelled)
            # Cero rearma el protocolo; el ESP32 puede terminar un pulso ya iniciado.
            if self.active_code in cancelled:
                self.active_until = self.now_seconds()
            return
        code = codes.get(event)
        if code is None:
            return
        # Un cambio explícito de lado reemplaza el aviso direccional pendiente.
        if code in (1, 2):
            self.event_queue = deque(e for e in self.event_queue if e[0] not in (1, 2, 5))
            if self.active_code in (1, 2) and self.active_code != code:
                self.active_until = self.now_seconds()
        else:
            self.event_queue = deque(e for e in self.event_queue if e[0] not in (1, 2))
        self.enqueue_event(code, event)

    def safety_event_cb(self, msg: String) -> None:
        if not self.enable_safety_haptics:
            return
        code = {'LOCALIZATION_LOST': 6, 'DANGER': 7}.get(msg.data.strip(), 0)
        if code == self.last_warning_code:
            return
        self.last_warning_code = code
        # Un peligro breve no se descarta si se despeja antes del próximo tick.
        # La cola evita duplicados; 7 tiene prioridad sobre 6.
        if code:
            self.enqueue_event(code, msg.data)

    def enqueue_event(self, code: int, label: str) -> None:
        if any(e[0] == code for e in self.event_queue):
            return
        if code == 7:
            self.event_queue.appendleft((code, label))
        elif code == 6:
            # No anteponer localización degradada a un peligro pendiente.
            index = 1 if self.event_queue and self.event_queue[0][0] == 7 else 0
            self.event_queue.insert(index, (code, label))
        else:
            self.event_queue.append((code, label))

    def timer_cb(self) -> None:
        now = self.now_seconds()
        # Un peligro puede interrumpir un aviso remoto ordinario. La prioridad
        # física de los avisos locales sigue dependiendo del firmware ESP32.
        if self.event_queue and self.event_queue[0][0] == 7 and self.active_code not in (0, 7):
            self.active_until = now
        if self.active_code:
            if now < self.active_until:
                self.publish_code(self.active_code)
                return
            self.active_code = 0
            self.rearm_until = now + self.rearm_zero_s
        if now < self.rearm_until:
            self.publish_code(0)
            return
        if self.event_queue:
            code, label = self.event_queue.popleft()
            self.active_code = code
            self.active_until = now + max(self.event_code_hold_s, self.PATTERN_DURATION[code])
            self.get_logger().info(f'HAPTIC START {code}: {label}')
        self.publish_code(self.active_code)

    def publish_code(self, code: int) -> None:
        self.pub.publish(UInt8(data=int(code)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HapticEventCoordinatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.pub.publish(UInt8(data=0))
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
