#!/usr/bin/env python3
"""Odometría local RGB-D e IMU integrada experimental.

Combina correspondencias visuales independientes 3D-3D/PnP con un EKF
planar relativo de seis estados. No implementa SLAM ni preintegración
inercial completa de Forster. La aceleración longitudinal y la compensación
tridimensional de gravedad son opcionales y requieren calibrar el montaje.
La pose se mantiene sin extrapolar cuando no existe evidencia visual fiable.
"""

# ============================================================================
# Importaciones
# ============================================================================
# Este nodo combina procesamiento de imagen, álgebra numérica y comunicaciones
# ROS 2 para estimar la odometría local del bastón a partir de la RealSense D435
# y de la IMU.
# ============================================================================

from __future__ import annotations

import math
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Quaternion
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Bool, Float64, Int32, String
from std_srvs.srv import Trigger

from .image_utils import image_to_bgr8, image_to_depth_metres


# Limita un valor al intervalo especificado. Se utiliza de forma recurrente
# para mantener escalas, probabilidades, velocidades y factores de mezcla dentro
# de rangos físicamente razonables.

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# Normaliza un ángulo al intervalo [-pi, pi], evitando discontinuidades al
# integrar o comparar orientaciones de guiñada.

def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))

# Conversión de marcas temporales ROS a segundos en coma flotante.

def stamp_to_seconds(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


# Genera un cuaternión equivalente a una rotación planar definida únicamente
# por el ángulo yaw.

def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return q


# ============================================================================
# Nodo de odometría local RGB-D + IMU
# ============================================================================
# El objetivo del nodo es estimar el movimiento local del bastón sin utilizar
# odometría de ruedas. Para ello combina:
#
#   - características visuales ORB extraídas de la imagen RGB;
#   - profundidad alineada de la RealSense;
#   - rotación de corto plazo proporcionada por la IMU;
#   - restricciones cinemáticas del movimiento plano del bastón.
#
# La pose resultante se publica en /local_odom y se acompaña de una medida de
# confianza y diversos indicadores de diagnóstico.
# ============================================================================

class PlanarVioCore:
    """EKF planar relativo: [dx, dy, dtheta, velocidad longitudinal,
    sesgo del giroscopio, sesgo del acelerómetro]. Los desplazamientos están
    expresados en el marco del fotograma de referencia. Los sesgos son los
    residuales tras la calibración inicial. Cada medida visual se usa una vez.
    """
    def __init__(self):
        self.q = np.zeros(6)
        self.P = np.diag([1e-8, 1e-8, 1e-8, .35**2, .03**2, .25**2])

    def reanchor(self):
        self.q[:3] = 0.
        self.P[:3, :] = 0.
        self.P[:, :3] = 0.
        self.P[:3, :3] = np.eye(3)*1e-8

    def predict(self, dt, gyro, accel, use_accel, max_speed, gyro_noise, accel_noise):
        x = self.q.copy()
        def transition(z):
            w = gyro-z[4]
            a = accel-z[5] if use_accel else 0.
            theta = z[2]+.5*w*dt
            d = z[3]*dt+.5*a*dt*dt
            out = z.copy()
            out[0] += d*math.cos(theta)
            out[1] += d*math.sin(theta)
            out[2] += w*dt
            out[3] = clamp(z[3]+a*dt, -max_speed, max_speed)
            return out
        self.q = transition(x)
        # Jacobiano analítico del modelo discreto de movimiento. El ruido
        # de aceleración representa incertidumbre de velocidad incluso cuando
        # se utiliza exclusivamente el giroscopio.
        theta = x[2]+.5*(gyro-x[4])*dt
        c, s = math.cos(theta), math.sin(theta)
        a = accel-x[5] if use_accel else 0.
        d = x[3]*dt+.5*a*dt*dt
        F = np.eye(6)
        F[0,2], F[1,2] = -d*s, d*c
        F[0,3], F[1,3] = dt*c, dt*s
        F[0,4], F[1,4], F[2,4] = .5*dt*d*s, -.5*dt*d*c, -dt
        if use_accel:
            F[0,5], F[1,5], F[3,5] = -.5*dt*dt*c, -.5*dt*dt*s, -dt
        if abs(x[3]+a*dt) > max_speed:
            F[3,:] = 0.
        G = np.array([[-.5*d*s, .5*dt*c], [.5*d*c, .5*dt*s], [1.,0.], [0.,1.], [0.,0.], [0.,0.]])
        Q = G @ np.diag([gyro_noise**2*dt, accel_noise**2*dt]) @ G.T
        Q += np.diag([.01**2, .035**2, 0., 0., .003**2, .03**2])*dt
        self.P = F @ self.P @ F.T + Q
        self.P = (self.P+self.P.T)*.5

    def correct(self, z, R, gate):
        H = np.eye(6)[:3]
        e = np.asarray(z)-self.q[:3]
        e[2] = wrap_angle(float(e[2]))
        S = H @ self.P @ H.T + R
        try:
            nis = float(e @ np.linalg.solve(S,e))
        except np.linalg.LinAlgError:
            return False, math.inf
        if not math.isfinite(nis) or nis > gate:
            return False, nis
        try:
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            return False, math.inf
        self.q += K @ e
        A = np.eye(6)-K@H
        self.P = A@self.P@A.T + K@R@K.T
        self.P = (self.P+self.P.T)*.5
        return True, nis

    def correct_stationary_velocity(self, sigma):
        # Pseudoobservación de velocidad cero: no congela directamente la pose.
        # La evidencia procede de visión y giro; no se supone una medición independiente.
        # Se corrige solo la velocidad para no contar dos veces el mismo incremento visual.
        H = np.zeros((1,6)); H[0,3] = 1.
        R = max(sigma*sigma, 1e-8)
        K = np.zeros((6,1)); K[3,0] = self.P[3,3] / (self.P[3,3]+R)
        self.q -= K[:,0]*self.q[3]
        A = np.eye(6)-K@H
        self.P = A@self.P@A.T + R*(K@K.T)
        self.P = (self.P+self.P.T)*.5


class RgbdImuLocalOdometryNode(Node):
    def __init__(self) -> None:
        super().__init__('rgbd_imu_local_odometry_node')

        # ------------------------------------------------------------------
        # Entradas y salidas principales
        # ------------------------------------------------------------------
        # Topics de imagen RGB, profundidad alineada, información intrínseca de
        # la cámara e IMU para el bastón real.
        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('imu_topic', '/imu/data_raw')
        self.declare_parameter('use_imu', True)
        self.declare_parameter('odom_topic', '/local_odom')
        self.declare_parameter('publish_debug_images', True)
        self.declare_parameter('debug_features_topic', '/debug/vo_features_image')

        # ------------------------------------------------------------------
        # Parámetros de procesamiento visual
        # ------------------------------------------------------------------
        # Controlan frecuencia de ejecución, sincronización RGB-D, escalado de
        # imagen, número de características ORB, filtrado CLAHE y criterios de
        # correspondencia entre descriptores.
        self.declare_parameter('process_rate_hz', 15.0)
        self.declare_parameter('max_sync_error_s', 0.080)
        self.declare_parameter('image_scale', 0.75)
        self.declare_parameter('orb_features', 1200)
        self.declare_parameter('use_clahe', True)
        self.declare_parameter('clahe_clip_limit', 2.0)
        self.declare_parameter('ratio_test', 0.76)
        self.declare_parameter('min_matches', 24)
        self.declare_parameter('min_inliers', 16)
        self.declare_parameter('min_inlier_ratio', 0.32)
        self.declare_parameter('min_depth_m', 0.20)
        self.declare_parameter('max_depth_m', 5.50)

        # ------------------------------------------------------------------
        # Estimación métrica 3D-3D
        # ------------------------------------------------------------------
        # Cuando existe profundidad válida en ambos fotogramas, se reconstruyen
        # pares de puntos 3D y se estima directamente la transformación rígida.
        # Estimador métrico 3D-3D preferente.
        self.declare_parameter('use_rgbd_3d3d', True)
        self.declare_parameter('min_3d3d_matches', 18)
        self.declare_parameter('rigid_ransac_iterations', 100)
        self.declare_parameter('rigid_inlier_threshold_m', 0.050)
        self.declare_parameter('rigid_max_rmse_m', 0.050)

        # ------------------------------------------------------------------
        # Método PnP de respaldo
        # ------------------------------------------------------------------
        # Si no hay suficientes pares 3D-3D, se utiliza una estimación PnP entre
        # puntos 3D del keyframe y sus correspondencias 2D en la imagen actual.
        # PnP como respaldo.
        self.declare_parameter('pnp_reprojection_error_px', 3.5)
        self.declare_parameter('pnp_max_rmse_px', 3.5)

        # ------------------------------------------------------------------
        # Gestión de keyframes
        # ------------------------------------------------------------------
        # El EKF utiliza cada corrección visual una sola vez. La referencia
        # se renueva tras una actualización aceptada; el intervalo mínimo
        # se configura en vio_min_interval_s.
        self.declare_parameter('keyframe_force_max_age_s', 1.35)

        # ------------------------------------------------------------------
        # Escalado métrico de la traslación
        # ------------------------------------------------------------------
        # La escala de traslación puede adaptarse a la curvatura de la trayectoria:
        # se permite una calibración diferente para marcha recta y para giros.
        # Traslación métrica. ``translation_scale`` se conserva como mecanismo de 
        # reserva heredado para cuando el escalado adaptativo está desactivado.
        self.declare_parameter('translation_scale', 1.0)
        self.declare_parameter('adaptive_translation_scale_enabled', True)
        self.declare_parameter('translation_scale_straight', 1.0)
        self.declare_parameter('translation_scale_turn', 1.0)
        self.declare_parameter('scale_curvature_start_rad_m', 0.20)
        self.declare_parameter('scale_curvature_full_rad_m', 1.20)
        self.declare_parameter('use_arc_projection', True)
        self.declare_parameter('arc_lateral_residual_scale_m', 0.060)

        # ------------------------------------------------------------------
        # Geometría de montaje de la cámara
        # ------------------------------------------------------------------
        # Posición rígida de la RealSense respecto a base_footprint. Esta
        # información permite compensar el movimiento aparente de la cámara
        # debido a su separación respecto al centro de giro del bastón.
        # Origen de la cámara expresado en `base_footprint`. Esta traslación es necesaria
        # para eliminar el movimiento aparente de la cámara causado exclusivamente por la rotación de la base.
        self.declare_parameter('camera_x_m', 0.172)
        self.declare_parameter('camera_y_m', 0.0)
        self.declare_parameter('camera_z_m', 0.136)

        self.declare_parameter('allow_reverse', False)
        self.declare_parameter('backward_noise_tolerance_m', 0.015)

        # ------------------------------------------------------------------
        # Criterios de plausibilidad dinámica
        # ------------------------------------------------------------------
        # Límites utilizados para rechazar incrementos visuales incompatibles
        # con las velocidades, aceleraciones y giros esperables del sistema.
        # Plausibilidad del movimiento.
        self.declare_parameter('max_translation_per_frame_m', 0.35)
        self.declare_parameter('max_yaw_per_frame_rad', 0.40)
        self.declare_parameter('max_speed_m_s', 1.15)
        self.declare_parameter('max_yaw_rate_rad_s', 2.2)
        self.declare_parameter('confidence_filter_tau_s', 0.22)
        self.declare_parameter('valid_enter_confidence', 0.40)
        self.declare_parameter('valid_exit_confidence', 0.25)

        # ------------------------------------------------------------------
        # Configuración de la IMU
        # ------------------------------------------------------------------
        # MPU-6050: se utilizan las velocidades angulares sin orientación absoluta.
        # La calibración inicial del sesgo requiere mantener el bastón inmóvil.
        self.declare_parameter('gyro_bias_z', 0.0)
        self.declare_parameter('auto_calibrate_gyro', True)
        self.declare_parameter('gyro_calibration_samples', 150)
        self.declare_parameter('camera_pitch_down_rad', 0.0)
        self.declare_parameter('camera_yaw_offset_rad', 0.0)


        # Sistemas de referencia de salida.
        self.declare_parameter('frame_id', 'local_odom')
        self.declare_parameter('child_frame_id', 'base_footprint')

        # ------------------------------------------------------------------
        # Lectura y almacenamiento de parámetros
        # ------------------------------------------------------------------
        # Los valores declarados anteriormente se copian a atributos internos
        # para evitar consultas repetitivas al servidor de parámetros.
        gp = lambda name: self.get_parameter(name).value
        self.color_topic = str(gp('color_topic'))
        self.depth_topic = str(gp('depth_topic'))
        self.camera_info_topic = str(gp('camera_info_topic'))
        self.imu_topic = str(gp('imu_topic'))
        self.use_imu = bool(gp('use_imu'))
        self.odom_topic = str(gp('odom_topic'))
        self.publish_debug_images = bool(gp('publish_debug_images'))
        self.debug_features_topic = str(gp('debug_features_topic'))

        self.process_rate_hz = float(gp('process_rate_hz'))
        self.max_sync_error_s = float(gp('max_sync_error_s'))
        self.image_scale = float(gp('image_scale'))
        self.ratio_test = float(gp('ratio_test'))
        self.min_matches = int(gp('min_matches'))
        self.min_inliers = int(gp('min_inliers'))
        self.min_inlier_ratio = float(gp('min_inlier_ratio'))
        self.min_depth_m = float(gp('min_depth_m'))
        self.max_depth_m = float(gp('max_depth_m'))

        self.use_rgbd_3d3d = bool(gp('use_rgbd_3d3d'))
        self.min_3d3d_matches = int(gp('min_3d3d_matches'))
        self.rigid_ransac_iterations = int(gp('rigid_ransac_iterations'))
        self.rigid_inlier_threshold_m = float(gp('rigid_inlier_threshold_m'))
        self.rigid_max_rmse_m = float(gp('rigid_max_rmse_m'))
        self.pnp_reprojection_error_px = float(gp('pnp_reprojection_error_px'))
        self.pnp_max_rmse_px = float(gp('pnp_max_rmse_px'))

        self.keyframe_force_max_age_s = float(gp('keyframe_force_max_age_s'))

        self.translation_scale = float(gp('translation_scale'))
        self.adaptive_translation_scale_enabled = bool(
            gp('adaptive_translation_scale_enabled')
        )
        self.translation_scale_straight = float(gp('translation_scale_straight'))
        self.translation_scale_turn = float(gp('translation_scale_turn'))
        self.scale_curvature_start_rad_m = float(
            gp('scale_curvature_start_rad_m')
        )
        self.scale_curvature_full_rad_m = float(
            gp('scale_curvature_full_rad_m')
        )
        self.use_arc_projection = bool(gp('use_arc_projection'))
        self.arc_lateral_residual_scale_m = float(
            gp('arc_lateral_residual_scale_m')
        )
        self.camera_x_m = float(gp('camera_x_m'))
        self.camera_y_m = float(gp('camera_y_m'))
        self.camera_z_m = float(gp('camera_z_m'))

        self.allow_reverse = bool(gp('allow_reverse'))
        self.backward_noise_tolerance_m = float(gp('backward_noise_tolerance_m'))

        self.max_translation_per_frame_m = float(gp('max_translation_per_frame_m'))
        self.max_yaw_per_frame_rad = float(gp('max_yaw_per_frame_rad'))
        self.max_speed_m_s = float(gp('max_speed_m_s'))
        self.max_yaw_rate_rad_s = float(gp('max_yaw_rate_rad_s'))
        self.confidence_filter_tau_s = float(gp('confidence_filter_tau_s'))
        self.valid_enter_confidence = float(gp('valid_enter_confidence'))
        self.valid_exit_confidence = float(gp('valid_exit_confidence'))

        self.gyro_bias_z = float(gp('gyro_bias_z'))
        self.auto_calibrate_gyro = bool(gp('auto_calibrate_gyro'))
        self.gyro_calibration_samples = int(gp('gyro_calibration_samples'))
        self.camera_pitch_down_rad = float(gp('camera_pitch_down_rad'))
        self.camera_yaw_offset_rad = float(gp('camera_yaw_offset_rad'))


        self.frame_id = str(gp('frame_id'))
        self.child_frame_id = str(gp('child_frame_id'))

        # ------------------------------------------------------------------
        # Inicialización de herramientas de visión
        # ------------------------------------------------------------------
        # CLAHE mejora el contraste local; ORB extrae características y
        # BFMatcher realiza la correspondencia binaria entre descriptores.
        self.clahe = cv2.createCLAHE(
            clipLimit=float(gp('clahe_clip_limit')),
            tileGridSize=(8, 8),
        )
        self.use_clahe = bool(gp('use_clahe'))
        self.orb = cv2.ORB_create(
            nfeatures=int(gp('orb_features')),
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=20,
            fastThreshold=12,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.rng = np.random.default_rng(42)

        # ------------------------------------------------------------------
        # Estado de las entradas RGB-D
        # ------------------------------------------------------------------
        # Se almacenan los últimos mensajes recibidos hasta disponer de una pareja
        # suficientemente sincronizada para ejecutar una estimación.
        self.camera_info: Optional[CameraInfo] = None

        # Pequeñas colas temporales para emparejar RGB y profundidad por
        # timestamp real, en lugar de utilizar simplemente el último mensaje
        # recibido de cada topic.
        self.color_buffer = []
        self.depth_buffer = []
        self.rgbd_buffer_size = 8

        self.last_processed_stamp = -1.0

        # ------------------------------------------------------------------
        # Estado del keyframe actual
        # ------------------------------------------------------------------
        # Incluye profundidad, puntos ORB, descriptores y pose asociada.
        # Datos RGB-D del fotograma de referencia. Los nombres prev_* se conservan
        # por compatibilidad interna y designan el fotograma de referencia actual.
        self.prev_depth: Optional[np.ndarray] = None
        self.prev_keypoints = None
        self.prev_descriptors: Optional[np.ndarray] = None
        self.prev_frame_stamp: Optional[float] = None
        self.keyframe_x = 0.0
        self.keyframe_y = 0.0
        self.keyframe_yaw = 0.0

        # Estado estimado de la odometría local: posición, orientación,
        # velocidades, confianza y validez de la solución.
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.linear_speed = 0.0
        self.angular_speed = 0.0
        self.confidence = 0.0
        self.valid = False


        # Estado de la IMU: guiñada integrada, referencia inicial y calibración.
        self.imu_yaw_integrated = 0.0
        self.imu_origin_yaw = 0.0
        self.last_imu_stamp: Optional[float] = None
        self.last_gyro_z = 0.0
        self.gyro_calibrated = not self.auto_calibrate_gyro



        # Variables de diagnóstico y métricas de calidad de la odometría visual.
        self.last_debug_time = self.get_clock().now()
        self.debug_feature_image: Optional[np.ndarray] = None
        self.last_feature_count = 0
        self.last_match_count = 0
        self.last_inlier_count = 0
        self.last_estimation_method = 'NONE'
        self.last_rejection_reasons = []
        self.last_effective_translation_scale = self.translation_scale_straight
        self.last_motion_curvature = 0.0
        self.last_arc_lateral_residual = 0.0
        self.distance_since_reset_m = 0.0
        self.estimated_drift_variance_m2 = 0.0

        # ------------------------------------------------------------------
        # Suscripciones ROS 2
        # ------------------------------------------------------------------
        # RGB, profundidad y CameraInfo son siempre necesarios. IMU configurable.
        self.create_subscription(Image, self.color_topic, self.color_callback, qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.depth_callback, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, qos_profile_sensor_data)
        if self.use_imu:
            # Una cola mayor evita perder muestras mientras se ejecuta ORB/RANSAC.
            imu_qos = QoSProfile(depth=200, reliability=qos_profile_sensor_data.reliability,
                                 durability=qos_profile_sensor_data.durability)
            self.create_subscription(Imu, self.imu_topic, self.imu_callback, imu_qos)
        # ------------------------------------------------------------------
        # Publicadores ROS 2
        # ------------------------------------------------------------------
        # Además de la odometría se publican confianza, validez y numerosas
        # señales de diagnóstico para evaluar el comportamiento del estimador.
        self.odom_pub = self.create_publisher(Odometry, self.odom_topic, 10)
        self.valid_pub = self.create_publisher(Bool, '/local_odom_valid', 10)
        self.confidence_pub = self.create_publisher(Float64, '/local_odom_confidence', 10)
        self.debug_pub = self.create_publisher(String, '/local_odom_debug', 10)
        self.reset_event_pub = self.create_publisher(Bool, '/local_odom_reset_event', 10)
        self.feature_debug_pub = self.create_publisher(
            Image, self.debug_features_topic, 2
        )
        self.feature_count_pub = self.create_publisher(
            Int32, '/debug/vo_feature_count', 10
        )
        self.match_count_pub = self.create_publisher(
            Int32, '/debug/vo_match_count', 10
        )
        self.inlier_count_pub = self.create_publisher(
            Int32, '/debug/vo_inlier_count', 10
        )
        self.imu_source_pub = self.create_publisher(
            String, '/debug/imu_yaw_source', 10
        )
        self.imu_yaw_pub = self.create_publisher(
            Float64, '/debug/imu_relative_yaw', 10
        )
        self.translation_scale_pub = self.create_publisher(
            Float64, '/debug/vo_translation_scale', 10
        )
        self.motion_curvature_pub = self.create_publisher(
            Float64, '/debug/vo_motion_curvature', 10
        )
        self.arc_lateral_residual_pub = self.create_publisher(
            Float64, '/debug/vo_arc_lateral_residual', 10
        )
        self.distance_since_reset_pub = self.create_publisher(
            Float64, '/debug/vo_distance_since_reset', 10
        )
        self.estimated_drift_pub = self.create_publisher(
            Float64, '/debug/vo_estimated_drift', 10
        )
        # Servicio que permite redefinir el origen local de la odometría.
        # Resulta útil tras giros manuales o cambios de segmento de trayectoria.
        self.reset_srv = self.create_service(Trigger, '/reset_local_odom', self.reset_callback)
        self.timer = self.create_timer(
            1.0 / max(self.process_rate_hz, 1.0),
            self.process_latest_pair,
        )


        # Parámetros y estado del filtro de Kalman extendido.
        defaults = {
            'vio_use_accelerometer': False,
            'vio_accel_x_sign': 1.0, 'vio_accel_x_axis': 'x',
            'vio_gyro_noise': .035, 'vio_accel_noise': .65,
            'vio_max_imu_gap_s': .12, 'vio_max_image_age_s': .50,
            'vio_min_interval_s': .16, 'vio_nis_gate': 16.27,
            'vio_stationary_enabled': True,
            'vio_stationary_speed_m_s': .015, 'vio_stationary_gyro_rad_s': .025,
            'vio_stationary_hold_s': .65, 'vio_stationary_velocity_sigma_m_s': .025,
            'vio_require_reset_after_lost_anchor': True,
            'vio_visual_position_sigma_m': .025, 'vio_visual_yaw_sigma_rad': .045,
            'vio_stationary_accel_std': .20,
            # Compensación 3D de la gravedad: solo entra en servicio tras
            # calibración estática, y requiere verificar ejes y montaje.
            'vio_dynamic_gravity': True,
            'vio_gravity_correction_tau_s': 2.0,
            'vio_gravity_norm_tolerance': .30,
            'vio_min_calibration_time_s': 2.0,
        }
        for k,v in defaults.items(): self.declare_parameter(k,v)
        gp=lambda k:self.get_parameter(k).value
        self.vio_accel_enabled=bool(gp('vio_use_accelerometer'))
        self.vio_axis=str(gp('vio_accel_x_axis'))
        if self.vio_axis not in ('x','y','z'): raise ValueError('vio_accel_x_axis must be x/y/z')
        self.vio_sign=float(gp('vio_accel_x_sign'))
        if self.vio_sign not in (-1.0, 1.0):
            raise ValueError('vio_accel_x_sign debe ser +1 o -1')
        self.vio_gyro_noise=max(.001,float(gp('vio_gyro_noise')))
        self.vio_accel_noise=max(.05,float(gp('vio_accel_noise')))
        self.vio_gap=max(.01,float(gp('vio_max_imu_gap_s')))  # ajustar tras medir la frecuencia real
        self.vio_max_image_age=max(.1,float(gp('vio_max_image_age_s')))
        self.vio_interval=max(.03,float(gp('vio_min_interval_s')))
        self.vio_gate=max(1.,float(gp('vio_nis_gate')))
        self.vio_require_reset=bool(gp('vio_require_reset_after_lost_anchor'))
        self.vio_lost_origin=False
        self.vio_pos_sigma=max(.005,float(gp('vio_visual_position_sigma_m')))
        self.vio_yaw_sigma=max(.005,float(gp('vio_visual_yaw_sigma_rad')))
        self.vio_accel_std=float(gp('vio_stationary_accel_std'))
        self.vio_samples=deque(maxlen=4000)
        # A 100 Hz se necesitan más muestras para observar el mismo tiempo.
        self.vio_cal=deque(maxlen=max(4000,self.gyro_calibration_samples))
        self.vio_dynamic_gravity=bool(gp('vio_dynamic_gravity'))
        self.vio_gravity_tau=max(.1,float(gp('vio_gravity_correction_tau_s')))
        self.vio_gravity_tol=max(.05,float(gp('vio_gravity_norm_tolerance')))
        self.vio_cal_time=max(.5,float(gp('vio_min_calibration_time_s')))
        self.vio_up=None  # vector vertical ascendente en coordenadas IMU
        self.vio_gyro_bias_xyz=np.array([0.,0.,self.gyro_bias_z])
        self.vio_accel_bias_xyz=np.zeros(3)
        self.vio_last_gyro_xyz=None
        self.vio_tilt_ready=False
        self.vio_accel_zero=0.
        self.vio_accel_ready=False
        self.vio=PlanarVioCore()
        self.vio_stamp=None
        self.vio_last_pair_wall=None
        self.vio_global_cov=np.zeros((3,3))
        self.vio_source='NONE'
        self.vio_stationary_enabled=bool(gp('vio_stationary_enabled'))
        self.vio_stationary_speed=max(.001,float(gp('vio_stationary_speed_m_s')))
        self.vio_stationary_gyro=max(.001,float(gp('vio_stationary_gyro_rad_s')))
        self.vio_stationary_hold=max(.2,float(gp('vio_stationary_hold_s')))
        self.vio_stationary_sigma=max(.005,float(gp('vio_stationary_velocity_sigma_m_s')))
        self.vio_stationary_since=None
        self.vio_stationary=False
        self.get_logger().info('VIO V12 integrada: EKF planar; acelerómetro='+str(self.vio_accel_enabled)+' dynamic_gravity='+str(self.vio_dynamic_gravity))


    # =========================================================================
    # Entradas de sensores
    # =========================================================================
    # ------------------------------------------------------------------
    # Entradas.
    # ------------------------------------------------------------------
    def color_callback(self, msg: Image) -> None:
        stamp = stamp_to_seconds(msg.header.stamp) or self.now_seconds()

        self.color_buffer.append((stamp, msg))
        if len(self.color_buffer) > self.rgbd_buffer_size:
            self.color_buffer.pop(0)

    def depth_callback(self, msg: Image) -> None:
        stamp = stamp_to_seconds(msg.header.stamp) or self.now_seconds()

        self.depth_buffer.append((stamp, msg))
        if len(self.depth_buffer) > self.rgbd_buffer_size:
            self.depth_buffer.pop(0)

    def camera_info_callback(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    # =========================================================================
    # Estimación del movimiento
    # =========================================================================
    # ------------------------------------------------------------------
    # Estimación de movimiento.
    # ------------------------------------------------------------------
    # Realiza el emparejamiento de descriptores ORB y construye las
    # correspondencias 3D-3D y 3D-2D necesarias para los estimadores.
    def estimate_increment(
        self,
        current_keypoints,
        current_descriptors: np.ndarray,
        current_depth: np.ndarray,
        k_matrix: np.ndarray,
    ) -> Optional[Tuple[float, float, float, float, int, int, float, str]]:
        try:
            knn = self.matcher.knnMatch(
                self.prev_descriptors,
                current_descriptors,
                k=2,
            )
        except cv2.error:
            return None

        good = [
            pair[0]
            for pair in knn
            if len(pair) == 2
            and pair[0].distance < self.ratio_test * pair[1].distance
        ]
        self.last_match_count = len(good)
        if len(good) < self.min_matches or self.prev_depth is None:
            return None

        fx, fy = float(k_matrix[0, 0]), float(k_matrix[1, 1])
        cx, cy = float(k_matrix[0, 2]), float(k_matrix[1, 2])
        h, w = self.prev_depth.shape
        prev_3d: list[tuple[float, float, float]] = []
        cur_3d: list[tuple[float, float, float]] = []
        pnp_object: list[tuple[float, float, float]] = []
        pnp_image: list[tuple[float, float]] = []

        for match in good:
            up, vp = self.prev_keypoints[match.queryIdx].pt
            uc, vc = current_keypoints[match.trainIdx].pt
            ip, jp = int(round(up)), int(round(vp))
            ic, jc = int(round(uc)), int(round(vc))
            if not (
                0 <= ip < w
                and 0 <= jp < h
                and 0 <= ic < w
                and 0 <= jc < h
            ):
                continue

            zp = float(self.prev_depth[jp, ip])
            zc = float(current_depth[jc, ic])
            if math.isfinite(zp) and self.min_depth_m <= zp <= self.max_depth_m:
                pp = ((up - cx) * zp / fx, (vp - cy) * zp / fy, zp)
                pnp_object.append(pp)
                pnp_image.append((uc, vc))
                if math.isfinite(zc) and self.min_depth_m <= zc <= self.max_depth_m:
                    pc = ((uc - cx) * zc / fx, (vc - cy) * zc / fy, zc)
                    prev_3d.append(pp)
                    cur_3d.append(pc)

        # Estimación visual independiente: primero 3D-3D libre, después PnP.
        # No se reutiliza el giro de la IMU como si fuese otra medida visual.
        if self.use_rgbd_3d3d and len(prev_3d) >= self.min_3d3d_matches:
            previous_points = np.asarray(prev_3d, dtype=np.float64)
            current_points = np.asarray(cur_3d, dtype=np.float64)

            rigid = self.estimate_rigid_ransac(
                previous_points,
                current_points,
            )
            if rigid is not None:
                r_cur_prev, t_cur_prev, inliers, rmse = rigid
                result = self.convert_camera_transform(
                    r_cur_prev,
                    t_cur_prev,
                    len(previous_points),
                    inliers,
                    rmse,
                    'RGBD_3D3D_KEYFRAME',
                )
                if result is not None:
                    self.last_inlier_count = int(inliers)
                    self.last_estimation_method = 'RGBD_3D3D_KEYFRAME'
                    return result

        if len(pnp_object) < self.min_matches:
            self.last_rejection_reasons.append(
                f'PNP_TOO_FEW_POINTS={len(pnp_object)}/{self.min_matches}'
            )
            return None
        result = self.estimate_pnp(
            np.asarray(pnp_object, dtype=np.float32),
            np.asarray(pnp_image, dtype=np.float32),
            k_matrix,
            len(pnp_object),
        )
        if result is not None:
            self.last_inlier_count = int(result[5])
            self.last_estimation_method = str(result[7])
        return result

    # # 2º METODO !
    # Estimación de transformación rígida 3D-3D mediante RANSAC.
    # Se selecciona el modelo con mayor número de inliers y menor error residual.
    def estimate_rigid_ransac(
        self,
        prev_points: np.ndarray,
        cur_points: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, int, float]]:
        count = prev_points.shape[0]
        if count < self.min_3d3d_matches:
            return None

        best_mask = None
        best_count = 0
        best_rmse = math.inf
        for _ in range(self.rigid_ransac_iterations):
            indices = self.rng.choice(count, size=3, replace=False)
            transform = self.rigid_svd(
                prev_points[indices],
                cur_points[indices],
            )
            if transform is None:
                continue
            rotation, translation = transform
            predicted = (rotation @ prev_points.T).T + translation
            residuals = np.linalg.norm(predicted - cur_points, axis=1)
            mask = residuals <= self.rigid_inlier_threshold_m
            inliers = int(np.count_nonzero(mask))
            if inliers < 3:
                continue
            rmse = float(np.sqrt(np.mean(np.square(residuals[mask]))))
            if inliers > best_count or (
                inliers == best_count and rmse < best_rmse
            ):
                best_mask = mask
                best_count = inliers
                best_rmse = rmse

        if best_mask is None or best_count < self.min_inliers:
            self.last_rejection_reasons.append(
                f'RIGID_INLIERS={best_count}/{count}'
            )
            return None
        inlier_ratio = best_count / max(count, 1)
        if inlier_ratio < self.min_inlier_ratio:
            self.last_rejection_reasons.append(
                f'RIGID_RATIO={inlier_ratio:.2f}<{self.min_inlier_ratio:.2f}'
            )
            return None

        refined = self.rigid_svd(
            prev_points[best_mask],
            cur_points[best_mask],
        )
        if refined is None:
            self.last_rejection_reasons.append('RIGID_SVD_FAILED')
            return None
        rotation, translation = refined
        predicted = (rotation @ prev_points[best_mask].T).T + translation
        residual_vector = np.linalg.norm(
            predicted - cur_points[best_mask],
            axis=1,
        )
        rmse = float(np.sqrt(np.mean(np.square(residual_vector))))
        if rmse > self.rigid_max_rmse_m:
            self.last_rejection_reasons.append(
                f'RIGID_RMSE={rmse:.4f}>{self.rigid_max_rmse_m:.4f}'
            )
            return None
        return rotation, translation, best_count, rmse
    def rigid_svd(
        source: np.ndarray,
        target: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if (
            source.shape[0] < 3
            or np.linalg.matrix_rank(source - np.mean(source, axis=0)) < 2
        ):
            return None
        source_centroid = np.mean(source, axis=0)
        target_centroid = np.mean(target, axis=0)
        covariance = (
            source - source_centroid
        ).T @ (
            target - target_centroid
        )
        u, _s, vt = np.linalg.svd(covariance)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0.0:
            vt[-1, :] *= -1.0
            rotation = vt.T @ u.T
        translation = target_centroid - rotation @ source_centroid
        return rotation, translation

    # 3º METODO !
    # Método PnP de respaldo. Estima la pose a partir de puntos 3D del keyframe
    # y sus posiciones correspondientes en la imagen actual.
    def estimate_pnp(
        self,
        object_points: np.ndarray,
        image_points: np.ndarray,
        k_matrix: np.ndarray,
        match_count: int,
    ) -> Optional[Tuple[float, float, float, float, int, int, float, str]]:
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points,
            image_points,
            k_matrix,
            np.zeros((4, 1), dtype=np.float64),
            iterationsCount=120,
            reprojectionError=self.pnp_reprojection_error_px,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or inliers is None:
            self.last_rejection_reasons.append('PNP_RANSAC_FAILED')
            return None

        inlier_indices = inliers.reshape(-1)
        inlier_count = int(inlier_indices.size)
        inlier_ratio = inlier_count / max(object_points.shape[0], 1)
        if inlier_count < self.min_inliers:
            self.last_rejection_reasons.append(
                f'PNP_INLIERS={inlier_count}/{object_points.shape[0]}'
            )
            return None
        if inlier_ratio < self.min_inlier_ratio:
            self.last_rejection_reasons.append(
                f'PNP_RATIO={inlier_ratio:.2f}<{self.min_inlier_ratio:.2f}'
            )
            return None

        refined, refined_rvec, refined_tvec = cv2.solvePnP(
            object_points[inlier_indices],
            image_points[inlier_indices],
            k_matrix,
            np.zeros((4, 1), dtype=np.float64),
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if refined:
            rvec = refined_rvec
            tvec = refined_tvec

        projected, _ = cv2.projectPoints(
            object_points[inlier_indices],
            rvec,
            tvec,
            k_matrix,
            np.zeros((4, 1), dtype=np.float64),
        )
        residuals = np.linalg.norm(
            projected.reshape(-1, 2) - image_points[inlier_indices],
            axis=1,
        )
        rmse = float(np.sqrt(np.mean(np.square(residuals))))
        if rmse > self.pnp_max_rmse_px:
            self.last_rejection_reasons.append(
                f'PNP_RMSE={rmse:.2f}>{self.pnp_max_rmse_px:.2f}px'
            )
            return None

        rotation, _ = cv2.Rodrigues(rvec)
        return self.convert_camera_transform(
            rotation,
            np.asarray(tvec, dtype=np.float64).reshape(3),
            match_count,
            inlier_count,
            rmse / max(self.pnp_max_rmse_px, 1e-3),
            'PNP_KEYFRAME_FALLBACK',
        )

    # Convierte la transformación estimada en el sistema óptico de la cámara
    # al sistema base_footprint. También compensa el brazo de palanca causado por
    # la posición adelantada de la RealSense respecto al origen del robot.
    def convert_camera_transform(
        self,
        rotation_cur_prev: np.ndarray,
        translation_cur_prev: np.ndarray,
        match_count: int,
        inlier_count: int,
        residual: float,
        method: str,
    ) -> Optional[Tuple[float, float, float, float, int, int, float, str]]:
        # # La transformación estimada mapea los puntos del fotograma clave al sistema de referencia de la cámara actual.
        # Invertirla proporciona la pose de la cámara actual respecto a la cámara del fotograma clave.
        rotation_prev_cur = rotation_cur_prev.T
        translation_prev_cur = -rotation_cur_prev.T @ translation_cur_prev

        r_base_camera = self.camera_to_base_rotation()
        rotation_base_delta = (
            r_base_camera @ rotation_prev_cur @ r_base_camera.T
        )

        # Extrínsecos rígidos completos: ÍNDICE DE CONFIANZA [0,1]
        # T_Bprev_Bcur = T_BC * T_Cprev_Ccur * T_CB.
        # Los dos términos de brazo de palanca eliminan la traslación 
        # aparente de la cámara, la cual surge únicamente debido a que 
        # una cámara montada en la parte frontal rota alrededor del origen de la base.
        camera_position_base = np.array(
            [self.camera_x_m, self.camera_y_m, self.camera_z_m],
            dtype=np.float64,
        )
        translation_base = (
            camera_position_base
            + r_base_camera @ translation_prev_cur
            - rotation_base_delta @ camera_position_base
        )

        delta_forward = float(translation_base[0])
        delta_left = float(translation_base[1])
        delta_yaw = float(
            math.atan2(
                rotation_base_delta[1, 0],
                rotation_base_delta[0, 0],
            )
        )

        translation_norm = math.hypot(delta_forward, delta_left)

        if translation_norm > self.max_translation_per_frame_m:
            self.last_rejection_reasons.append(
                f'{method}_TRANSLATION={translation_norm:.3f}>'
                f'{self.max_translation_per_frame_m:.3f}'
            )
            return None

        if abs(delta_yaw) > self.max_yaw_per_frame_rad:
            self.last_rejection_reasons.append(
                f'{method}_YAW={abs(delta_yaw):.3f}>'
                f'{self.max_yaw_per_frame_rad:.3f}'
            )
            return None

        inlier_ratio = inlier_count / max(match_count, 1)
        count_score = min(
            inlier_count / max(2.0 * self.min_inliers, 1.0),
            1.0,
        )
        if method.startswith('RGBD_3D3D'):
            residual_score = math.exp(
                -residual / max(self.rigid_inlier_threshold_m, 1e-3)
            )
        else:
            residual_score = math.exp(-residual)
        confidence = clamp(
            0.44 * inlier_ratio
            + 0.24 * count_score
            + 0.32 * residual_score,
            0.0,
            1.0,
        )
        return (
            delta_forward,
            delta_left,
            delta_yaw,
            confidence,
            match_count,
            inlier_count,
            residual,
            method,
        )

    # Calcula la escala de traslación efectiva en función de la curvatura.
    # La interpolación suave evita cambios bruscos entre calibración recta y giro.
    def effective_translation_scale(self, curvature_rad_m: float) -> float:
        """Interpola suavemente entre la escala recta y la de giro según la curvatura."""
        if not self.adaptive_translation_scale_enabled:
            return max(0.05, self.translation_scale)
        start = max(0.0, self.scale_curvature_start_rad_m)
        full = max(start + 1e-3, self.scale_curvature_full_rad_m)
        ratio = clamp((curvature_rad_m - start) / (full - start), 0.0, 1.0)
        smooth = ratio * ratio * (3.0 - 2.0 * ratio)
        return max(
            0.05,
            self.translation_scale_straight
            + smooth * (
                self.translation_scale_turn
                - self.translation_scale_straight
            ),
        )

    # =========================================================================
    # Funciones auxiliares y publicación
    # =========================================================================
    # Reescala imagen, profundidad y matriz intrínseca de la cámara de forma
    # coherente para reducir coste computacional sin alterar la geometría.
    def resize_inputs(
        self,
        gray: np.ndarray,
        depth: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.camera_info is not None
        scale = clamp(self.image_scale, 0.35, 1.0)
        if abs(scale - 1.0) < 1e-3:
            gray_scaled, depth_scaled = gray, depth
        else:
            size = (
                max(64, int(round(gray.shape[1] * scale))),
                max(48, int(round(gray.shape[0] * scale))),
            )
            gray_scaled = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            depth_scaled = cv2.resize(
                depth,
                size,
                interpolation=cv2.INTER_NEAREST,
            )

        k = np.array(self.camera_info.k, dtype=np.float64).reshape(3, 3)
        k[0, 0] *= scale
        k[1, 1] *= scale
        k[0, 2] *= scale
        k[1, 2] *= scale
        return gray_scaled, depth_scaled, k

    # Construye la matriz de rotación entre el frame óptico de la cámara y
    # base_footprint, incluyendo pitch y yaw de montaje.
    def camera_to_base_rotation(self) -> np.ndarray:
        optical_to_level_base = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        p = self.camera_pitch_down_rad
        cp, sp = math.cos(p), math.sin(p)
        pitch = np.array(
            [
                [cp, 0.0, sp],
                [0.0, 1.0, 0.0],
                [-sp, 0.0, cp],
            ],
            dtype=np.float64,
        )
        y = self.camera_yaw_offset_rad
        cy, sy = math.cos(y), math.sin(y)
        yaw = np.array(
            [
                [cy, -sy, 0.0],
                [sy, cy, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return yaw @ pitch @ optical_to_level_base

    # Sustituye el keyframe actual por una nueva referencia RGB-D y almacena
    # simultáneamente la pose local asociada.
    def install_keyframe(
        self,
        depth,
        keypoints,
        descriptors,
        stamp: float,
        pose_x: float,
        pose_y: float,
        pose_yaw: float,
    ) -> None:
        self.prev_depth = depth
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors
        self.prev_frame_stamp = stamp
        self.keyframe_x = float(pose_x)
        self.keyframe_y = float(pose_y)
        self.keyframe_yaw = float(pose_yaw)

    # Actualiza la validez de la odometría mediante histéresis sobre la confianza,
    # evitando oscilaciones rápidas entre estados válido/no válido.
    def update_valid_state(self) -> None:
        enter = max(self.valid_enter_confidence, self.valid_exit_confidence)
        exit_ = min(self.valid_enter_confidence, self.valid_exit_confidence)
        if self.valid:
            self.valid = self.confidence >= exit_
        else:
            self.valid = self.confidence >= enter

    # Genera una imagen de depuración con las características ORB y un resumen
    # textual del estado de la odometría visual.
    def publish_feature_debug(self, reason: str) -> None:
        if not self.publish_debug_images or self.debug_feature_image is None:
            return
        image = self.debug_feature_image.copy()
        source = self.vio_source
        estimated_drift_m = math.sqrt(
            max(self.estimated_drift_variance_m2, 0.0)
        )
        lines = [
            f'VO {self.last_estimation_method}  valid={self.valid} conf={self.confidence:.2f}',
            f'features={self.last_feature_count} matches={self.last_match_count} inliers={self.last_inlier_count}',
            f'scale={self.last_effective_translation_scale:.2f} curv={self.last_motion_curvature:.2f} arc_lat={self.last_arc_lateral_residual:+.3f}',
            f'dist={self.distance_since_reset_m:.1f}m drift_est={estimated_drift_m:.2f}m imu={source} yaw={self.current_absolute_yaw():+.2f}',
            f'{reason[:72]}',
        ]
        for index, text in enumerate(lines):
            y = 24 + 24 * index
            cv2.putText(
                image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 0), 1, cv2.LINE_AA,
            )
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.child_frame_id
        msg.height = int(image.shape[0])
        msg.width = int(image.shape[1])
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = int(image.shape[1] * 3)
        msg.data = image.tobytes()
        self.feature_debug_pub.publish(msg)

    # Conversión del reloj ROS a segundos en coma flotante.
    def now_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def imu_callback(self,msg):
        # Las marcas IMU1 se reconstruyen en el bridge. No usar la hora de
        # llegada al callback para integrar la trayectoria.
        t=stamp_to_seconds(msg.header.stamp)
        av=np.array([msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z],float)
        gv=np.array([msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z],float)
        if not math.isfinite(t) or t<=0 or not np.all(np.isfinite(gv)) or msg.angular_velocity_covariance[0]<0:
            return
        if self.last_imu_stamp is not None and t<=self.last_imu_stamp: return
        accel_ok=np.all(np.isfinite(av)) and msg.linear_acceleration_covariance[0]>=0
        dt=t-self.last_imu_stamp if self.last_imu_stamp is not None else 0.
        axis=('x','y','z').index(self.vio_axis)
        g=float(gv[2]); a=float('nan')

        # Calibración inicial: mantener el bastón inmóvil sobre suelo plano.
        # La estabilidad de la IMU por sí sola no demuestra reposo absoluto.
        if not self.gyro_calibrated or (self.vio_accel_enabled and not self.vio_accel_ready):
            stable=np.linalg.norm(gv)<.15 and (not self.vio_accel_enabled or
                    (accel_ok and abs(np.linalg.norm(av)-9.80665)<1.5))
            if self.vio_up is not None and not self.vio_tilt_ready:
                stable = stable and self.valid and abs(self.linear_speed)<.04
            if not stable or dt>self.vio_gap:
                self.vio_cal.clear()
            if stable:
                self.vio_cal.append((t,gv.copy(),av.copy() if accel_ok else np.full(3,np.nan)))
            if (len(self.vio_cal)>=max(10,self.gyro_calibration_samples) and
                    t-self.vio_cal[0][0]>=self.vio_cal_time):
                gy=np.array([v[1] for v in self.vio_cal]); ac=np.array([v[2] for v in self.vio_cal])
                if np.max(np.std(gy,axis=0))<.025:
                    if not self.gyro_calibrated:
                        self.vio_gyro_bias_xyz=np.median(gy,axis=0)
                        self.gyro_bias_z=float(self.vio_gyro_bias_xyz[2]); self.gyro_calibrated=True
                        self.imu_yaw_integrated=0.; self.imu_origin_yaw=0.
                    if np.all(np.isfinite(ac)) and np.max(np.std(ac,axis=0))<self.vio_accel_std:
                        mean=np.median(ac,axis=0); norm=np.linalg.norm(mean)
                        # Mantener compatibilidad con el yaw Z del código anterior:
                        # requiere Z aproximadamente vertical y positivo hacia arriba,
                        # y el eje longitudinal aproximadamente horizontal.
                        if 8.3<norm<11.3:
                            self.vio_up=mean/norm
                            self.vio_gyro_bias_xyz=np.median(gy,axis=0)
                            self.vio_gyro_bias_xyz[2]=self.gyro_bias_z
                            self.vio_accel_zero=self.vio_sign*float(mean[axis])
                            # Solo estima el residual radial de la aceleración en reposo;
                            # una única postura no identifica los tres sesgos de aceleración.
                            self.vio_accel_bias_xyz=mean-9.80665*self.vio_up
                            self.vio_tilt_ready=(self.vio_up[2]>.85 and abs(self.vio_up[axis])<.25)
                            self.vio_accel_ready=(self.vio_tilt_ready or not self.vio_dynamic_gravity)
                            if self.vio_dynamic_gravity and not self.vio_tilt_ready:
                                self.get_logger().warn('VIO: verificar montaje IMU (Z arriba, eje longitudinal horizontal). Acelerómetro no habilitado.')
                    self.vio_samples.clear()
                    self.get_logger().info(f'VIO calibration gyro={self.gyro_bias_z:.5f} accel_ready={self.vio_accel_ready} tilt_ready={self.vio_tilt_ready}')
                self.vio_cal.clear()

        if self.vio_accel_enabled and self.vio_accel_ready:
            if self.vio_dynamic_gravity and self.vio_tilt_ready:
                # Actualizar la vertical en el marco móvil: u(k+1)=Exp(-w*dt)u(k).
                # Se usan los tres ejes del gyro, sin requerir scipy ni mapas.
                if dt>self.vio_gap or dt<0.:
                    # No inventar orientación durante una pérdida inercial.
                    self.vio_tilt_ready=False; self.vio_accel_ready=False
                    self.vio_cal.clear()
                elif dt>0. and self.vio_last_gyro_xyz is not None:
                    w=.5*(gv+self.vio_last_gyro_xyz)-self.vio_gyro_bias_xyz
                    angle=float(np.linalg.norm(w)*dt)
                    if angle>1e-10:
                        k=-w/np.linalg.norm(w); u=self.vio_up
                        self.vio_up=u*math.cos(angle)+np.cross(k,u)*math.sin(angle)+k*np.dot(k,u)*(1.-math.cos(angle))
                    # Corrección lenta solo con evidencia de movimiento reducido.
                    # Una aceleración sostenida podría confundirse con inclinación.
                    corrected=av-self.vio_accel_bias_xyz
                    n=float(np.linalg.norm(corrected))
                    if (accel_ok and abs(n-9.80665)<self.vio_gravity_tol and
                            np.linalg.norm(w)<.10 and abs(self.linear_speed)<.04 and self.valid):
                        alpha=1.-math.exp(-dt/self.vio_gravity_tau)
                        self.vio_up=(1.-alpha)*self.vio_up+alpha*corrected/n
                    self.vio_up/=max(float(np.linalg.norm(self.vio_up)),1e-12)
                if self.vio_tilt_ready:
                    # El EKF resta gyro_bias_z; trasladar la referencia aquí
                    # para no descontar dos veces el sesgo estático.
                    g=float(np.dot(gv-self.vio_gyro_bias_xyz,self.vio_up))+self.gyro_bias_z
                    if accel_ok:
                        a=self.vio_sign*float((av-self.vio_accel_bias_xyz-9.80665*self.vio_up)[axis])
            elif not self.vio_dynamic_gravity and accel_ok:
                a=self.vio_sign*float(av[axis])-self.vio_accel_zero

        self.vio_last_gyro_xyz=gv.copy()
        if self.last_imu_stamp is not None and self.gyro_calibrated and 0.<dt<=self.vio_gap:
            self.imu_yaw_integrated=wrap_angle(self.imu_yaw_integrated+(g-self.gyro_bias_z)*dt)
        self.vio_samples.append((t,g,a))
        self.last_imu_stamp=t
        self.last_gyro_z=g-self.gyro_bias_z-self.vio.q[4]

    def current_absolute_yaw(self):
        return wrap_angle(self.imu_yaw_integrated-self.imu_origin_yaw)

    def vio_anchor(self,stamp):
        self.vio.reanchor(); self.vio_stamp=stamp
        self.vio_last_pair_wall=self.now_seconds()

    def vio_integrate(self,stamp):
        # Integrar solo las muestras que cubren el intervalo entre imágenes; no utilizar
        # el giro más reciente para una imagen anterior. Se admite una breve retención al final.
        if not self.use_imu or not self.gyro_calibrated or self.vio_stamp is None: return False
        begin=self.vio_stamp
        if stamp<=begin: return False
        samples=list(self.vio_samples)
        if not samples or samples[0][0]>begin or stamp-samples[-1][0]>self.vio_gap: return False
        prior=max((i for i,v in enumerate(samples) if v[0]<=begin),default=-1)
        if prior<0 or begin-samples[prior][0]>self.vio_gap: return False
        covered=[v for v in samples[prior:] if v[0]<=stamp]
        if not covered or stamp-covered[-1][0]>self.vio_gap: return False
        if any(b[0]-a[0]>self.vio_gap for a,b in zip(covered,covered[1:])): return False
        knots=[(begin,*samples[prior][1:])]+[v for v in samples[prior+1:] if begin<v[0]<stamp]
        # Validar todos los intervalos antes de modificar el estado del filtro.
        intervals=[]
        for i,(t,g,a) in enumerate(knots):
            end=knots[i+1][0] if i+1<len(knots) else stamp
            if end-t>self.vio_gap: return False
            intervals.append((end-t,g,a))
        use_a=self.vio_accel_enabled and self.vio_accel_ready and all(math.isfinite(a) for _,_,a in intervals)
        for dt,g,a in intervals:
            self.vio.predict(dt,g-self.gyro_bias_z,clamp(a,-5.,5.) if use_a else 0.,use_a,self.max_speed_m_s,self.vio_gyro_noise,self.vio_accel_noise)
        self.vio_stamp=stamp
        self.vio_source='GYRO_ACCEL' if use_a else 'GYRO'
        return True

    def vio_wait(self,reason):
        if self.vio_last_pair_wall is None or self.now_seconds()-self.vio_last_pair_wall>self.vio_max_image_age:
            self.vio_stationary_since=None; self.vio_stationary=False
            self.valid=False; self.confidence=0.; self.linear_speed=0.; self.angular_speed=0.
            self.last_estimation_method='NONE'; self.vio_source='NONE'
            self.publish_state(reason)

    def vio_loss(self,stamp,reason):
        # Ante un fallo no se entrega traslación sin observar a navegación. Conservar la referencia
        # para recuperar el seguimiento; tras pérdidas prolongadas exigir un reinicio explícito.
        self.vio_stationary_since=None; self.vio_stationary=False
        self.valid=False; self.confidence=0.; self.linear_speed=0.; self.angular_speed=0.
        self.last_estimation_method='NONE'; self.vio_source='NONE'
        self.publish_state(reason)

    def vio_lost_anchor(self, depth, keypoints, descriptors, stamp):
        if self.vio_require_reset:
            self.vio_lost_origin=True
            self.vio_loss(stamp,'VIO_ORIGIN_LOST_RESET_REQUIRED')
            return
        self.vio.q[3]=0.; self.vio.P[3,3]+=.25
        self.install_keyframe(depth,keypoints,descriptors,stamp,self.x,self.y,self.yaw)
        self.vio_anchor(stamp)
        self.vio_loss(stamp,'VIO_REANCHOR_WITH_UNOBSERVED_MOTION')

    def process_latest_pair(self) -> None:
        if self.vio_lost_origin:
            self.vio_loss(self.now_seconds(),'VIO_ORIGIN_LOST_RESET_REQUIRED')
            return
        if (
            self.camera_info is None
            or not self.color_buffer
            or not self.depth_buffer
        ):
            self.vio_wait('WAITING_FOR_RGBD_OR_CAMERA_INFO')
            return

        # Buscar, entre los mensajes recientes, la pareja RGB-D con menor
        # diferencia temporal. Solo se consideran parejas posteriores a la
        # última ya procesada.
        best_pair = None
        best_sync_error = math.inf

        for color_stamp, color_msg in self.color_buffer:
            for depth_stamp, depth_msg in self.depth_buffer:
                pair_stamp_candidate = color_stamp

                if color_stamp <= self.last_processed_stamp:
                    continue

                sync_error_candidate = abs(color_stamp - depth_stamp)

                if sync_error_candidate <= self.max_sync_error_s and (best_pair is None or pair_stamp_candidate > best_pair[4] or (pair_stamp_candidate == best_pair[4] and sync_error_candidate < best_sync_error)):
                    best_sync_error = sync_error_candidate
                    best_pair = (
                        color_stamp,
                        color_msg,
                        depth_stamp,
                        depth_msg,
                        pair_stamp_candidate,
                    )

        if best_pair is None:
            self.vio_wait('RGBD_NOT_SYNCHRONIZED_OR_NO_NEW_PAIR')
            return

        (
            color_stamp,
            color_msg,
            depth_stamp,
            depth_msg,
            pair_stamp,
        ) = best_pair

        if abs(self.now_seconds() - pair_stamp) > self.vio_max_image_age:
            self.vio_loss(pair_stamp,'VIO_STALE_IMAGE_OR_CLOCK_MISMATCH')
            return
        self.last_processed_stamp = pair_stamp

        # Descartar únicamente mensajes anteriores o iguales a la pareja
        # consumida. Los más recientes permanecen disponibles para el siguiente
        # ciclo de procesamiento.
        self.color_buffer = [
            item for item in self.color_buffer
            if item[0] > color_stamp
        ]
        self.depth_buffer = [
            item for item in self.depth_buffer
            if item[0] > depth_stamp
        ]

        if self.prev_frame_stamp is not None and pair_stamp-self.prev_frame_stamp<self.vio_interval:
            return
        color = image_to_bgr8(color_msg)
        depth_m = image_to_depth_metres(depth_msg)
        if color is None or depth_m is None or color.shape[:2] != depth_m.shape[:2]:
            self.vio_loss(pair_stamp,'IMAGE_CONVERSION_OR_ALIGNMENT_ERROR')
            return

        # La imagen RGB se convierte a escala de grises y opcionalmente se
        # mejora mediante CLAHE antes de extraer características ORB.
        gray_full = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        if self.use_clahe:
            gray_full = self.clahe.apply(gray_full)
        gray, depth_scaled, k_scaled = self.resize_inputs(gray_full, depth_m)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        keypoints = keypoints or []
        self.last_feature_count = len(keypoints)
        self.last_match_count = 0
        self.last_inlier_count = 0
        self.last_estimation_method = 'NONE'
        self.last_rejection_reasons = []
        if self.publish_debug_images:
            scaled_color = cv2.resize(
                color, (gray.shape[1], gray.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
            self.debug_feature_image = cv2.drawKeypoints(
                scaled_color, keypoints, None,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            )

        # Si la imagen actual no contiene suficientes características fiables,
        # no se intenta estimar una transformación visual.
        if descriptors is None or len(keypoints) < self.min_matches:
            self.vio_loss(pair_stamp, 'TOO_FEW_CURRENT_FEATURES')
            if self.prev_frame_stamp is not None and pair_stamp-self.prev_frame_stamp > self.keyframe_force_max_age_s and self.vio_require_reset:
                self.vio_lost_origin=True
            return

        if self.use_imu and not self.gyro_calibrated:
            self.vio_loss(pair_stamp,'VIO_WAITING_STATIONARY_CALIBRATION')
            return

        # El primer par RGB-D válido se instala como keyframe inicial.
        if self.prev_descriptors is None or self.prev_keypoints is None or self.prev_depth is None:
            self.install_keyframe(
                depth_scaled,
                keypoints,
                descriptors,
                pair_stamp,
                self.x,
                self.y,
                self.yaw,
            )
            self.vio_anchor(pair_stamp)
            self.confidence = 0.0
            self.valid = False
            self.linear_speed = self.angular_speed = 0.0
            self.publish_state('INITIALIZED_FIRST_KEYFRAME')
            return

        self.vio_last_pair_wall=self.now_seconds()
        age=pair_stamp-self.prev_frame_stamp
        if age<self.vio_interval:
            return
        # La guiñada visual debe ser independiente: no realimentar al mismo modelo inercial
        # una estimación visual condicionada por ese giroscopio como si fuese otra medida.
        estimate=self.estimate_increment(keypoints,descriptors,depth_scaled,k_scaled)
        if estimate is None:
            self.vio_loss(pair_stamp,'VISUAL_ODOMETRY_REJECTED_HOLD_TRANSLATION | VO_REJECT='+';'.join(self.last_rejection_reasons))
            if age>self.keyframe_force_max_age_s:
                self.vio_lost_anchor(depth_scaled,keypoints,descriptors,pair_stamp)
            return
        df,dl,dyaw,quality,matches,inliers,residual,method=estimate
        self.last_match_count=matches; self.last_inlier_count=inliers
        self.last_estimation_method=method
        # Conservar la escala métrica calibrada. No convertir la cuerda en longitud de arco
        # para después utilizarla como desplazamiento cartesiano (incoherencia de la V10).
        chord=df*math.cos(dyaw/2)+dl*math.sin(dyaw/2)
        lateral=-df*math.sin(dyaw/2)+dl*math.cos(dyaw/2)
        scale=self.effective_translation_scale(abs(dyaw)/max(abs(chord),.025))
        z=np.array([df*scale,dl*scale,dyaw])
        self.last_effective_translation_scale=scale
        self.last_motion_curvature=abs(dyaw)/max(abs(chord),.025)
        self.last_arc_lateral_residual=lateral
        if (not np.all(np.isfinite(z)) or np.linalg.norm(z[:2])/age>self.max_speed_m_s or abs(dyaw)/age>self.max_yaw_rate_rad_s or (not self.allow_reverse and chord < -self.backward_noise_tolerance_m)):
            self.vio_loss(pair_stamp,'IMPLAUSIBLE_KEYFRAME_INCREMENT')
            if age>self.keyframe_force_max_age_s:
                self.vio_lost_anchor(depth_scaled,keypoints,descriptors,pair_stamp)
            return
        # Unidades distintas de los residuos: metros en 3D-3D y píxeles en PnP.
        relative_residual=residual/max(self.rigid_inlier_threshold_m if method.startswith('RGBD_3D3D') else self.pnp_max_rmse_px,1e-3)
        factor=max(1.,(1.+relative_residual)/max(math.sqrt(quality),.25))
        R=np.diag([(self.vio_pos_sigma*factor)**2]*2+[(self.vio_yaw_sigma*factor)**2])
        saved_q=self.vio.q.copy(); saved_P=self.vio.P.copy(); saved_stamp=self.vio_stamp
        imu_ok=age<=max(self.keyframe_force_max_age_s, self.vio_interval) and self.vio_integrate(pair_stamp)
        nis=0.
        if imu_ok:
            # Corregir la predicción relativa con una medida visual independiente.
            ok,nis=self.vio.correct(z,R,self.vio_gate)
            if not ok:
                self.vio.q=saved_q; self.vio.P=saved_P; self.vio_stamp=saved_stamp
                self.vio_loss(pair_stamp,f'VIO_INNOVATION_REJECTED nis={nis:.2f}')
                if age>self.keyframe_force_max_age_s:
                    self.vio_lost_anchor(depth_scaled,keypoints,descriptors,pair_stamp)
                return
        else:
            # Respaldo exclusivamente visual, sin actualización ni aprendizaje ficticio de sesgos inerciales.
            if self.use_arc_projection:
                visual_chord=chord*scale if self.allow_reverse else max(0.,chord*scale)
                z[:2]=visual_chord*np.array([math.cos(dyaw/2),math.sin(dyaw/2)])
            self.vio.q[:3]=z; self.vio.q[3]=chord*scale/age
            self.vio.P[:3,:]=0.; self.vio.P[:,:3]=0.; self.vio.P[:3,:3]=R
            self.vio.P[3,3]+=.1; self.vio_source='VISUAL_ONLY'
        # Evidencia persistente de reposo: visión de calidad y giro inercial bajo.
        # No se activa con visión inválida ni por ausencia de una orden de empuje.
        gyro_window=[abs(g-self.gyro_bias_z-self.vio.q[4])
                     for t,g,_ in self.vio_samples if self.prev_frame_stamp<=t<=pair_stamp]
        quiet=(self.vio_stationary_enabled and imu_ok and bool(gyro_window)
               and quality>=.45 and inliers>=self.min_inliers
               and np.linalg.norm(z[:2])/age<=self.vio_stationary_speed
               and abs(dyaw)/age<=self.vio_stationary_gyro
               and max(gyro_window)<=self.vio_stationary_gyro)
        if quiet:
            if self.vio_stationary_since is None:
                self.vio_stationary_since=pair_stamp
        else:
            self.vio_stationary_since=None
        self.vio_stationary=(self.vio_stationary_since is not None
                             and pair_stamp-self.vio_stationary_since>=self.vio_stationary_hold)
        if self.vio_stationary:
            self.vio.correct_stationary_velocity(self.vio_stationary_sigma)
        self.vio.q[3]=clamp(float(self.vio.q[3]),-self.max_speed_m_s if self.allow_reverse else 0.,self.max_speed_m_s)
        self.vio.q[4]=clamp(float(self.vio.q[4]),-.15,.15)
        self.vio.q[5]=clamp(float(self.vio.q[5]),-1.,1.)
        dx,dy,dtheta=self.vio.q[:3]
        if not np.all(np.isfinite(self.vio.q)) or math.hypot(dx,dy)/age>1.2*self.max_speed_m_s or abs(dtheta)/age>1.2*self.max_yaw_rate_rad_s:
            self.vio.q=saved_q; self.vio.P=saved_P; self.vio_stamp=saved_stamp
            self.vio_loss(pair_stamp,'VIO_POSTERIOR_IMPLAUSIBLE')
            if age>self.keyframe_force_max_age_s:
                self.vio_lost_anchor(depth_scaled,keypoints,descriptors,pair_stamp)
            return
        c,s=math.cos(self.keyframe_yaw),math.sin(self.keyframe_yaw)
        self.x=self.keyframe_x+c*dx-s*dy; self.y=self.keyframe_y+s*dx+c*dy
        self.yaw=wrap_angle(self.keyframe_yaw+dtheta)
        step=math.hypot(dx,dy); self.distance_since_reset_m+=step
        # Varianza acumulada aproximada: las actualizaciones relativas comparten errores de
        # calibración, por lo que no es una covarianza global plenamente consistente.
        Fg=np.array([[1.,0.,-s*dx-c*dy],[0.,1.,c*dx-s*dy],[0.,0.,1.]])
        Gg=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        self.vio_global_cov=Fg@self.vio_global_cov@Fg.T+Gg@self.vio.P[:3,:3]@Gg.T
        self.vio_global_cov=(self.vio_global_cov+self.vio_global_cov.T)*.5
        self.estimated_drift_variance_m2=float(max(self.vio_global_cov[0,0],self.vio_global_cov[1,1],0.))
        self.linear_speed=float(self.vio.q[3]); self.angular_speed=float(dtheta/age)
        # Conservar una confianza basada en calidad, sin elevar artificialmente los umbrales.
        raw=quality*math.exp(-abs(lateral)/max(self.arc_lateral_residual_scale_m,.001))
        if imu_ok: raw*=math.exp(-.5*nis/self.vio_gate)
        elif self.use_imu: raw*=.8
        alpha=1.-math.exp(-age/max(self.confidence_filter_tau_s,.001))
        self.confidence=clamp(self.confidence+alpha*(raw-self.confidence),0.,1.)
        self.update_valid_state()
        self.install_keyframe(depth_scaled,keypoints,descriptors,pair_stamp,self.x,self.y,self.yaw)
        self.vio_anchor(pair_stamp)
        self.publish_state(f'OK method={method} fusion={self.vio_source} imu_source={"GYRO" if imu_ok else "NONE"} image_stamp={pair_stamp:.6f} nis={nis:.3f} bias_g={self.gyro_bias_z+self.vio.q[4]:.5f} bias_a={self.vio.q[5]:.4f} residual={residual:.4f} key_age={age:.3f} stationary={self.vio_stationary} committed=True')

    def publish_state(self, reason: str) -> None:
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = self.child_frame_id
        odom.pose.pose.position.x = float(self.x)
        odom.pose.pose.position.y = float(self.y)
        odom.pose.pose.orientation = yaw_to_quaternion(self.yaw)
        odom.twist.twist.linear.x = float(self.linear_speed)
        odom.twist.twist.angular.z = float(self.angular_speed)

        estimated_drift_m = math.sqrt(
            max(self.estimated_drift_variance_m2, 0.0)
        )
        # Covarianza planar aproximada, incluyendo términos cruzados x/y/yaw.
        indices=(0,1,5)
        for i,ii in enumerate(indices):
            for j,jj in enumerate(indices):
                val=float(self.vio_global_cov[i,j])
                if i==j: val=max(val,1e-5 if self.valid else 1.)
                odom.pose.covariance[6*ii+jj]=val
        for i in (14,21,28): odom.pose.covariance[i]=1e6
        for i in (7,14,21,28): odom.twist.covariance[i]=1e6
        odom.twist.covariance[0]=float(max(self.vio.P[3,3],.01)) if self.valid else 1.
        odom.twist.covariance[35]=self.vio_gyro_noise**2 if self.valid else 1.

        self.odom_pub.publish(odom)
        self.valid_pub.publish(Bool(data=bool(self.valid)))
        self.confidence_pub.publish(Float64(data=float(self.confidence)))
        self.feature_count_pub.publish(Int32(data=int(self.last_feature_count)))
        self.match_count_pub.publish(Int32(data=int(self.last_match_count)))
        self.inlier_count_pub.publish(Int32(data=int(self.last_inlier_count)))
        imu_source = 'GYRO' if self.vio_source in ('GYRO','GYRO_ACCEL') else 'NONE'
        self.imu_source_pub.publish(String(data=imu_source))
        self.imu_yaw_pub.publish(Float64(data=float(self.current_absolute_yaw())))
        self.translation_scale_pub.publish(
            Float64(data=float(self.last_effective_translation_scale))
        )
        self.motion_curvature_pub.publish(
            Float64(data=float(self.last_motion_curvature))
        )
        self.arc_lateral_residual_pub.publish(
            Float64(data=float(self.last_arc_lateral_residual))
        )
        self.distance_since_reset_pub.publish(
            Float64(data=float(self.distance_since_reset_m))
        )
        self.estimated_drift_pub.publish(
            Float64(data=float(estimated_drift_m))
        )
        self.publish_feature_debug(reason)

        debug = (
            f'valid={self.valid} conf={self.confidence:.2f} '
            f'pose=({self.x:.2f},{self.y:.2f},{self.yaw:.2f}) '
            f'v={self.linear_speed:.2f} wz={self.angular_speed:.2f} '
            f'features={self.last_feature_count} matches={self.last_match_count} '
            f'inliers={self.last_inlier_count} method={self.last_estimation_method} '
            f'scale={self.last_effective_translation_scale:.2f} '
            f'curv={self.last_motion_curvature:.2f} '
            f'arc_lat={self.last_arc_lateral_residual:+.3f} '
            f'drift_est={estimated_drift_m:.2f}m dist={self.distance_since_reset_m:.1f}m | {reason}'
        )
        self.debug_pub.publish(String(data=debug))
        now = self.get_clock().now()
        if (now - self.last_debug_time).nanoseconds * 1e-9 > 0.75:
            self.get_logger().info(debug)
            self.last_debug_time = now

    def reset_callback(self, request, response):
        # El origen cambia tras un giro manual; avisar al planner y al mux.
        del request
        self.x = self.y = self.yaw = 0.0
        self.linear_speed = self.angular_speed = self.confidence = 0.0
        self.valid = False
        self.prev_depth = self.prev_keypoints = self.prev_descriptors = None
        self.prev_frame_stamp = None
        self.keyframe_x = self.keyframe_y = self.keyframe_yaw = 0.0
        self.color_buffer.clear(); self.depth_buffer.clear()
        self.last_processed_stamp = -1.0
        self.last_feature_count = self.last_match_count = self.last_inlier_count = 0
        self.last_estimation_method = 'RESET'
        self.last_rejection_reasons = []
        self.debug_feature_image = None
        self.last_effective_translation_scale = self.translation_scale_straight
        self.last_motion_curvature = self.last_arc_lateral_residual = 0.0
        self.distance_since_reset_m = self.estimated_drift_variance_m2 = 0.0
        self.imu_origin_yaw = self.imu_yaw_integrated
        # Se conservan los sesgos ya calibrados, pero no la velocidad ni la pose.
        # Los sesgos residuales estimados durante la marcha se reinician con el filtro.
        self.vio = PlanarVioCore()
        self.vio_stamp = self.vio_last_pair_wall = None
        self.vio_global_cov[:] = 0.0
        self.vio_source = 'NONE'
        self.vio_lost_origin = False
        self.vio_stationary_since = None
        self.vio_stationary = False
        self.reset_event_pub.publish(Bool(data=True))
        self.publish_state('RESET_WAITING_NEW_KEYFRAME')
        response.success = True
        response.message = 'Odometría local reiniciada; el siguiente par RGB-D define el origen.'
        return response

def main(args=None) -> None:
    rclpy.init(args=args)
    node = RgbdImuLocalOdometryNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        # Jazzy puede producir este error de conversión de pybind al destruir
        # una suscripción tras SIGINT.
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
