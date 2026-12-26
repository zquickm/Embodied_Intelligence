#!/usr/bin/env python3
"""
F4 视觉伺服闭环节点（IBVS 像素转向 + 深度距离闭环，Dynamic Look-and-Move 架构）

功能：
  订阅同步后的 /rgbd/image + /rgbd/depth_image，锁定指定目标（默认 red_box）：
  1) IBVS 转向闭环：直接把目标 2D 像素中心 u 拉到画面正中央 cx（抗手眼外参误差）
  2) 深度距离闭环：自动前进/倒车，与目标前表面保持恒定距离 target_dist (默认 1.00 m)
  3) 工程安全机制：死区防抖（Deadband）+ 丢目标超时急停看门狗（Watchdog）
"""

import time

from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from tb3_vision_3d.detector_3d_node import detect_2d


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class VisualServoNode(Node):
    def __init__(self):
        super().__init__('visual_servo_node')

        # 可通过命令行 --ros-args -p target_label:=blue_box 实时换跟踪目标或调增益
        self.target_label = self.declare_parameter('target_label', 'red_box').value
        self.target_dist  = float(self.declare_parameter('target_dist', 1.00).value)
        self.k_ang        = float(self.declare_parameter('k_ang', 1.2).value)
        self.k_lin        = float(self.declare_parameter('k_lin', 0.5).value)
        self.max_lin      = float(self.declare_parameter('max_lin', 0.22).value)
        self.max_ang      = float(self.declare_parameter('max_ang', 0.80).value)
        self.deadband_u   = float(self.declare_parameter('deadband_u', 0.04).value)
        self.deadband_z   = float(self.declare_parameter('deadband_z', 0.05).value)
        self.watchdog_sec = float(self.declare_parameter('watchdog_sec', 0.5).value)

        self.bridge = CvBridge()
        self.cx = 160.0
        self.last_seen_wall = 0.0
        self.last_log_wall = 0.0
        self.stopped_by_watchdog = True

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_subscription(CameraInfo, '/rgbd/camera_info', self.on_camera_info, 10)

        rgb_sub = message_filters.Subscriber(self, Image, '/rgbd/image', qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, '/rgbd/depth_image', qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=10, slop=0.1)
        self.sync.registerCallback(self.on_rgbd)

        # 看门狗定时器（10 Hz）：一旦目标丢视野超时，自动发零速刹车
        self.create_timer(0.1, self.watchdog_check)

        self.get_logger().info(
            f'视觉伺服节点已启动 | 锁定目标: {self.target_label} | 期望距离: {self.target_dist:.2f} m'
        )

    def on_camera_info(self, msg: CameraInfo):
        if msg.k[2] > 0.0:
            self.cx = float(msg.k[2])

    def send_cmd(self, v: float, w: float):
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_footprint'
        cmd.twist.linear.x = float(v)
        cmd.twist.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def watchdog_check(self):
        if self.last_seen_wall == 0.0:
            return
        elapsed = time.time() - self.last_seen_wall
        if elapsed > self.watchdog_sec:
            self.send_cmd(0.0, 0.0)
            if not self.stopped_by_watchdog:
                self.stopped_by_watchdog = True
                self.get_logger().warn(f'看门狗触发：目标 {self.target_label} 丢失超 {self.watchdog_sec:.1f}s，已自动刹车')

    def on_rgbd(self, rgb_msg: Image, depth_msg: Image):
        bgr = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        depth = depth.astype(np.float32) * (0.001 if depth.dtype == np.uint16 else 1.0)

        # 复用 F2 的模块化 2D 检测前端，筛选出指定跟踪目标
        dets = [d for d in detect_2d(bgr) if d['label'] == self.target_label]
        if not dets:
            return

        # 若视野内有多个同类目标，取像素面积最大的那个
        target = max(dets, key=lambda d: int(np.count_nonzero(d['mask'])))
        mask = target['mask'] > 0
        vs, us = np.where(mask)
        zs = depth[vs, us]
        valid = np.isfinite(zs) & (zs > 0.15) & (zs < 8.0)
        if np.count_nonzero(valid) < 20:
            return

        u_center = float(np.median(us[valid]))
        z_dist   = float(np.median(zs[valid]))

        # 1) IBVS 像素转向闭环：err_u > 0 说明目标偏右 -> w < 0 右转
        err_u = (u_center - self.cx) / self.cx
        if abs(err_u) < self.deadband_u:
            w = 0.0
        else:
            w = clamp(-self.k_ang * err_u, -self.max_ang, self.max_ang)

        # 2) 深度距离闭环：err_z > 0 太远前进，err_z < 0 太近倒车
        err_z = z_dist - self.target_dist
        if abs(err_z) < self.deadband_z:
            v = 0.0
        else:
            v = clamp(self.k_lin * err_z, -self.max_lin, self.max_lin)

        self.last_seen_wall = time.time()
        self.stopped_by_watchdog = False
        self.send_cmd(v, w)

        now = time.time()
        if now - self.last_log_wall > 1.5:
            self.last_log_wall = now
            state_txt = '已锁定到位' if (v == 0.0 and w == 0.0) else '闭环跟踪中'
            self.get_logger().info(
                f'[{state_txt}] {self.target_label} | u={u_center:.0f}px (err_u={err_u:+.2f}) | '
                f'z={z_dist:.2f}m (err_z={err_z:+.2f}m) -> v={v:+.2f}, w={w:+.2f}'
            )


def main():
    rclpy.init()
    node = VisualServoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.send_cmd(0.0, 0.0)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
