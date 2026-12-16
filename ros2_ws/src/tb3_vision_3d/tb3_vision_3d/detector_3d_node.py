#!/usr/bin/env python3
"""
ROS 2 RGB-D 3D 目标检测节点（F1/F2 + G2 核心工程节点）

数据流：
  /rgbd/image + /rgbd/depth_image + /rgbd/camera_info
    -> 1) 2D 视觉检测（可无缝替换成 YOLO / ONNX / 你的 OVCD 模型）
    -> 2) 针孔相机深度反投影：像素 (u, v) + 深度 Z -> 相机光学系 3D 点云
    -> 3) TF2 坐标变换：camera_optical_frame -> target_frame (默认 odom)
    -> 4) 输出标准 3D 检测消息 (/detections_3d) + RViz2 立体框 (/detections_3d_markers)
"""

import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import message_filters
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
import tf2_geometry_msgs  # noqa: F401  (注册 PointStamped 的 TF2 变换支持)
import tf2_ros
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray


# 每类目标的颜色（用于 RViz2 3D 框和 2D 调试画面）
CLASS_COLORS = {
    'red_box':   (0.95, 0.20, 0.20),
    'green_box': (0.15, 0.85, 0.25),
    'blue_box':  (0.20, 0.45, 0.95),
}


def detect_2d(bgr_img: np.ndarray):
    """
    2D 视觉检测前端（模块化接口）。

    返回值：列表，每项为 dict:
      {'label': str, 'score': float, 'bbox': (x1, y1, x2, y2), 'mask': uint8 二值掩码}

    【后续替换你的 CV 模型】
    想接入 YOLO / ONNX / 你的 OVCD 开放词汇检测模型时，只需替换这一个函数，
    保持返回格式不变，后面的 3D 反投影、TF2 变换和 RViz2 显示一行代码不用改！
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    # 三个颜色的 HSV 区间（在仿真场景里零依赖、>100 FPS，用于验证整条 3D 链路）
    color_specs = [
        ('red_box', [((0, 100, 60), (10, 255, 255)), ((170, 100, 60), (180, 255, 255))]),
        ('green_box', [((40, 80, 50), (85, 255, 255))]),
        ('blue_box', [((100, 100, 50), (135, 255, 255))]),
    ]

    results = []
    for label, ranges in color_specs:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

        # 轻微腐蚀去掉物体边缘的背景毛刺（防止边缘深度跳变把 3D 框拉歪）
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 150:  # 过滤过小噪点
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            obj_mask = np.zeros_like(mask)
            cv2.drawContours(obj_mask, [cnt], -1, 255, thickness=-1)
            results.append({
                'label': label,
                'score': 0.99,
                'bbox': (x, y, x + w, y + h),
                'mask': obj_mask,
            })

    return results


class Detector3DNode(Node):
    def __init__(self):
        super().__init__('detector_3d_node')
        self.target_frame = self.declare_parameter('target_frame', 'odom').value
        self.optical_frame = self.declare_parameter('optical_frame', 'camera_optical_frame').value

        self.bridge = CvBridge()
        self.fx = self.fy = self.cx = self.cy = None
        self.last_log_time = 0.0

        # TF2 监听器：负责把 3D 坐标从相机光学系转到机器人系 / odom / map
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # 订阅相机内参
        self.create_subscription(CameraInfo, '/rgbd/camera_info', self.on_camera_info, 10)

        # 用 ApproximateTimeSynchronizer 同步彩色图与深度图（具身开发多传感器同步标配）
        rgb_sub = message_filters.Subscriber(self, Image, '/rgbd/image', qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, '/rgbd/depth_image', qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=10, slop=0.1)
        self.sync.registerCallback(self.on_rgbd)

        # 三个输出话题：标准 3D 检测、RViz2 3D 框、2D 调试画面
        self.pub_det3d = self.create_publisher(Detection3DArray, '/detections_3d', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/detections_3d_markers', 10)
        self.pub_debug_img = self.create_publisher(Image, '/detections_2d_debug', qos_profile_sensor_data)

        self.get_logger().info(f'3D 目标检测节点已启动，输出坐标系: {self.target_frame}')

    def on_camera_info(self, msg: CameraInfo):
        if self.fx is None and msg.k[0] > 0.0:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.get_logger().info(
                f'已获取相机内参: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}'
            )

    def on_rgbd(self, rgb_msg: Image, depth_msg: Image):
        if self.fx is None:
            return

        t0 = time.perf_counter()

        bgr = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) * 0.001  # 毫米转米
        else:
            depth = depth.astype(np.float32)

        # 第 1 步：2D 视觉检测
        dets_2d = detect_2d(bgr)

        # 查相机光学系 -> 目标坐标系（odom）的 TF 变换
        try:
            tf_opt_to_target = self.tf_buffer.lookup_transform(
                self.target_frame, self.optical_frame, rclpy.time.Time(), timeout=Duration(seconds=0.1)
            )
        except Exception as e:
            now = time.time()
            if now - self.last_log_time > 2.0:
                self.last_log_time = now
                self.get_logger().warn(f'等待 TF ({self.optical_frame} -> {self.target_frame}): {e}')
            return

        det_array = Detection3DArray()
        det_array.header.stamp = rgb_msg.header.stamp
        det_array.header.frame_id = self.target_frame

        markers = MarkerArray()
        # 先清掉上一帧旧 Marker，避免残影
        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        markers.markers.append(clear_m)

        debug_vis = bgr.copy()
        summary_lines = []

        for idx, d in enumerate(dets_2d):
            label = d['label']
            x1, y1, x2, y2 = d['bbox']
            mask = d['mask'] > 0

            # 第 2 步：从掩码中取出有效深度像素，做针孔反投影 -> 相机光学系 3D 点
            vs, us = np.where(mask)
            zs = depth[vs, us]
            valid = np.isfinite(zs) & (zs > 0.15) & (zs < 8.0)
            if np.count_nonzero(valid) < 25:
                continue

            us = us[valid].astype(np.float32)
            vs = vs[valid].astype(np.float32)
            zs = zs[valid]

            # 针孔反投影核心 3 行公式（相机光学系：X右、Y下、Z前）
            xs_opt = (us - self.cx) * zs / self.fx
            ys_opt = (vs - self.cy) * zs / self.fy

            # 用 10%~90% 分位数去除边缘离群噪点，算出可见表面的宽/高与前表面深度
            x_lo, x_hi = np.percentile(xs_opt, [10, 90])
            y_lo, y_hi = np.percentile(ys_opt, [10, 90])
            z_front = float(np.median(zs))

            size_w = max(0.08, float(x_hi - x_lo))   # 横向宽度 (m)
            size_h = max(0.08, float(y_hi - y_lo))   # 纵向高度 (m)
            # 单视角深度相机只看到物体前表面，用宽度的 0.5 倍近似补齐沿深度方向的中心厚度
            size_d = size_w
            cx_opt = 0.5 * float(x_lo + x_hi)
            cy_opt = 0.5 * float(y_lo + y_hi)
            cz_opt = z_front + 0.5 * size_d

            # 第 3 步：用 TF2 把 3D 中心从相机光学系转到机器人世界系 (odom)
            pt_opt = PointStamped()
            pt_opt.header.frame_id = self.optical_frame
            pt_opt.header.stamp = rgb_msg.header.stamp
            pt_opt.point.x = cx_opt
            pt_opt.point.y = cy_opt
            pt_opt.point.z = cz_opt
            pt_world = tf2_geometry_msgs.do_transform_point(pt_opt, tf_opt_to_target)

            wx = pt_world.point.x
            wy = pt_world.point.y
            wz = pt_world.point.z

            # 第 4 步：填充标准 vision_msgs/Detection3D
            det3d = Detection3D()
            det3d.header = det_array.header
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = label
            hyp.hypothesis.score = float(d['score'])
            det3d.results.append(hyp)
            det3d.bbox.center.position.x = wx
            det3d.bbox.center.position.y = wy
            det3d.bbox.center.position.z = wz
            det3d.bbox.center.orientation.w = 1.0
            det3d.bbox.size.x = size_d
            det3d.bbox.size.y = size_w
            det3d.bbox.size.z = size_h
            det_array.detections.append(det3d)

            # 在 RViz2 里画半透明 3D 立方体 + 悬浮文字标签
            r, g, b = CLASS_COLORS.get(label, (0.9, 0.9, 0.2))
            cube = Marker()
            cube.header = det_array.header
            cube.ns = 'boxes_3d'
            cube.id = idx * 2 + 1
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose = det3d.bbox.center
            cube.scale.x = size_d
            cube.scale.y = size_w
            cube.scale.z = size_h
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = r, g, b, 0.45
            markers.markers.append(cube)

            txt = Marker()
            txt.header = det_array.header
            txt.ns = 'labels_3d'
            txt.id = idx * 2 + 2
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = wx
            txt.pose.position.y = wy
            txt.pose.position.z = wz + 0.5 * size_h + 0.14
            txt.scale.z = 0.12
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 0.95
            txt.text = f'{label}\n({wx:.2f}, {wy:.2f}, {wz:.2f})m'
            markers.markers.append(txt)

            # 在 2D 调试画面上画框与距离
            cv2.rectangle(debug_vis, (x1, y1), (x2, y2), (int(b * 255), int(g * 255), int(r * 255)), 2)
            cv2.putText(
                debug_vis, f'{label} {z_front:.2f}m', (x1, max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
            )
            summary_lines.append(
                f'{label}: 3D=({wx:.2f}, {wy:.2f}, {wz:.2f})m size=({size_d:.2f}x{size_w:.2f}x{size_h:.2f})m'
            )

        self.pub_det3d.publish(det_array)
        self.pub_markers.publish(markers)
        dbg_msg = self.bridge.cv2_to_imgmsg(debug_vis, encoding='bgr8')
        dbg_msg.header = rgb_msg.header
        self.pub_debug_img.publish(dbg_msg)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        now = time.time()
        if now - self.last_log_time > 2.0:
            self.last_log_time = now
            self.get_logger().info(
                f'检测到 {len(det_array.detections)} 个 3D 目标 | 耗时 {dt_ms:.1f} ms | '
                + (' ; '.join(summary_lines) if summary_lines else '视野内无目标')
            )


def main():
    rclpy.init()
    node = Detector3DNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
