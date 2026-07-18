#!/usr/bin/env python3
"""
xpworld_camera/camera_node.py
RealSense D435i RGB-D camera driver node.
Publishes:
  - /xpworld/camera/rgb   (sensor_msgs/Image, bgr8)
  - /xpworld/camera/depth (sensor_msgs/Image, 16UC1)
  - /xpworld/camera/info  (sensor_msgs/CameraInfo)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import pyrealsense2 as rs
import numpy as np
import cv2


class CameraNode(Node):
    """RealSense D435i driver node for XP World Mini."""

    def __init__(self):
        super().__init__('camera_node')

        # ---- Parameters ----
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30)
        self.declare_parameter('enable_depth', True)
        self.declare_parameter('laser_power', 150)  # 激光功率 0-360

        width = self.get_parameter('width').value
        height = self.get_parameter('height').value
        fps = self.get_parameter('fps').value
        self.enable_depth = self.get_parameter('enable_depth').value

        # ---- Publishers ----
        self.rgb_pub = self.create_publisher(Image, '/xpworld/camera/rgb', 10)
        self.depth_pub = self.create_publisher(Image, '/xpworld/camera/depth', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/xpworld/camera/info', 10)

        self.bridge = CvBridge()

        # ---- Initialize RealSense pipeline ----
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

        if self.enable_depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        # Start streaming
        try:
            profile = self.pipeline.start(config)
            self.get_logger().info('RealSense D435i started successfully')
        except Exception as e:
            self.get_logger().error(f'Failed to start RealSense: {e}')
            raise

        # Get depth scale
        if self.enable_depth:
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            self.get_logger().info(f'Depth scale: {self.depth_scale}')

        # Align depth to color
        self.align = rs.align(rs.stream.color)

        # Camera intrinsics
        color_profile = profile.get_stream(rs.stream.color)
        intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
        self.fx = intrinsics.fx
        self.fy = intrinsics.fy
        self.cx = intrinsics.ppx
        self.cy = intrinsics.ppy
        self.get_logger().info(
            f'Camera intrinsics: fx={self.fx:.1f} fy={self.fy:.1f} '
            f'cx={self.cx:.1f} cy={self.cy:.1f}'
        )

        # ---- Timer: publish at configured FPS ----
        self.timer = self.create_timer(1.0 / fps, self.timer_callback)

        # ---- Publish camera info once ----
        self.publish_camera_info(width, height)
        self.info_timer = self.create_timer(5.0, self.publish_camera_info_cb)

        self.get_logger().info('CameraNode ready')

    def publish_camera_info(self, width, height):
        """Build and publish CameraInfo message."""
        cam_info = CameraInfo()
        cam_info.header.stamp = self.get_clock().now().to_msg()
        cam_info.header.frame_id = 'camera_link'
        cam_info.width = width
        cam_info.height = height

        # D435i intrinsic matrix (will be refined at runtime)
        cam_info.k = [
            self.fx, 0.0, self.cx,
            0.0, self.fy, self.cy,
            0.0, 0.0, 1.0
        ]
        cam_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # distortion
        cam_info.distortion_model = 'plumb_bob'

        self.camera_info_msg = cam_info

    def publish_camera_info_cb(self):
        """Periodically republish camera info."""
        self.camera_info_msg.header.stamp = self.get_clock().now().to_msg()
        self.info_pub.publish(self.camera_info_msg)

    def timer_callback(self):
        """Main loop: grab frames and publish."""
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=100)
        except Exception:
            self.get_logger().warn('Frame timeout', throttle_duration_sec=5.0)
            return

        aligned = self.align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame() if self.enable_depth else None

        if not color_frame:
            return

        now = self.get_clock().now().to_msg()

        # ---- Publish RGB ----
        color_image = np.asanyarray(color_frame.get_data())
        rgb_msg = self.bridge.cv2_to_imgmsg(color_image, encoding='bgr8')
        rgb_msg.header.stamp = now
        rgb_msg.header.frame_id = 'camera_link'
        self.rgb_pub.publish(rgb_msg)

        # ---- Publish Depth ----
        if depth_frame and self.enable_depth:
            depth_image = np.asanyarray(depth_frame.get_data())
            depth_msg = self.bridge.cv2_to_imgmsg(
                depth_image, encoding='16UC1'
            )
            depth_msg.header.stamp = now
            depth_msg.header.frame_id = 'camera_link'
            self.depth_pub.publish(depth_msg)

    def destroy_node(self):
        """Clean shutdown."""
        self.pipeline.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
