#!/usr/bin/env python3
"""
xpworld_fusion/fusion_node.py
Multi-sensor fusion node: synchronizes camera, depth, LiDAR data,
projects detections to BEV, and publishes fused object list.
Subscribes:
  - /xpworld/camera/rgb
  - /xpworld/camera/depth
  - /xpworld/perception/detections
  - /xpworld/lidar/scan
Publishes:
  - /xpworld/fusion/bev_objects (custom JSON-like via DetectionArray)
  - /xpworld/fusion/bev_image   (sensor_msgs/Image)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from cv_bridge import CvBridge
from xpworld_msgs.msg import Detection, DetectionArray

from .bev_projector import BEVProjector

import numpy as np


class FusionNode(Node):
    """Multi-sensor fusion node for XP World Mini."""

    def __init__(self):
        super().__init__('fusion_node')

        # ---- BEV Projector ----
        self.bev = BEVProjector(
            fx=617.3, fy=617.3,
            cx=320.0, cy=240.0,
            image_width=640, image_height=480,
            camera_height=0.15,
            bev_range_x=20.0,
            bev_range_y=10.0,
            bev_resolution=0.1,
        )

        # ---- Subscribers ----
        self.rgb_sub = self.create_subscription(
            Image, '/xpworld/camera/rgb', self.rgb_callback, 10
        )
        self.depth_sub = self.create_subscription(
            Image, '/xpworld/camera/depth', self.depth_callback, 10
        )
        self.detection_sub = self.create_subscription(
            DetectionArray, '/xpworld/perception/detections',
            self.detection_callback, 10
        )
        self.lidar_sub = self.create_subscription(
            LaserScan, '/xpworld/lidar/scan', self.lidar_callback, 10
        )

        # ---- Publishers ----
        self.bev_det_pub = self.create_publisher(
            DetectionArray, '/xpworld/fusion/bev_detections', 10
        )
        self.bev_img_pub = self.create_publisher(
            Image, '/xpworld/fusion/bev_image', 10
        )

        self.bridge = CvBridge()

        # ---- State ----
        self.latest_detections = None
        self.latest_detections_ts = None
        self.latest_lidar_scan = None
        self.latest_lidar_ts = None

        # ---- Processing timer (10 Hz) ----
        self.timer = self.create_timer(0.1, self.process_callback)

        self.get_logger().info('FusionNode ready')

    def rgb_callback(self, msg):
        pass  # Not directly used; detections already processed

    def depth_callback(self, msg):
        pass  # Handled in detector_node

    def detection_callback(self, msg):
        """Cache latest detections."""
        self.latest_detections = msg.detections
        self.latest_detections_ts = self.get_clock().now()

    def lidar_callback(self, msg):
        """Cache latest LiDAR scan."""
        self.latest_lidar_scan = msg
        self.latest_lidar_ts = self.get_clock().now()

    def process_callback(self):
        """Regular fusion processing."""
        if self.latest_detections is None:
            return

        # ---- Step 1: Project detections to BEV ----
        bev_objects = self.bev.project_detections_to_bev(
            self.latest_detections
        )

        # ---- Step 2: Fuse with LiDAR if available ----
        if self.latest_lidar_scan is not None:
            lidar_ranges = self.latest_lidar_scan.ranges
            n = len(lidar_ranges)
            lidar_angles = np.linspace(
                self.latest_lidar_scan.angle_min,
                self.latest_lidar_scan.angle_max,
                n,
                endpoint=False,
            )
            bev_objects = self.bev.fuse_with_lidar(
                bev_objects, lidar_ranges, lidar_angles
            )

        # ---- Step 3: Convert back to DetectionArray for downstream ----
        det_array = DetectionArray()
        for obj in bev_objects:
            det = Detection()
            det.object_id = obj['id']
            det.class_name = obj['class_name']
            det.confidence = obj['confidence']
            det.distance = obj['distance']
            det.azimuth = obj.get('azimuth', 0.0)
            # Store BEV coordinates in normalized fields
            # x_center = forward pos / range, y_center = lateral pos / range
            det.x_center = obj['x'] / self.bev.bev_range_x
            det.y_center = (obj['y'] + self.bev.bev_range_y) / (
                2 * self.bev.bev_range_y
            )
            det_array.detections.append(det)

        self.bev_det_pub.publish(det_array)

        # ---- Step 4: Render BEV visualization ----
        bev_img = self.bev.render_bev_image(bev_objects)
        img_msg = self.bridge.cv2_to_imgmsg(bev_img, encoding='bgr8')
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = 'bev_map'
        self.bev_img_pub.publish(img_msg)


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
