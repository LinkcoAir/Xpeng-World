#!/usr/bin/env python3
"""
xpworld_perception/detector_node.py
YOLOv8/YOLO26 real-time object detection node.
Subscribes:
  - /xpworld/camera/rgb   (sensor_msgs/Image)
  - /xpworld/camera/depth (sensor_msgs/Image)
Publishes:
  - /xpworld/perception/detections (xpworld_msgs/DetectionArray)
  - /xpworld/perception/annotated  (sensor_msgs/Image)  [optional, for debug]
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from xpworld_msgs.msg import Detection, DetectionArray
import numpy as np
import cv2
import os


class DetectorNode(Node):
    """YOLO-based object detector for XP World Mini."""

    # Classes we specifically care about for driving scenarios
    DRIVING_CLASSES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
        5: 'bus', 7: 'truck',
        9: 'traffic_light', 10: 'fire_hydrant',
        11: 'stop_sign',
        13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog',
        17: 'horse',
        33: 'kite', 34: 'baseball_bat', 35: 'baseball_glove',
        36: 'skateboard',
        39: 'bottle', 40: 'wine_glass', 41: 'cup',
        55: 'orange', 56: 'apple', 57: 'broccoli',
        58: 'carrot',
        63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard',
        67: 'cell_phone',
        73: 'book',
        74: 'clock',
        75: 'vase',
        76: 'scissors',
        77: 'teddy_bear',
    }

    def __init__(self):
        super().__init__('detector_node')

        # ---- Parameters ----
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('use_tensorrt', True)
        self.declare_parameter('publish_annotated', False)
        self.declare_parameter('device', 'cuda:0')

        model_path = self.get_parameter('model_path').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        self.iou_threshold = self.get_parameter('iou_threshold').value
        self.use_tensorrt = self.get_parameter('use_tensorrt').value
        self.publish_annotated = self.get_parameter('publish_annotated').value
        device = self.get_parameter('device').value

        # ---- Load YOLO model ----
        try:
            from ultralytics import YOLO
        except ImportError:
            self.get_logger().error(
                'ultralytics not installed. Run: pip install ultralytics'
            )
            raise

        # Check for TensorRT engine
        trt_path = model_path.replace('.pt', '.engine')
        if self.use_tensorrt and os.path.exists(trt_path):
            self.get_logger().info(f'Loading TensorRT engine: {trt_path}')
            self.model = YOLO(trt_path)
        elif self.use_tensorrt and device == 'cuda:0':
            self.get_logger().info(
                f'Exporting {model_path} to TensorRT engine...'
            )
            model = YOLO(model_path)
            model.export(format='engine', device=0, half=True)
            self.model = YOLO(trt_path)
            self.get_logger().info('TensorRT engine ready')
        else:
            self.get_logger().info(f'Loading PyTorch model: {model_path}')
            self.model = YOLO(model_path)

        # ---- Subscribers ----
        self.rgb_sub = self.create_subscription(
            Image, '/xpworld/camera/rgb', self.rgb_callback, 10
        )
        self.depth_sub = self.create_subscription(
            Image, '/xpworld/camera/depth', self.depth_callback, 10
        )

        # ---- Publishers ----
        self.detection_pub = self.create_publisher(
            DetectionArray, '/xpworld/perception/detections', 10
        )
        self.annotated_pub = None
        if self.publish_annotated:
            self.annotated_pub = self.create_publisher(
                Image, '/xpworld/perception/annotated', 10
            )

        self.bridge = CvBridge()
        self.latest_depth = None
        self.latest_depth_ts = None

        self.get_logger().info('DetectorNode ready')

    def depth_callback(self, msg):
        """Cache the latest depth image for distance estimation."""
        self.latest_depth = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='passthrough'
        )
        self.latest_depth_ts = msg.header.stamp

    def rgb_callback(self, msg):
        """Main detection pipeline on each RGB frame."""
        frame = self.bridge.imgmsg_to_cv2(msg, encoding='bgr8')
        h, w = frame.shape[:2]

        # ---- Run YOLO inference ----
        results = self.model(frame, verbose=False)[0]
        boxes = results.boxes

        det_array = DetectionArray()
        det_array.detections = []

        if boxes is None:
            self.detection_pub.publish(det_array)
            return

        for i in range(len(boxes)):
            conf = float(boxes.conf[i])
            if conf < self.conf_threshold:
                continue

            cls_id = int(boxes.cls[i])
            cls_name = results.names.get(cls_id, f'class_{cls_id}')

            # Get bounding box
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            # Build detection message
            det = Detection()
            det.class_name = cls_name
            det.confidence = conf
            det.x_center = ((x1 + x2) / 2) / w
            det.y_center = ((y1 + y2) / 2) / h
            det.width = (x2 - x1) / w
            det.height = (y2 - y1) / h

            # Estimate distance from depth image
            if self.latest_depth is not None:
                try:
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    # Clamp to image bounds
                    cx = np.clip(cx, 0, self.latest_depth.shape[1] - 1)
                    cy = np.clip(cy, 0, self.latest_depth.shape[0] - 1)
                    # Take median depth in a 5x5 patch for robustness
                    patch = self.latest_depth[
                        max(0, cy - 2):min(self.latest_depth.shape[0], cy + 3),
                        max(0, cx - 2):min(self.latest_depth.shape[1], cx + 3),
                    ]
                    depth_mm = np.median(patch[patch > 0]) if np.any(patch > 0) else 0
                    det.distance = depth_mm / 1000.0  # mm to meters
                except Exception:
                    det.distance = -1.0  # Unknown
            else:
                det.distance = -1.0

            # Simple azimuth estimation (simplified - no lens model)
            det.azimuth = (det.x_center - 0.5) * 69.0  # ~69 deg horizontal FOV

            det.object_id = -1  # Will be assigned by tracker

            det_array.detections.append(det)

        self.detection_pub.publish(det_array)

        # ---- Optional: publish annotated image ----
        if self.annotated_pub and self.publish_annotated:
            annotated = frame.copy()
            for det in det_array.detections:
                x1 = int((det.x_center - det.width / 2) * w)
                y1 = int((det.y_center - det.height / 2) * h)
                x2 = int((det.x_center + det.width / 2) * w)
                y2 = int((det.y_center + det.height / 2) * h)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{det.class_name} {det.confidence:.2f} {det.distance:.1f}m'
                cv2.putText(
                    annotated, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                )
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            ann_msg.header = msg.header
            self.annotated_pub.publish(ann_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
