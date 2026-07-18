#!/usr/bin/env python3
"""
xpworld_tracker/tracker_node.py
Multi-object tracking using DeepSORT.
Assigns stable IDs across frames and maintains trajectory history.
Subscribes:
  - /xpworld/fusion/bev_detections (xpworld_msgs/DetectionArray)
Publishes:
  - /xpworld/tracker/tracks (xpworld_msgs/TrackArray)
"""

import rclpy
from rclpy.node import Node
from xpworld_msgs.msg import DetectionArray, Track, TrackArray
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# Lightweight DeepSORT-style tracker (no external dependency needed)
# ---------------------------------------------------------------------------

class KalmanBoxTracker:
    """Simple Kalman filter for bounding box tracking."""
    count = 0

    def __init__(self, bbox, class_name, confidence):
        """
        bbox: [x, y, w, h] normalized
        """
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.bbox = np.array(bbox, dtype=np.float32)
        self.class_name = class_name
        self.confidence = confidence
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

        # Simple KF state: [x, y, w, h, vx, vy]
        self.kf_state = np.zeros(6, dtype=np.float32)
        self.kf_state[:4] = bbox
        self.kf_cov = np.eye(6, dtype=np.float32) * 10.0

        # History: list of (timestamp, x, y, distance)
        self.history = []

    def predict(self):
        """Kalman predict step (constant velocity)."""
        # State transition
        dt = 1.0
        F = np.array([
            [1, 0, 0, 0, dt, 0],
            [0, 1, 0, 0, 0, dt],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)

        Q = np.eye(6, dtype=np.float32) * 0.01

        self.kf_state = F @ self.kf_state
        self.kf_cov = F @ self.kf_cov @ F.T + Q
        self.age += 1
        self.time_since_update += 1

        return self.kf_state[:4]

    def update(self, bbox):
        """Kalman update step with measurement."""
        H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=np.float32)
        R = np.eye(4, dtype=np.float32) * 1.0

        z = np.array(bbox, dtype=np.float32)
        y = z - H @ self.kf_state  # innovation

        S = H @ self.kf_cov @ H.T + R
        K = self.kf_cov @ H.T @ np.linalg.inv(S)

        self.kf_state = self.kf_state + K @ y
        self.kf_cov = (np.eye(6) - K @ H) @ self.kf_cov

        self.bbox = self.kf_state[:4].copy()
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1


def iou(bbox1, bbox2):
    """Compute IoU between two bounding boxes [x, y, w, h]."""
    x1 = max(bbox1[0] - bbox1[2] / 2, bbox2[0] - bbox2[2] / 2)
    y1 = max(bbox1[1] - bbox1[3] / 2, bbox2[1] - bbox2[3] / 2)
    x2 = min(bbox1[0] + bbox1[2] / 2, bbox2[0] + bbox2[2] / 2)
    y2 = min(bbox1[1] + bbox1[3] / 2, bbox2[1] + bbox2[3] / 2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = bbox1[2] * bbox1[3]
    area2 = bbox2[2] * bbox2[3]
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0


class TrackerNode(Node):
    """Multi-object tracker for XP World Mini."""

    def __init__(self):
        super().__init__('tracker_node')

        # ---- Parameters ----
        self.declare_parameter('max_age', 30)         # frames before removal
        self.declare_parameter('min_hits', 3)          # confirmations needed
        self.declare_parameter('iou_threshold', 0.3)   # association threshold
        self.declare_parameter('max_history', 150)     # max trajectory points

        self.max_age = self.get_parameter('max_age').value
        self.min_hits = self.get_parameter('min_hits').value
        self.iou_threshold = self.get_parameter('iou_threshold').value
        self.max_history = self.get_parameter('max_history').value

        # ---- Subscribers ----
        self.det_sub = self.create_subscription(
            DetectionArray,
            '/xpworld/fusion/bev_detections',
            self.detection_callback,
            10,
        )

        # ---- Publishers ----
        self.track_pub = self.create_publisher(
            TrackArray, '/xpworld/tracker/tracks', 10
        )

        # ---- State ----
        self.trackers = []          # list of KalmanBoxTracker
        self.track_id_counter = 0
        self.frame_count = 0

        self.get_logger().info('TrackerNode ready')

    def detection_callback(self, msg):
        """Process new detections and update tracks."""
        self.frame_count += 1
        timestamp = self.get_clock().now().nanoseconds / 1e9

        # ---- Convert detections to bbox format ----
        detections = []
        for det in msg.detections:
            bbox = [det.x_center, det.y_center, det.width, det.height]
            detections.append({
                'bbox': bbox,
                'class_name': det.class_name,
                'confidence': det.confidence,
                'distance': det.distance,
                'azimuth': det.azimuth,
            })

        # ---- Predict all existing trackers ----
        predicted_bboxes = []
        for trk in self.trackers:
            pred = trk.predict()
            predicted_bboxes.append(pred)

        # ---- Hungarian-style IoU matching ----
        matched = set()
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(self.trackers)))

        # Build cost matrix
        for t_idx, trk in enumerate(self.trackers):
            for d_idx, det in enumerate(detections):
                if d_idx in matched:
                    continue
                score = iou(trk.bbox, det['bbox'])
                if score > self.iou_threshold:
                    trk.update(det['bbox'])
                    trk.class_name = det['class_name']
                    trk.confidence = det['confidence']
                    # Record history
                    trk.history.append({
                        't': timestamp,
                        'x': det['bbox'][0],
                        'y': det['bbox'][1],
                        'distance': det['distance'],
                    })
                    if len(trk.history) > self.max_history:
                        trk.history = trk.history[-self.max_history:]
                    matched.add(d_idx)
                    unmatched_detections.remove(d_idx)
                    unmatched_trackers.remove(t_idx)
                    break

        # ---- Create new trackers for unmatched detections ----
        for d_idx in unmatched_detections:
            det = detections[d_idx]
            trk = KalmanBoxTracker(det['bbox'], det['class_name'], det['confidence'])
            trk.history.append({
                't': timestamp,
                'x': det['bbox'][0],
                'y': det['bbox'][1],
                'distance': det['distance'],
            })
            self.trackers.append(trk)

        # ---- Remove dead trackers ----
        self.trackers = [
            trk for trk in self.trackers
            if trk.time_since_update <= self.max_age
        ]

        # ---- Publish confirmed tracks ----
        track_array = TrackArray()
        for trk in self.trackers:
            if trk.hit_streak < self.min_hits:
                continue

            track_msg = Track()
            track_msg.track_id = trk.id
            track_msg.class_name = trk.class_name
            track_msg.age = float(trk.age) / 30.0  # approximate seconds
            track_msg.hits = trk.hits
            track_msg.x = float(trk.bbox[0])
            track_msg.y = float(trk.bbox[1])
            track_msg.z = 0.0

            # Compute velocity from history
            if len(trk.history) >= 5:
                recent = trk.history[-5:]
                dt_hist = recent[-1]['t'] - recent[0]['t']
                if dt_hist > 0:
                    track_msg.vx = float(
                        (recent[-1]['x'] - recent[0]['x']) / dt_hist
                    )
                    track_msg.vy = float(
                        (recent[-1]['y'] - recent[0]['y']) / dt_hist
                    )
                    track_msg.speed = float(np.sqrt(
                        track_msg.vx ** 2 + track_msg.vy ** 2
                    ))
                    track_msg.heading = float(np.arctan2(
                        track_msg.vy, track_msg.vx
                    ))

            # Pack history
            hist_x = []
            hist_y = []
            hist_t = []
            for h in trk.history:
                hist_x.append(float(h['x']))
                hist_y.append(float(h['y']))
                hist_t.append(float(h['t']))
            track_msg.history_x = hist_x
            track_msg.history_y = hist_y
            track_msg.history_t = hist_t

            track_array.tracks.append(track_msg)

        self.track_pub.publish(track_array)

        self.get_logger().debug(
            f'Frame {self.frame_count}: {len(track_array.tracks)} tracks, '
            f'{len(detections)} detections',
            throttle_duration_sec=5.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
