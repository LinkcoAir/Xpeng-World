#!/usr/bin/env python3
"""
xpworld_cloud/cloud_uploader.py
ROS2 node that uploads dangerous/novel scenarios to the cloud server.
This implements the "fleet learning" concept: every vehicle contributes
edge cases to improve the global world model.
Subscribes:
  - /xpworld/risk/assessments (xpworld_msgs/RiskAssessmentArray)
  - /xpworld/world_model/predictions (xpworld_msgs/PredictionArray)
  - /xpworld/tracker/tracks         (xpworld_msgs/TrackArray)
"""

import rclpy
from rclpy.node import Node
from xpworld_msgs.msg import RiskAssessmentArray, PredictionArray, TrackArray
import requests
import json
import time
import os
import hashlib
from collections import deque


class CloudUploaderNode(Node):
    """Uploads novel/dangerous scenarios to cloud for fleet learning."""

    def __init__(self):
        super().__init__('cloud_uploader_node')

        # ---- Parameters ----
        self.declare_parameter('cloud_url', 'http://localhost:8000')
        self.declare_parameter('upload_threshold', 0.7)  # Min risk to trigger upload
        self.declare_parameter('cooldown_seconds', 30)    # Min time between uploads
        self.declare_parameter('max_buffer', 100)          # Max scenarios in buffer
        self.declare_parameter('vehicle_id', 'xpworld-mini-001')

        self.cloud_url = self.get_parameter('cloud_url').value.rstrip('/')
        self.upload_threshold = self.get_parameter('upload_threshold').value
        self.cooldown = self.get_parameter('cooldown_seconds').value
        self.max_buffer = self.get_parameter('max_buffer').value
        self.vehicle_id = self.get_parameter('vehicle_id').value

        # ---- Subscribers ----
        self.risk_sub = self.create_subscription(
            RiskAssessmentArray,
            '/xpworld/risk/assessments',
            self.risk_callback,
            10,
        )
        self.pred_sub = self.create_subscription(
            PredictionArray,
            '/xpworld/world_model/predictions',
            self.pred_callback,
            10,
        )
        self.track_sub = self.create_subscription(
            TrackArray,
            '/xpworld/tracker/tracks',
            self.track_callback,
            10,
        )

        # ---- State ----
        self.latest_predictions = {}
        self.latest_tracks = {}
        self.last_upload_time = 0
        self.scenario_buffer = deque(maxlen=self.max_buffer)
        self.upload_count = 0

        # ---- Periodic upload timer ----
        self.upload_timer = self.create_timer(5.0, self.process_uploads)

        self.get_logger().info('CloudUploaderNode ready')

    def risk_callback(self, msg):
        """Detect high-risk scenarios and buffer them for upload."""
        now = time.time()

        # Check cooldown
        if now - self.last_upload_time < self.cooldown:
            return

        # Check if any assessment exceeds threshold
        high_risk = [r for r in msg.assessments if r.risk_score >= self.upload_threshold]

        if not high_risk:
            return

        # Build scenario snapshot
        scenario = {
            'vehicle_id': self.vehicle_id,
            'timestamp': now,
            'risk_assessments': [
                {
                    'track_id': r.track_id,
                    'object_class': r.object_class,
                    'risk_score': r.risk_score,
                    'ttc': r.ttc,
                    'min_distance': r.min_distance,
                    'reasoning': r.reasoning,
                }
                for r in high_risk
            ],
        }

        # Attach prediction data for the risky tracks
        scenario['predictions'] = {}
        for r in high_risk:
            if r.track_id in self.latest_predictions:
                pred = self.latest_predictions[r.track_id]
                scenario['predictions'][str(r.track_id)] = {
                    'trajectory_x': pred.get('trajectory_x', []),
                    'trajectory_y': pred.get('trajectory_y', []),
                    'confidence': pred.get('confidence', 0.0),
                    'behavior': pred.get('behavior', 'unknown'),
                }

        # Attach track history
        scenario['tracks'] = {}
        for r in high_risk:
            if r.track_id in self.latest_tracks:
                track = self.latest_tracks[r.track_id]
                scenario['tracks'][str(r.track_id)] = {
                    'history_x': track.get('history_x', []),
                    'history_y': track.get('history_y', []),
                    'speed': track.get('speed', 0.0),
                }

        # Deduplicate (simple hash of the scenario)
        scenario_hash = hashlib.md5(
            json.dumps(scenario, sort_keys=True).encode()
        ).hexdigest()

        for existing in self.scenario_buffer:
            if existing.get('hash') == scenario_hash:
                return  # Duplicate, skip

        scenario['hash'] = scenario_hash
        self.scenario_buffer.append(scenario)
        self.get_logger().info(
            f'Buffered scenario (hash={scenario_hash[:8]}...), '
            f'buffer size: {len(self.scenario_buffer)}'
        )

    def pred_callback(self, msg):
        """Cache predictions by track_id."""
        for pred in msg.predictions:
            self.latest_predictions[pred.track_id] = {
                'trajectory_x': list(pred.trajectory_x),
                'trajectory_y': list(pred.trajectory_y),
                'confidence': pred.prediction_confidence,
                'behavior': pred.behavior_label,
            }

    def track_callback(self, msg):
        """Cache tracks."""
        for track in msg.tracks:
            self.latest_tracks[track.track_id] = {
                'history_x': list(track.history_x),
                'history_y': list(track.history_y),
                'speed': track.speed,
                'class_name': track.class_name,
            }

    def process_uploads(self):
        """Upload buffered scenarios to cloud server."""
        if not self.scenario_buffer:
            return

        while self.scenario_buffer:
            scenario = self.scenario_buffer[0]

            try:
                resp = requests.post(
                    f'{self.cloud_url}/upload_scenario',
                    json=scenario,
                    timeout=10,
                )

                if resp.status_code == 200:
                    self.scenario_buffer.popleft()
                    self.upload_count += 1
                    self.last_upload_time = time.time()
                    self.get_logger().info(
                        f'Uploaded scenario ({self.upload_count} total)'
                    )
                else:
                    self.get_logger().warn(
                        f'Upload failed: HTTP {resp.status_code}'
                    )
                    break  # Retry later

            except requests.exceptions.ConnectionError:
                self.get_logger().warn(
                    'Cloud server unreachable, will retry later',
                    throttle_duration_sec=30,
                )
                break
            except Exception as e:
                self.get_logger().error(f'Upload error: {e}')
                break


def main(args=None):
    rclpy.init(args=args)
    node = CloudUploaderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
