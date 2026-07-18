#!/usr/bin/env python3
"""
xpworld_world_model/inference_node.py
Real-time inference node for the trajectory prediction world model.
Subscribes:
  - /xpworld/tracker/tracks (xpworld_msgs/TrackArray)
Publishes:
  - /xpworld/world_model/predictions (xpworld_msgs/PredictionArray)
"""

import rclpy
from rclpy.node import Node
from xpworld_msgs.msg import TrackArray, Prediction, PredictionArray
import numpy as np
import torch
import os
import sys

# Allow import of model from sibling module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xpworld_world_model.model import TrajectoryTransformer


class InferenceNode(Node):
    """World model inference node for XP World Mini."""

    def __init__(self):
        super().__init__('world_model_inference_node')

        # ---- Parameters ----
        self.declare_parameter('model_path', 'models/xpworld_trajectory_predictor.pt')
        self.declare_parameter('obs_len', 50)
        self.declare_parameter('pred_len', 30)
        self.declare_parameter('dt', 0.1)  # seconds per timestep
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('min_history', 10)  # min frames before predicting

        model_path = self.get_parameter('model_path').value
        self.obs_len = self.get_parameter('obs_len').value
        self.pred_len = self.get_parameter('pred_len').value
        self.dt = self.get_parameter('dt').value
        self.min_history = self.get_parameter('min_history').value

        # ---- Device ----
        device_str = self.get_parameter('device').value
        self.device = torch.device(
            device_str if torch.cuda.is_available() else 'cpu'
        )
        self.get_logger().info(f'Using device: {self.device}')

        # ---- Load model ----
        self.model = None
        self.norm_stats = None
        self._load_model(model_path)

        # ---- Subscribers ----
        self.track_sub = self.create_subscription(
            TrackArray,
            '/xpworld/tracker/tracks',
            self.track_callback,
            10,
        )

        # ---- Publishers ----
        self.pred_pub = self.create_publisher(
            PredictionArray,
            '/xpworld/world_model/predictions',
            10,
        )

        # ---- Runtime stats ----
        self.prediction_count = 0
        self.total_inference_time = 0.0

        self.get_logger().info('InferenceNode ready')

    def _load_model(self, model_path):
        """Load the trained trajectory predictor."""
        # Look in several locations
        search_paths = [
            model_path,
            os.path.expanduser(f'~/xpworld_ws/models/{os.path.basename(model_path)}'),
            os.path.join(
                os.path.dirname(__file__), '..', '..', '..', 'models',
                os.path.basename(model_path),
            ),
        ]

        found = None
        for p in search_paths:
            if os.path.exists(p):
                found = p
                break

        if found is None:
            self.get_logger().warn(
                f'Model not found at {model_path}. '
                f'Running in dummy mode (constant velocity prediction). '
                f'Run train.py first to generate a model.'
            )
            return

        self.get_logger().info(f'Loading model from {found}')

        try:
            self.model = TrajectoryTransformer(
                input_dim=3,
                output_dim=2,
                d_model=128,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            ).to(self.device)

            state_dict = torch.load(found, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()

            # Load normalization stats if available
            norm_path = os.path.join(os.path.dirname(found), 'norm_stats.npz')
            if os.path.exists(norm_path):
                self.norm_stats = np.load(norm_path)
                self.get_logger().info('Loaded normalization stats')

            self.get_logger().info('Model loaded successfully')

        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            self.model = None

    def track_callback(self, msg):
        """Process tracked objects and predict future trajectories."""
        timestamp = self.get_clock().now().nanoseconds / 1e9
        pred_array = PredictionArray()

        for track in msg.tracks:
            # Build history array
            hist_len = len(track.history_x)
            if hist_len < self.min_history:
                continue

            # Pad or truncate to obs_len
            hist_x = list(track.history_x)
            hist_y = list(track.history_y)

            if hist_len < self.obs_len:
                # Pad at the beginning with first value
                pad_len = self.obs_len - hist_len
                hist_x = [hist_x[0]] * pad_len + hist_x
                hist_y = [hist_y[0]] * pad_len + hist_y
            else:
                hist_x = hist_x[-self.obs_len:]
                hist_y = hist_y[-self.obs_len:]

            # Compute heading at each step (approximate)
            headings = []
            for i in range(len(hist_x)):
                if i == 0:
                    headings.append(0.0)
                else:
                    dx = hist_x[i] - hist_x[i - 1]
                    dy = hist_y[i] - hist_y[i - 1]
                    headings.append(
                        np.arctan2(dy, dx + 1e-8)
                    )

            obs_np = np.stack([hist_x, hist_y, headings], axis=1).astype(np.float32)

            # Normalize if stats available
            if self.norm_stats is not None:
                obs_np = (
                    obs_np - self.norm_stats['obs_mean'].squeeze()
                ) / self.norm_stats['obs_std'].squeeze()

            # ---- Predict ----
            import time
            t_start = time.time()

            if self.model is not None:
                pred_np, conf_np = self.model.predict_single(obs_np)
            else:
                # Dummy constant-velocity prediction
                pred_np, conf_np = self._dummy_predict(hist_x, hist_y)

            inference_ms = (time.time() - t_start) * 1000
            self.total_inference_time += inference_ms
            self.prediction_count += 1

            # Denormalize
            if self.norm_stats is not None:
                pred_np = (
                    pred_np * self.norm_stats['tgt_std'].squeeze()
                    + self.norm_stats['tgt_mean'].squeeze()
                )

            # ---- Build Prediction message ----
            pred_msg = Prediction()
            pred_msg.track_id = track.track_id

            # Trajectory in meters
            for i in range(len(pred_np)):
                pred_msg.trajectory_x.append(float(pred_np[i, 0]))
                pred_msg.trajectory_y.append(float(pred_np[i, 1]))
                pred_msg.trajectory_z.append(0.0)  # Assume ground plane
                pred_msg.timestamps.append(float(timestamp + i * self.dt))

            # Average confidence
            pred_msg.prediction_confidence = float(np.mean(conf_np))

            # Simple behavior classification
            pred_msg.behavior_label = self._classify_behavior(pred_np, conf_np)

            pred_array.predictions.append(pred_msg)

        self.pred_pub.publish(pred_array)

        # Log stats periodically
        if self.prediction_count > 0 and self.prediction_count % 100 == 0:
            avg_time = self.total_inference_time / self.prediction_count
            self.get_logger().info(
                f'Avg inference: {avg_time:.1f}ms per prediction '
                f'({self.prediction_count} total)'
            )

    def _dummy_predict(self, hist_x, hist_y):
        """Simple constant-velocity fallback prediction."""
        pred_np = np.zeros((self.pred_len, 2), dtype=np.float32)
        conf_np = np.ones(self.pred_len, dtype=np.float32) * 0.5

        if len(hist_x) >= 3:
            vx = (hist_x[-1] - hist_x[-3]) / (2 * self.dt)
            vy = (hist_y[-1] - hist_y[-3]) / (2 * self.dt)
            for i in range(self.pred_len):
                pred_np[i, 0] = hist_x[-1] + vx * (i + 1) * self.dt
                pred_np[i, 1] = hist_y[-1] + vy * (i + 1) * self.dt
            conf_np = np.linspace(0.8, 0.2, self.pred_len)  # Decreasing confidence

        return pred_np, conf_np

    def _classify_behavior(self, trajectory, confidence):
        """Simple heuristic behavior classification."""
        if len(trajectory) < 2:
            return 'unknown'

        start = trajectory[0]
        end = trajectory[-1]
        displacement = np.linalg.norm(end - start)  # Use L2 norm correctly

        if displacement < 1.0:  # meters
            return 'standing'
        elif np.mean(confidence) > 0.7:
            # Check if approaching ego vehicle (negative x direction)
            dx = end[0] - start[0]
            if abs(dx) < 0.5:
                return 'walking_along'
            elif dx < 0:
                return 'approaching'
            else:
                return 'moving_away'
        else:
            return 'uncertain'


def main(args=None):
    rclpy.init(args=args)
    node = InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
