#!/usr/bin/env python3
"""
xpworld_risk/risk_node.py
Risk assessment node: computes collision risk from predicted trajectories.
Subscribes:
  - /xpworld/world_model/predictions (xpworld_msgs/PredictionArray)
  - /xpworld/tracker/tracks         (xpworld_msgs/TrackArray)
Publishes:
  - /xpworld/risk/assessments       (xpworld_msgs/RiskAssessmentArray)
"""

import rclpy
from rclpy.node import Node
from xpworld_msgs.msg import (
    PredictionArray,
    TrackArray,
    RiskAssessment,
    RiskAssessmentArray,
)
import numpy as np


class RiskAssessmentNode(Node):
    """Collision risk assessment for XP World Mini."""

    # Risk thresholds
    RISK_EMERGENCY = 0.8   # Must stop immediately
    RISK_CAUTION = 0.5     # Slow down and prepare
    RISK_ATTENTION = 0.3   # Monitor closely

    def __init__(self):
        super().__init__('risk_node')

        # ---- Parameters ----
        self.declare_parameter('safety_radius', 1.5)      # meters
        self.declare_parameter('reaction_time', 0.5)      # seconds
        self.declare_parameter('max_deceleration', 3.0)   # m/s^2
        self.declare_parameter('ego_width', 0.3)          # meters (model car)
        self.declare_parameter('ego_length', 0.4)         # meters
        self.declare_parameter('enable_social_boost', True)

        self.safety_radius = self.get_parameter('safety_radius').value
        self.reaction_time = self.get_parameter('reaction_time').value
        self.max_decel = self.get_parameter('max_deceleration').value
        self.ego_width = self.get_parameter('ego_width').value
        self.ego_length = self.get_parameter('ego_length').value
        self.enable_social = self.get_parameter('enable_social_boost').value

        # ---- Ego vehicle state ----
        self.ego_speed = 0.0       # m/s
        self.ego_steering = 0.0    # radians, 0 = straight
        self.ego_x = 0.0
        self.ego_y = 0.0

        # ---- Subscribers ----
        self.pred_sub = self.create_subscription(
            PredictionArray,
            '/xpworld/world_model/predictions',
            self.prediction_callback,
            10,
        )
        self.track_sub = self.create_subscription(
            TrackArray,
            '/xpworld/tracker/tracks',
            self.track_callback,
            10,
        )

        # ---- Publishers ----
        self.risk_pub = self.create_publisher(
            RiskAssessmentArray,
            '/xpworld/risk/assessments',
            10,
        )

        # ---- State ----
        self.latest_tracks = {}
        self.track_risks = {}  # track_id -> historical risk scores

        self.get_logger().info('RiskAssessmentNode ready')

    def track_callback(self, msg):
        """Cache latest track info for speed/distance context."""
        for track in msg.tracks:
            self.latest_tracks[track.track_id] = track

    def prediction_callback(self, msg):
        """Compute risk for each predicted trajectory."""
        if not msg.predictions:
            return

        risk_array = RiskAssessmentArray()
        max_risk = 0.0
        worst_id = -1

        # ---- Step 1: Compute ego vehicle future trajectory ----
        ego_traj = self._compute_ego_trajectory(len(msg.predictions[0].trajectory_x))

        for pred in msg.predictions:
            # ---- Step 2: Build predicted object trajectory ----
            obj_traj = []
            for i in range(len(pred.trajectory_x)):
                obj_traj.append((pred.trajectory_x[i], pred.trajectory_y[i]))

            # ---- Step 3: Find minimum distance between ego and object ----
            min_dist = float('inf')
            ttc = float('inf')
            collision_t = -1

            for t in range(min(len(ego_traj), len(obj_traj))):
                ex, ey = ego_traj[t]
                ox, oy = obj_traj[t]
                dist = np.sqrt((ex - ox) ** 2 + (ey - oy) ** 2)

                if dist < min_dist:
                    min_dist = dist

                # Check collision: distance < safety radius
                if dist < self.safety_radius and ttc == float('inf'):
                    ttc = t * 0.1  # 100ms per step -> seconds
                    collision_t = t

            # ---- Step 4: Compute risk score ----
            risk_score = self._compute_risk_score(min_dist, ttc, pred)

            # ---- Step 5: Social interaction boost ----
            if self.enable_social:
                risk_score = self._apply_social_boost(
                    risk_score, pred.track_id
                )

            # ---- Step 6: Build risk assessment message ----
            ra = RiskAssessment()
            ra.track_id = pred.track_id

            # Get class from tracker
            if pred.track_id in self.latest_tracks:
                ra.object_class = self.latest_tracks[pred.track_id].class_name
                ra.object_speed = self.latest_tracks[pred.track_id].speed
                ra.object_heading = self.latest_tracks[pred.track_id].heading

            ra.risk_score = float(risk_score)
            ra.ttc = float(ttc)
            ra.min_distance = float(min_dist)
            ra.risk_level = self._risk_to_level(risk_score)

            # ---- Step 7: Generate human-readable reasoning ----
            ra.reasoning = self._generate_reasoning(
                ra, pred, ttc, min_dist
            )

            risk_array.assessments.append(ra)

            if risk_score > max_risk:
                max_risk = risk_score
                worst_id = pred.track_id

        risk_array.max_risk_score = float(max_risk)
        risk_array.worst_track_id = worst_id

        self.risk_pub.publish(risk_array)

    def _compute_ego_trajectory(self, n_steps):
        """Compute ego vehicle's future trajectory assuming constant speed + steering."""
        traj = []
        x, y = self.ego_x, self.ego_y
        heading = 0.0  # Ego faces forward (x-axis)

        dt = 0.1
        for _ in range(n_steps):
            x += self.ego_speed * np.cos(heading) * dt
            y += self.ego_speed * np.sin(heading) * dt
            if self.ego_speed > 0.1:
                heading += self.ego_steering * dt
            traj.append((x, y))

        return traj

    def _compute_risk_score(self, min_dist, ttc, pred):
        """Compute comprehensive risk score from distance, time, speed, and confidence."""
        # Distance factor: closer = higher risk
        if min_dist < self.safety_radius:
            dist_factor = 1.0
        elif min_dist < 5.0:
            dist_factor = max(0.0, 1.0 - (min_dist - self.safety_radius) / (5.0 - self.safety_radius))
        else:
            dist_factor = 0.0

        # Time factor: less time = higher risk
        if ttc < 1.0:
            time_factor = 1.0
        elif ttc < 3.0:
            time_factor = 1.0 - (ttc - 1.0) / 2.0
        else:
            time_factor = 0.0

        # Speed factor: higher ego speed = higher risk
        speed_factor = min(1.0, self.ego_speed / 5.0)  # normalized to 5 m/s

        # Confidence factor: lower confidence = higher uncertainty risk
        conf_factor = 1.0 - pred.prediction_confidence
        conf_factor = max(0.0, conf_factor)  # inverted: low confidence boosts risk

        # Weighted combination
        risk = (
            0.35 * dist_factor
            + 0.35 * time_factor
            + 0.15 * speed_factor
            + 0.15 * conf_factor
        )

        # Clamp
        return max(0.0, min(1.0, risk))

    def _apply_social_boost(self, risk, track_id):
        """Boost risk if nearby objects are interacting socially."""
        if track_id not in self.latest_tracks:
            return risk

        current = self.latest_tracks[track_id]

        for other_id, other_track in self.latest_tracks.items():
            if other_id == track_id:
                continue

            dist = np.sqrt(
                (current.x - other_track.x) ** 2
                + (current.y - other_track.y) ** 2
            )

            # Two pedestrians within 2 meters of each other
            if (
                dist < 2.0
                and current.class_name == 'person'
                and other_track.class_name == 'person'
            ):
                # Social interaction: higher unpredictability
                return min(1.0, risk * 1.3)

            # Child + adult pair near road
            if dist < 1.5:
                return min(1.0, risk * 1.2)

        return risk

    def _risk_to_level(self, score):
        """Convert continuous risk score to discrete level."""
        if score >= self.RISK_EMERGENCY:
            return 3  # DANGER
        elif score >= self.RISK_CAUTION:
            return 2  # CAUTION
        elif score >= self.RISK_ATTENTION:
            return 1  # ATTENTION
        else:
            return 0  # SAFE

    def _generate_reasoning(self, ra, pred, ttc, min_dist):
        """Generate human-readable risk explanation — key differentiator!"""
        obj_label = ra.object_class if ra.object_class else '目标'

        if ra.risk_score >= self.RISK_EMERGENCY:
            if ttc < 1.0:
                return (
                    f"⚠ ⚠ 紧急！{obj_label}将在{ttc:.1f}秒内进入车辆路径，"
                    f"碰撞概率极高，必须立即制动！"
                )
            elif min_dist < self.safety_radius:
                return (
                    f"⚠ ⚠ 危险！{obj_label}已进入安全区域(距离{min_dist:.1f}m)，"
                    f"立即停车！"
                )
            else:
                return (
                    f"⚠ 高危预警：{obj_label}轨迹与车辆路径交叉，"
                    f"最近距离仅{min_dist:.1f}m，建议紧急制动"
                )

        elif ra.risk_score >= self.RISK_CAUTION:
            if pred.behavior_label == 'approaching':
                return (
                    f"⚠ 注意：{obj_label}正在接近车辆，速度{ra.object_speed:.1f}m/s，"
                    f"请减速并保持监控"
                )
            else:
                return (
                    f"⚠ 警戒：{obj_label}距车辆{min_dist:.1f}m，"
                    f"可能存在风险，建议降低车速"
                )

        elif ra.risk_score >= self.RISK_ATTENTION:
            return (
                f"💡 关注：{obj_label}在{min_dist:.1f}m处，"
                f"当前行为'{pred.behavior_label}'，继续观察"
            )
        else:
            return (
                f"✅ 安全：{obj_label}轨迹与车辆路径无交叉，"
                f"距离{min_dist:.1f}m，正常行驶"
            )

    def update_ego_state(self, speed, steering=0.0):
        """Called externally to update ego vehicle state."""
        self.ego_speed = speed
        self.ego_steering = steering


def main(args=None):
    rclpy.init(args=args)
    node = RiskAssessmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
