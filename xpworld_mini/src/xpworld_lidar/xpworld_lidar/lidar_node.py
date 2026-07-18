#!/usr/bin/env python3
"""
xpworld_lidar/lidar_node.py
RPLIDAR A1/A2 laser scanner driver node.
Publishes:
  - /xpworld/lidar/scan (sensor_msgs/LaserScan)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
import numpy as np


class LidarNode(Node):
    """RPLIDAR driver node for XP World Mini."""

    def __init__(self):
        super().__init__('lidar_node')

        # ---- Parameters ----
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('scan_frequency', 10.0)  # Hz
        self.declare_parameter('range_min', 0.15)        # meters
        self.declare_parameter('range_max', 12.0)        # meters
        self.declare_parameter('angle_min', 0.0)         # radians
        self.declare_parameter('angle_max', 6.283185)    # 2*pi radians
        self.declare_parameter('samples_per_scan', 360)

        port = self.get_parameter('port').value
        self.scan_frequency = self.get_parameter('scan_frequency').value
        self.range_min = self.get_parameter('range_min').value
        self.range_max = self.get_parameter('range_max').value
        self.angle_min = self.get_parameter('angle_min').value
        self.angle_max = self.get_parameter('angle_max').value
        self.samples = self.get_parameter('samples_per_scan').value

        # ---- Initialize RPLIDAR ----
        try:
            from rplidar import RPLidar
            self.lidar = RPLidar(port)
            self.lidar.start_motor()
            self.lidar_connected = True
            self.get_logger().info(f'RPLIDAR connected on {port}')
        except Exception as e:
            self.get_logger().error(f'RPLIDAR init failed: {e}')
            self.get_logger().info('Running in simulation mode (random data)')
            self.lidar = None
            self.lidar_connected = False

        # ---- Publisher ----
        self.scan_pub = self.create_publisher(LaserScan, '/xpworld/lidar/scan', 10)

        # ---- Timer ----
        period = 1.0 / self.scan_frequency
        self.timer = self.create_timer(period, self.scan_callback)
        self.get_logger().info(f'LidarNode ready, scanning at {self.scan_frequency} Hz')

    def scan_callback(self):
        """Read one full scan and publish."""
        if self.lidar_connected:
            self._publish_real_scan()
        else:
            self._publish_simulated_scan()

    def _publish_real_scan(self):
        """Read real RPLIDAR data."""
        try:
            scan_data = []
            for i, (quality, angle, distance) in enumerate(
                self.lidar.iter_meas(self.samples)
            ):
                # Convert mm to meters
                dist_m = float(distance) / 1000.0
                # Clamp to valid range
                if self.range_min <= dist_m <= self.range_max:
                    scan_data.append(dist_m)
                else:
                    scan_data.append(float('inf'))

            msg = self._build_scan_msg(scan_data)
            self.scan_pub.publish(msg)

        except Exception as e:
            self.get_logger().warn(
                f'Lidar read error: {e}', throttle_duration_sec=5.0
            )

    def _publish_simulated_scan(self):
        """Generate simulated scan data for testing without hardware."""
        angles = np.linspace(
            self.angle_min, self.angle_max, self.samples, endpoint=False
        )

        # Simulate a few objects at different distances
        ranges = np.full(self.samples, float('inf'), dtype=np.float32)
        # Object at 1.5m, 30 degrees wide
        obj_center = int(self.samples * 0.25)  # ~90 degrees
        for i in range(obj_center - 15, obj_center + 15):
            if 0 <= i < self.samples:
                ranges[i] = 1.5 + np.random.normal(0, 0.02)
        # Wall at 3m on the right
        for i in range(int(self.samples * 0.5), int(self.samples * 0.7)):
            ranges[i] = 3.0 + np.random.normal(0, 0.03)

        msg = self._build_scan_msg(ranges.tolist())
        self.scan_pub.publish(msg)

    def _build_scan_msg(self, ranges):
        """Construct a LaserScan message."""
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'lidar_link'
        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_max
        msg.angle_increment = (self.angle_max - self.angle_min) / len(ranges)
        msg.time_increment = 0.0
        msg.scan_time = 1.0 / self.scan_frequency
        msg.range_min = self.range_min
        msg.range_max = self.range_max
        msg.ranges = ranges
        msg.intensities = [0.0] * len(ranges)
        return msg

    def destroy_node(self):
        """Clean shutdown."""
        if self.lidar_connected and self.lidar:
            try:
                self.lidar.stop()
                self.lidar.stop_motor()
                self.lidar.disconnect()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LidarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
