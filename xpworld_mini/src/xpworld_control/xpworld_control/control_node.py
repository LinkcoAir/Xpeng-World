#!/usr/bin/env python3
"""
xpworld_control/control_node.py
Motion control node: converts risk assessments into motor commands.
Subscribes:
  - /xpworld/risk/assessments (xpworld_msgs/RiskAssessmentArray)
Publishes:
  - /xpworld/control/state    (std_msgs/String)  [for monitoring]
Controls:
  - STM32 over serial for motor speed commands
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from xpworld_msgs.msg import RiskAssessmentArray
import serial
import struct
import time


class ControlNode(Node):
    """Safety-critical motion controller for XP World Mini."""

    # Control states
    STATE_NORMAL = 'NORMAL'
    STATE_CAUTION = 'CAUTION'
    STATE_EMERGENCY = 'EMERGENCY'
    STATE_STOPPED = 'STOPPED'

    def __init__(self):
        super().__init__('control_node')

        # ---- Parameters ----
        self.declare_parameter('serial_port', '/dev/ttyUSB1')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('max_speed', 150)       # PWM 0-255
        self.declare_parameter('caution_speed_ratio', 0.3)  # 30% speed in caution
        self.declare_parameter('emergency_stop_delay', 0.0) # seconds
        self.declare_parameter('use_simulation', False)  # No STM32? Use sim mode

        serial_port = self.get_parameter('serial_port').value
        baudrate = self.get_parameter('baudrate').value
        self.max_speed = self.get_parameter('max_speed').value
        self.caution_speed_ratio = self.get_parameter('caution_speed_ratio').value
        self.use_simulation = self.get_parameter('use_simulation').value

        # ---- Subscribers ----
        self.risk_sub = self.create_subscription(
            RiskAssessmentArray,
            '/xpworld/risk/assessments',
            self.risk_callback,
            10,
        )

        # ---- Publishers ----
        self.state_pub = self.create_publisher(
            String, '/xpworld/control/state', 10
        )

        # ---- Serial to STM32 ----
        self.serial = None
        if not self.use_simulation:
            try:
                self.serial = serial.Serial(serial_port, baudrate, timeout=0.1)
                self.get_logger().info(f'Connected to STM32 on {serial_port}')
            except Exception as e:
                self.get_logger().warn(
                    f'STM32 not found on {serial_port}: {e}. '
                    f'Running in simulation mode.'
                )
                self.use_simulation = True

        # ---- State ----
        self.current_state = self.STATE_STOPPED
        self.target_speed = 0
        self.last_risk_time = None
        self.emergency_active = False

        # ---- Safety: timeout watchdog ----
        self.watchdog_timer = self.create_timer(0.5, self.watchdog)
        self.last_risk_msg_time = self.get_clock().now()

        # ---- Speed ramp for smooth transitions ----
        self.actual_speed = 0
        self.ramp_timer = self.create_timer(0.05, self.speed_ramp)  # 20 Hz

        self.get_logger().info('ControlNode ready')

    def risk_callback(self, msg):
        """Process risk assessments and determine control action."""
        self.last_risk_msg_time = self.get_clock().now()

        if len(msg.assessments) == 0:
            return

        max_risk = msg.max_risk_score

        # ---- Three-tier response ----
        if max_risk >= 0.8:
            # EMERGENCY: immediate stop
            new_state = self.STATE_EMERGENCY
            self.target_speed = 0
            if not self.emergency_active:
                self.get_logger().error(
                    f'🚨 EMERGENCY STOP! Max risk: {max_risk:.3f}, '
                    f'Track ID: {msg.worst_track_id}'
                )
                # Print reasoning from the worst assessment
                for ra in msg.assessments:
                    if ra.track_id == msg.worst_track_id:
                        self.get_logger().error(f'   Reason: {ra.reasoning}')
                        break
            self.emergency_active = True

        elif max_risk >= 0.5:
            # CAUTION: slow down
            new_state = self.STATE_CAUTION
            self.target_speed = int(self.max_speed * self.caution_speed_ratio)
            self.emergency_active = False
            self.get_logger().warn(
                f'⚠  CAUTION: slowing to {self.target_speed}. '
                f'Risk: {max_risk:.3f}'
            )

        elif max_risk >= 0.3:
            # ATTENTION: light warning, maintain speed but monitor
            new_state = self.STATE_NORMAL
            self.target_speed = self.max_speed
            self.emergency_active = False

        else:
            # SAFE: normal driving
            new_state = self.STATE_NORMAL
            self.target_speed = self.max_speed
            self.emergency_active = False

        # Publish state change
        if new_state != self.current_state:
            self.current_state = new_state
            state_msg = String()
            state_msg.data = self.current_state
            self.state_pub.publish(state_msg)

    def speed_ramp(self):
        """Smoothly ramp actual speed toward target (prevents jerky motion)."""
        if abs(self.actual_speed - self.target_speed) < 5:
            self.actual_speed = self.target_speed
        elif self.actual_speed < self.target_speed:
            self.actual_speed += 5  # Accelerate gradually
        else:
            self.actual_speed -= 15  # Decelerate faster for safety

        self.actual_speed = max(0, min(self.max_speed, self.actual_speed))
        self._send_motor_command(self.actual_speed, self.actual_speed)

    def watchdog(self):
        """Safety watchdog: if no risk messages for 2 seconds, stop."""
        elapsed = (
            self.get_clock().now() - self.last_risk_msg_time
        ).nanoseconds / 1e9

        if elapsed > 2.0 and self.actual_speed > 0:
            self.get_logger().error(
                f'⚠ WATCHDOG: No risk messages for {elapsed:.1f}s. Stopping!'
            )
            self.target_speed = 0
            self.actual_speed = 0
            self.current_state = self.STATE_STOPPED
            self._send_motor_command(0, 0)

    def _send_motor_command(self, left_speed, right_speed):
        """Send speed command to STM32 over serial.

        Protocol: 0xAA + left_speed(2B signed) + right_speed(2B signed) + checksum
        """
        left = int(np.clip(left_speed, -255, 255))
        right = int(np.clip(right_speed, -255, 255))

        cmd = bytearray([0xAA])
        cmd.extend(struct.pack('>h', left))
        cmd.extend(struct.pack('>h', right))
        cmd.append(sum(cmd) & 0xFF)

        if self.serial and not self.use_simulation:
            try:
                self.serial.write(cmd)
            except Exception as e:
                self.get_logger().warn(
                    f'Serial write error: {e}', throttle_duration_sec=5.0
                )
        else:
            # Simulation mode: just log
            if self.actual_speed > 0:
                self.get_logger().debug(
                    f'[SIM] Motors: L={left} R={right}',
                    throttle_duration_sec=2.0,
                )

    def destroy_node(self):
        """Safe shutdown: stop motors before exiting."""
        self.get_logger().info('Shutting down: stopping motors')
        self._send_motor_command(0, 0)
        time.sleep(0.2)
        if self.serial:
            self.serial.close()
        super().destroy_node()


# numpy clip fallback (no import needed for basic usage)
def np_clip(val, lo, hi):
    return max(lo, min(hi, val))

# Alias for local use
np = type('np', (), {'clip': staticmethod(np_clip)})()


def main(args=None):
    rclpy.init(args=args)
    node = ControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
