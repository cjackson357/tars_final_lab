#!/usr/bin/env python3
"""
Drive control node.
In : /drive_cmd (String: FORWARD | LEFT | RIGHT | AROUND | STOP)
     /scan, /odom, /image_raw/compressed
Out: /cmd_vel (Twist), /drive_status (String: ARRIVED | TURN_DONE)

FORWARD: drive straight (hold grid heading, or steer on sign centroid when a
         sign is visible) until the front wall is at `stop_distance`.
Turns  : rotate in place to a new absolute grid heading (no drift buildup).
"""
import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String

# Same sign colors as the classifier (green, blue, pink/red)
RANGES = [
    ((30, 35, 120), (55, 255, 255)),
    ((85, 45, 80), (115, 255, 255)),
    ((160, 120, 100), (175, 255, 255)),
]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class DriveControl(Node):
    def __init__(self):
        super().__init__('drive_control')
        p = self.declare_parameter
        p('cell_size', 0.40)         # m, grid cell width
        p('max_lin', 0.15)           # m/s
        p('min_lin', 0.04)           # m/s
        p('kp_lin', 0.8)
        p('kp_sign', 0.8)            # rad/s per unit normalized pixel error
        p('kp_heading', 1.5)
        p('max_ang', 0.6)            # rad/s while driving
        p('turn_max_ang', 1.0)
        p('turn_min_ang', 0.15)
        p('turn_kp', 1.5)
        p('turn_tol', 0.02)          # rad
        p('dist_tol', 0.01)          # m
        p('front_half_angle_deg', 5.0)
        p('sign_min_area', 300.0)    # px
        p('sign_timeout', 0.5)       # s

        g = lambda n: self.get_parameter(n).value
        self.cell = g('cell_size')
        self.stop_dist = self.cell / 2.0   # robot center to wall at cell center
        self.g = g

        self.mode = 'IDLE'
        self.yaw = None
        self.heading_goal = None
        self.front = None
        self.sign_err = None
        self.sign_time = None
        self.arrive_count = 0

        self.create_subscription(String, '/drive_cmd', self._cmd_cb, 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(CompressedImage, '/image_raw/compressed', self._img_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/drive_status', 10)
        self.create_timer(0.05, self._loop)

    # ---------------- callbacks ----------------
    def _odom_cb(self, msg):
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.heading_goal is None:
            self.heading_goal = self.yaw

    def _scan_cb(self, msg):
        r = np.asarray(msg.ranges, dtype=np.float32)
        ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ang = np.arctan2(np.sin(ang), np.cos(ang))
        sel = np.abs(ang) < math.radians(self.g('front_half_angle_deg'))
        v = r[sel]
        v = v[np.isfinite(v) & (v > msg.range_min) & (v < msg.range_max)]
        self.front = float(np.median(v)) if v.size else None

    def _img_cb(self, msg):
        if self.mode != 'FORWARD':
            return
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (11, 11), 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in RANGES:
            mask |= cv2.inRange(hsv, lo, hi)
        mask = cv2.dilate(cv2.erode(mask, None, iterations=2), None, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > self.g('sign_min_area')]
        if not cnts:
            self.sign_err = None
            return
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        W = frame.shape[1]
        self.sign_err = ((x + w / 2.0) - W / 2.0) / (W / 2.0)   # + = sign right of center
        self.sign_time = self.get_clock().now()

    def _cmd_cb(self, msg):
        c = msg.data.upper()
        if self.heading_goal is None and c != 'STOP':
            self.get_logger().warn('No odom yet; ignoring command')
            return
        if c == 'FORWARD':
            self.arrive_count = 0
            self.mode = 'FORWARD'
        elif c in ('LEFT', 'RIGHT', 'AROUND'):
            self.heading_goal = wrap(self.heading_goal + {'LEFT': math.pi / 2,
                                                          'RIGHT': -math.pi / 2,
                                                          'AROUND': math.pi}[c])
            self.mode = 'TURN'
        elif c == 'STOP':
            self.mode = 'IDLE'
            self.cmd_pub.publish(Twist())
        else:
            self.get_logger().warn(f'Unknown command {c}')

    # ---------------- control loop ----------------
    def _sign_fresh(self):
        if self.sign_err is None or self.sign_time is None:
            return False
        return (self.get_clock().now() - self.sign_time).nanoseconds * 1e-9 < self.g('sign_timeout')

    def _loop(self):
        if self.mode == 'IDLE' or self.yaw is None:
            return
        cmd = Twist()

        if self.mode == 'TURN':
            err = wrap(self.heading_goal - self.yaw)
            if abs(err) < self.g('turn_tol'):
                self.cmd_pub.publish(Twist())
                self.mode = 'IDLE'
                self.status_pub.publish(String(data='TURN_DONE'))
                return
            w = clip(self.g('turn_kp') * err, -self.g('turn_max_ang'), self.g('turn_max_ang'))
            if abs(w) < self.g('turn_min_ang'):
                w = math.copysign(self.g('turn_min_ang'), err)
            cmd.angular.z = w

        elif self.mode == 'FORWARD':
            if self.front is None:
                self.cmd_pub.publish(Twist())   # no lidar reading: hold still
                return
            remaining = self.front - self.stop_dist
            if remaining <= self.g('dist_tol'):
                self.arrive_count += 1
                self.cmd_pub.publish(Twist())
                if self.arrive_count >= 3:      # debounce
                    self.mode = 'IDLE'
                    self.status_pub.publish(String(data='ARRIVED'))
                return
            self.arrive_count = 0
            cmd.linear.x = clip(self.g('kp_lin') * remaining, self.g('min_lin'), self.g('max_lin'))
            if self._sign_fresh():
                w = -self.g('kp_sign') * self.sign_err
            else:
                w = self.g('kp_heading') * wrap(self.heading_goal - self.yaw)
            cmd.angular.z = clip(w, -self.g('max_ang'), self.g('max_ang'))

        self.cmd_pub.publish(cmd)


def main():
    rclpy.init()
    node = DriveControl()
    rclpy.spin(node)
    node.cmd_pub.publish(Twist())
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
