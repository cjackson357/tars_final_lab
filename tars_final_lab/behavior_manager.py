#!/usr/bin/env python3
"""
Behavior manager: state machine.
In : /sign_label (Int32), /drive_status (String)
Out: /drive_cmd (String)

States: STARTUP -> DRIVING -> AT_SIGN -> TURNING -> DRIVING ... -> DONE
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String

# EDIT to match your model's labels. 0 = no sign.
ACTION_MAP = {
    1: 'LEFT',
    2: 'RIGHT',
    3: 'AROUND',
    4: 'STOP',      # goal
    5: 'FORWARD',   # continue straight
}


class BehaviorManager(Node):
    def __init__(self):
        super().__init__('behavior_manager')
        self.state = 'STARTUP'
        self.last_label = 0   # last non-empty classification since last action

        self.create_subscription(Int32, '/sign_label', self._label_cb, 10)
        self.create_subscription(String, '/drive_status', self._status_cb, 10)
        self.cmd_pub = self.create_publisher(String, '/drive_cmd', 10)
        self._start_timer = self.create_timer(2.0, self._start)   # let connections form

    def _send(self, cmd):
        self.get_logger().info(f'[{self.state}] -> {cmd}')
        self.cmd_pub.publish(String(data=cmd))

    def _start(self):
        self._start_timer.cancel()
        self.state = 'DRIVING'
        self._send('FORWARD')

    def _label_cb(self, msg):
        if msg.data != 0:
            self.last_label = msg.data
        if self.state == 'AT_SIGN':      # arrived with no sign seen yet: act once one appears
            self._act()

    def _status_cb(self, msg):
        if msg.data == 'ARRIVED' and self.state == 'DRIVING':
            self.state = 'AT_SIGN'
            self._act()
        elif msg.data == 'TURN_DONE' and self.state == 'TURNING':
            self.state = 'DRIVING'
            self._send('FORWARD')

    def _act(self):
        if self.last_label == 0:
            self.get_logger().warn('At cell center but no sign classified yet; waiting')
            return
        action = ACTION_MAP.get(self.last_label)
        label, self.last_label = self.last_label, 0   # consume
        if action is None:
            self.get_logger().error(f'Unmapped label {label}; stopping')
            self.state = 'DONE'
            self._send('STOP')
        elif action == 'STOP':
            self.get_logger().info('Goal sign reached')
            self.state = 'DONE'
            self._send('STOP')
        elif action == 'FORWARD':
            self.state = 'DRIVING'
            self._send('FORWARD')
        else:
            self.state = 'TURNING'
            self._send(action)


def main():
    rclpy.init()
    node = BehaviorManager()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
