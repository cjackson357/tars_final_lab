#!/usr/bin/env python3
"""Classifier node: /image_raw/compressed -> /sign_label (Int32). Always running."""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Int32

EMPTY_LABEL = 0
PAD, MIN_AREA, K_NN = 10, 150, 5
RANGES = [
    ((30, 35, 120), (55, 255, 255)),     # light green
    ((85, 45, 80), (115, 255, 255)),     # cyan/blue
    ((160, 120, 100), (175, 255, 255)),  # pink/red
]


class Classifier(Node):
    def __init__(self):
        super().__init__('classifier')
        self.declare_parameter('model_path', 'knn_model.xml')
        path = self.get_parameter('model_path').value
        self.model = cv2.ml.KNearest_load(path)
        self.create_subscription(CompressedImage, '/image_raw/compressed', self._cb, 10)
        self.pub = self.create_publisher(Int32, '/sign_label', 10)

    def _predict(self, image):
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in RANGES:
            mask |= cv2.inRange(hsv, lo, hi)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > MIN_AREA]
        if not cnts:
            return EMPTY_LABEL
        c = max(cnts, key=cv2.contourArea)

        fill = np.zeros_like(mask)
        cv2.drawContours(fill, [c], -1, 255, -1)
        sil = cv2.bitwise_and(mask, fill)
        x, y, w, h = cv2.boundingRect(c)
        H, W = sil.shape
        sil = sil[max(y - PAD, 0):min(y + h + PAD, H), max(x - PAD, 0):min(x + w + PAD, W)]
        sil = cv2.cvtColor(sil, cv2.COLOR_GRAY2BGR)

        feat = cv2.resize(sil, (25, 33)).reshape(1, 33 * 25 * 3).astype(np.float32)
        ret, _, _, _ = self.model.findNearest(feat, K_NN)
        return int(ret)

    def _cb(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        self.pub.publish(Int32(data=self._predict(frame)))


def main():
    rclpy.init()
    node = Classifier()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
