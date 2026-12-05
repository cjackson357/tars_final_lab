#!/usr/bin/env python3
"""
Classifier node (DEBUG build): raw Image -> /sign_label (Int32).

Debug topics (view in rqt_image_view):
  /classifier/debug_mask     binary color mask after morphology
  /classifier/debug_overlay  frame + chosen contour/bbox + label
Params: model_path, image_topic, debug (bool), min_area
"""
import os
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Int32

EMPTY_LABEL = 3   # "nothing" class; must match behavior_manager.py
PAD, K_NN = 10, 5
FEAT_LEN = 33 * 25 * 3   # 2475, must match the trained model
RANGES = [
    ('green', (30, 35, 120), (55, 255, 255)),
    ('blue', (85, 45, 80), (115, 255, 255)),
    ('pink', (160, 120, 100), (175, 255, 255)),
]

CHANNELS = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}


def image_to_bgr(msg):
    """sensor_msgs/Image -> BGR uint8 array (no cv_bridge). None if unsupported."""
    ch = CHANNELS.get(msg.encoding)
    if ch is None:
        return None
    arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if msg.encoding == 'rgba8':
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if msg.encoding == 'bgra8':
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if msg.encoding == 'mono8':
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(arr)  # bgr8


class Classifier(Node):
    def __init__(self):
        super().__init__('classifier')
        self.declare_parameter('model_path', 'knn_model.xml')
        self.declare_parameter('image_topic', '/simulated_camera/image_raw')
        self.declare_parameter('debug', True)
        self.declare_parameter('min_area', 150.0)
        path = os.path.expanduser(self.get_parameter('model_path').value)
        self.topic = self.get_parameter('image_topic').value
        self.debug = self.get_parameter('debug').value
        self.min_area = self.get_parameter('min_area').value
        log = self.get_logger()

        # ---- [1] model ----
        log.info(f'[1/model] path={path} abs={os.path.abspath(path)} exists={os.path.isfile(path)}')
        self.model = cv2.ml.KNearest_load(path)
        if self.model is None or not self.model.isTrained():
            log.error('[1/model] model NOT trained / failed to load -> every prediction will be garbage')
        else:
            vc = self.model.getVarCount()
            log.info(f'[1/model] trained OK, var_count={vc} (expected {FEAT_LEN})')
            if vc != FEAT_LEN:
                log.error('[1/model] feature length mismatch -> findNearest will fail')

        self._last_dbg = {}
        self.n_frames = 0
        self.n_frames_last = 0
        self.create_subscription(Image, self.topic, self._cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(Int32, '/sign_label', 10)
        self.mask_pub = self.create_publisher(CompressedImage, '/classifier/debug_mask/compressed', 1)
        self.overlay_pub = self.create_publisher(CompressedImage, '/classifier/debug_overlay/compressed', 1)
        self.create_timer(3.0, self._watchdog)

    # ---------------- helpers ----------------
    def _dbg(self, msg, period=1.0):
        # throttle per tag ([3/frame], [4/mask], ...) so every stage gets logged
        if not self.debug:
            return
        tag = msg.split(']')[0] + msg.split(']')[1][:6] if ']' in msg else msg[:8]
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_dbg.get(tag, -1e9) >= period:
            self._last_dbg[tag] = now
            self.get_logger().info(msg)

    def _publish_img(self, pub, img):
        if pub.get_subscription_count() == 0:
            return
        ok, buf = cv2.imencode('.jpg', img)
        if ok:
            m = CompressedImage()
            m.header.stamp = self.get_clock().now().to_msg()
            m.format = 'jpeg'
            m.data = buf.tobytes()
            pub.publish(m)

    def _watchdog(self):
        got = self.n_frames - self.n_frames_last
        self.n_frames_last = self.n_frames
        npub = self.count_publishers(self.topic)
        if got == 0:
            self.get_logger().warn(
                f'[2/image] NO frames in 3s on {self.topic} (publishers on topic: {npub}). '
                f'Check `ros2 topic hz {self.topic}`')
        else:
            self.get_logger().info(f'[2/image] {got / 3.0:.1f} frames/s on {self.topic}')

    # ---------------- pipeline ----------------
    def _predict(self, image):
        # [3] frame
        self._dbg(f'[3/frame] shape={image.shape} mean BGR={image.reshape(-1, 3).mean(0).round(0)}')
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)

        # [4] color mask
        mask = np.zeros(hsv.shape[:2], np.uint8)
        counts = {}
        for name, lo, hi in RANGES:
            m = cv2.inRange(hsv, lo, hi)
            counts[name] = int(cv2.countNonZero(m))
            mask |= m
        self._dbg(f'[4/mask] px per color: {counts}  total={cv2.countNonZero(mask)}')

        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
        self._dbg(f'[4/mask] after morphology: {cv2.countNonZero(mask)} px')
        self._publish_img(self.mask_pub, mask)

        # [5] contours
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = sorted([cv2.contourArea(c) for c in cnts], reverse=True)
        self._dbg(f'[5/contours] raw={len(cnts)} top areas={[int(a) for a in areas[:5]]} min_area={self.min_area}')
        cnts = [c for c in cnts if cv2.contourArea(c) > self.min_area]
        if not cnts:
            self._dbg('[5/contours] none above min_area -> label 0')
            self._publish_img(self.overlay_pub, image)
            return EMPTY_LABEL
        c = max(cnts, key=cv2.contourArea)

        # [6] crop + features
        fill = np.zeros_like(mask)
        cv2.drawContours(fill, [c], -1, 255, -1)
        sil = cv2.bitwise_and(mask, fill)
        x, y, w, h = cv2.boundingRect(c)
        H, W = sil.shape
        sil = sil[max(y - PAD, 0):min(y + h + PAD, H), max(x - PAD, 0):min(x + w + PAD, W)]
        self._dbg(f'[6/crop] bbox=({x},{y},{w},{h}) crop shape={sil.shape} nonzero={cv2.countNonZero(sil)}')
        sil = cv2.cvtColor(sil, cv2.COLOR_GRAY2BGR)
        feat = cv2.resize(sil, (25, 33)).reshape(1, FEAT_LEN).astype(np.float32)

        # [7] KNN
        ret, _, neigh, dist = self.model.findNearest(feat, K_NN)
        label = int(ret)
        self._dbg(f'[7/knn] label={label} neighbors={neigh.astype(int).tolist()} dists={np.round(dist, 0).tolist()}')

        if self.overlay_pub.get_subscription_count() > 0:
            ov = image.copy()
            cv2.drawContours(ov, [c], -1, (0, 255, 0), 2)
            cv2.rectangle(ov, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(ov, f'label {label}', (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self._publish_img(self.overlay_pub, ov)
        return label

    def _cb(self, msg):
        self.n_frames += 1
        try:
            frame = image_to_bgr(msg)
        except Exception as e:
            self.get_logger().error(f'[2/image] conversion failed: {e!r}', throttle_duration_sec=2.0)
            return
        if frame is None:
            self.get_logger().error(f'[2/image] unsupported encoding {msg.encoding}',
                                    throttle_duration_sec=2.0)
            return
        try:
            label = self._predict(frame)
        except Exception as e:  # surface silent failures
            self.get_logger().error(f'[predict] exception: {e!r}', throttle_duration_sec=2.0)
            return
        self.pub.publish(Int32(data=label))
        self._dbg(f'[8/publish] /sign_label = {label}')


def main():
    rclpy.init()
    node = Classifier()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
