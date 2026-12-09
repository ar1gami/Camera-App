"""Posture checker mode: watches shoulders and ears and warns about slouching.

This is a simple geometric check on two to four points. It is a nudge to sit
up, not medical advice.
"""
import cv2

from ..posture import PostureAnalyzer
from ..types import LEFT_EAR, LEFT_SHOULDER, RIGHT_EAR, RIGHT_SHOULDER
from .base import Mode

GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def _px(landmark, w, h):
    return int(round(landmark.x * (w - 1))), int(round(landmark.y * (h - 1)))


class PostureMode(Mode):
    name = "Posture"
    help = "c: calibrate (sit the way you want to sit first). x: forget calibration."

    def __init__(self, tracker, analyzer=None):
        self.tracker = tracker
        self.analyzer = analyzer or PostureAnalyzer()
        self.reading = None

    def process(self, frame, t_ms):
        h, w = frame.shape[:2]
        pose = self.tracker.detect(frame, t_ms)
        self.reading = self.analyzer.update(pose, w, h, t_ms / 1000.0)
        r = self.reading
        if r.visible and pose is not None:
            colour = RED if r.alerting else (ORANGE if r.issues else GREEN)
            ls, rs = _px(pose[LEFT_SHOULDER], w, h), _px(pose[RIGHT_SHOULDER], w, h)
            le, re = _px(pose[LEFT_EAR], w, h), _px(pose[RIGHT_EAR], w, h)
            cv2.line(frame, ls, rs, colour, 3)
            cv2.line(frame, le, re, colour, 3)
            cv2.line(frame, ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2),
                     ((le[0] + re[0]) // 2, (le[1] + re[1]) // 2), colour, 2)
        if r.alerting:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 8)
        return frame

    def status(self):
        r = self.reading
        if r is None:
            return "Posture"
        if not r.visible:
            return "Posture: sit so your shoulders and ears are in view"
        if r.calibration_progress:
            done, needed = r.calibration_progress
            return f"Posture: calibrating {done}/{needed}, sit the way you want to sit"
        if r.issues:
            text = ", ".join(r.issues)
            return f"Posture: {text}" + (" (sit up!)" if r.alerting else "")
        if not r.calibrated:
            return "Posture: ok against level, press c to calibrate"
        return "Posture: good"

    def on_key(self, key):
        if key in (ord("c"), ord("C")):
            self.analyzer.start_calibration()
        elif key in (ord("x"), ord("X")):
            self.analyzer.clear_calibration()

    def close(self):
        close = getattr(self.tracker, "close", None)
        if close:
            close()
