"""MediaPipe Tasks adapters. Each returns the plain types from camapp.types.

Only this file imports mediapipe, and it does so lazily, so the rest of the
app and its tests do not need it installed.
"""
import cv2

from .types import Hand, Landmark, Pose


def hands_from_result(result):
    """Convert a HandLandmarkerResult into a list of Hand."""
    hands = []
    for i, points in enumerate(result.hand_landmarks):
        label = ""
        if i < len(result.handedness) and result.handedness[i]:
            label = result.handedness[i][0].category_name or ""
        hands.append(Hand(tuple(Landmark(p.x, p.y, p.z) for p in points), label))
    return hands


def pose_from_result(result):
    """Convert a PoseLandmarkerResult into the first Pose, or None."""
    if not result.pose_landmarks:
        return None
    points = result.pose_landmarks[0]
    return Pose(tuple(
        Landmark(p.x, p.y, p.z, 1.0 if p.visibility is None else p.visibility) for p in points
    ))


class _Base:
    def __init__(self, track_width):
        if track_width < 64:
            raise ValueError("track_width must be at least 64")
        self.track_width = track_width
        self._last_ms = -1
        self._landmarker = None

    def _prepare(self, frame):
        """Downscale (landmarks are normalized so this does not change the result), BGR to RGB, wrap."""
        import mediapipe as mp

        h, w = frame.shape[:2]
        if w > self.track_width:
            small = cv2.resize(frame, (self.track_width, max(1, round(h * self.track_width / w))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    def _timestamp(self, t_ms):
        """MediaPipe needs strictly increasing integer milliseconds."""
        ts = max(int(t_ms), self._last_ms + 1)
        self._last_ms = ts
        return ts

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class HandTracker(_Base):
    def __init__(self, model_path, track_width=480, max_hands=2):
        super().__init__(track_width)
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame, t_ms):
        result = self._landmarker.detect_for_video(self._prepare(frame), self._timestamp(t_ms))
        return hands_from_result(result)


class PoseTracker(_Base):
    def __init__(self, model_path, track_width=480):
        super().__init__(track_width)
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame, t_ms):
        result = self._landmarker.detect_for_video(self._prepare(frame), self._timestamp(t_ms))
        return pose_from_result(result)
