import cv2
import numpy as np


def photo_like(h, w, seed=0):
    """A smooth, textured BGR image, closer to a camera frame than pure noise."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (max(h // 8, 2), max(w // 8, 2), 3), dtype=np.uint8)
    return np.ascontiguousarray(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC))


def make_pose(shoulder_y=0.65, shoulder_half=0.15, ear_y=0.40, ear_half=0.06, shoulder_dy=0.0,
              ear_dy=0.0, head_dx=0.0, center_x=0.5, visibility=1.0, swap_labels=False):
    """A 33 point pose with only the shoulders and ears meaningful.

    shoulder_dy / ear_dy: how much lower the picture-right point is than the picture-left one.
    head_dx: sideways shift of both ears. swap_labels puts the model's "left" points on the picture's right.
    """
    from camapp.types import (LEFT_EAR, LEFT_SHOULDER, NOSE, POSE_POINTS, RIGHT_EAR, RIGHT_SHOULDER,
                              Landmark, Pose)

    points = [Landmark(0.5, 0.5, 0.0, visibility) for _ in range(POSE_POINTS)]
    left_s = Landmark(center_x - shoulder_half, shoulder_y - shoulder_dy / 2, 0.0, visibility)
    right_s = Landmark(center_x + shoulder_half, shoulder_y + shoulder_dy / 2, 0.0, visibility)
    left_e = Landmark(center_x - ear_half + head_dx, ear_y - ear_dy / 2, 0.0, visibility)
    right_e = Landmark(center_x + ear_half + head_dx, ear_y + ear_dy / 2, 0.0, visibility)
    if swap_labels:
        left_s, right_s, left_e, right_e = right_s, left_s, right_e, left_e
    points[LEFT_SHOULDER], points[RIGHT_SHOULDER] = left_s, right_s
    points[LEFT_EAR], points[RIGHT_EAR] = left_e, right_e
    points[NOSE] = Landmark(center_x + head_dx, ear_y + 0.03, 0.0, visibility)
    return Pose(tuple(points))
