"""Plain data types for tracking results, independent of MediaPipe.

Everything in the app works on these, so the logic can be tested with made up
landmarks and the tracker can be swapped without touching the modes.
Coordinates are normalized: x runs 0..1 across the image, y runs 0..1 down.
"""
from dataclasses import dataclass
from typing import Tuple

# Hand landmark indices (MediaPipe hand model, 21 points).
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
HAND_POINTS = 21

# Pose landmark indices (MediaPipe pose model, 33 points).
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
POSE_POINTS = 33


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass(frozen=True)
class Hand:
    landmarks: Tuple[Landmark, ...]
    handedness: str = ""  # what the model said. Not used for any logic, see pick_hands.

    def __getitem__(self, index: int) -> Landmark:
        return self.landmarks[index]


@dataclass(frozen=True)
class Pose:
    landmarks: Tuple[Landmark, ...]

    def __getitem__(self, index: int) -> Landmark:
        return self.landmarks[index]
