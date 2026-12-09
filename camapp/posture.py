"""Posture measurement from pose landmarks, with no camera and no MediaPipe in sight.

The camera faces the user, so this looks at what a front view can show:
level shoulders, a level head, a head that stays at its usual height above the
shoulders (a drop means slouching), the body not creeping toward the screen,
and the head not drifting to one side. All of these are measured against a
baseline the user records while sitting the way they want to sit, because a
good position depends on the chair, the desk and the camera.

The thresholds are reasonable starting values, not clinical standards. This is
a reminder tool and not medical advice.
"""
import math
import statistics
from dataclasses import dataclass, fields
from typing import Optional, Tuple

from .types import LEFT_EAR, LEFT_SHOULDER, RIGHT_EAR, RIGHT_SHOULDER, Pose


@dataclass(frozen=True)
class Metrics:
    shoulder_tilt: float  # degrees. 0 is level, positive when the shoulder on the right of the picture is lower
    head_tilt: float      # the same for the line between the ears
    neck_ratio: float     # height of the ear midpoint above the shoulder midpoint, in shoulder widths
    head_offset: float    # sideways shift of the ear midpoint from the shoulder midpoint, in shoulder widths
    size: float           # shoulder width as a fraction of the frame width, a stand-in for distance


@dataclass(frozen=True)
class Thresholds:
    shoulder_tilt_deg: float = 4.0
    head_tilt_deg: float = 8.0
    neck_drop: float = 0.12   # lost this fraction of the baseline neck height
    lean_in: float = 0.15     # shoulders this fraction wider than the baseline
    head_shift: float = 0.25  # this many shoulder widths away from the baseline offset


ISSUE_NAMES = {
    "shoulder_tilt": "uneven shoulders",
    "head_tilt": "head tilted",
    "neck_drop": "head dropping",
    "lean_in": "leaning toward the screen",
    "head_shift": "head shifted sideways",
}


def _left_to_right(a, b):
    """The two landmarks ordered by their place in the picture, so left/right labels never matter."""
    return (a, b) if a.x <= b.x else (b, a)


def measure(pose: Pose, frame_w: int, frame_h: int, min_visibility: float = 0.5) -> Optional[Metrics]:
    """Metrics for one pose, or None when the shoulders or ears are not clearly in view."""
    points = [pose[i] for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_EAR, RIGHT_EAR)]
    if any(p.visibility < min_visibility for p in points):
        return None
    sl, sr = _left_to_right(pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER])
    el, er = _left_to_right(pose[LEFT_EAR], pose[RIGHT_EAR])

    def to_px(p):
        return p.x * frame_w, p.y * frame_h

    (slx, sly), (srx, sry) = to_px(sl), to_px(sr)
    (elx, ely), (erx, ery) = to_px(el), to_px(er)
    shoulder_width = math.hypot(srx - slx, sry - sly)
    if shoulder_width < 1.0:
        return None
    shoulder_mid = ((slx + srx) / 2, (sly + sry) / 2)
    ear_mid = ((elx + erx) / 2, (ely + ery) / 2)
    return Metrics(
        shoulder_tilt=math.degrees(math.atan2(sry - sly, srx - slx)),
        head_tilt=math.degrees(math.atan2(ery - ely, erx - elx)),
        neck_ratio=(shoulder_mid[1] - ear_mid[1]) / shoulder_width,
        head_offset=(ear_mid[0] - shoulder_mid[0]) / shoulder_width,
        size=shoulder_width / frame_w,
    )


def find_issues(current: Metrics, baseline: Optional[Metrics], limits: Thresholds = Thresholds()) -> Tuple[str, ...]:
    """Names of the problems seen. Without a baseline only the two tilts can be judged, against level."""
    base_shoulder = baseline.shoulder_tilt if baseline else 0.0
    base_head = baseline.head_tilt if baseline else 0.0
    found = []
    if abs(current.shoulder_tilt - base_shoulder) > limits.shoulder_tilt_deg:
        found.append(ISSUE_NAMES["shoulder_tilt"])
    if abs(current.head_tilt - base_head) > limits.head_tilt_deg:
        found.append(ISSUE_NAMES["head_tilt"])
    if baseline is not None:
        if baseline.neck_ratio > 0 and (baseline.neck_ratio - current.neck_ratio) / baseline.neck_ratio > limits.neck_drop:
            found.append(ISSUE_NAMES["neck_drop"])
        if baseline.size > 0 and current.size / baseline.size - 1 > limits.lean_in:
            found.append(ISSUE_NAMES["lean_in"])
        if abs(current.head_offset - baseline.head_offset) > limits.head_shift:
            found.append(ISSUE_NAMES["head_shift"])
    return tuple(found)


class Smoother:
    """Exponential smoothing of the metrics, by elapsed time so it does not depend on the frame rate."""

    def __init__(self, tau_s: float = 0.4, max_gap_s: float = 2.0):
        self.tau_s = tau_s
        self.max_gap_s = max_gap_s
        self._value: Optional[Metrics] = None
        self._time = 0.0

    def update(self, metrics: Metrics, t_s: float) -> Metrics:
        if self._value is None or t_s - self._time > self.max_gap_s or t_s <= self._time:
            self._value = metrics
        else:
            alpha = 1 - math.exp(-(t_s - self._time) / self.tau_s)
            self._value = Metrics(
                **{f.name: getattr(self._value, f.name) + alpha * (getattr(metrics, f.name) - getattr(self._value, f.name))
                   for f in fields(Metrics)}
            )
        self._time = t_s
        return self._value

    def reset(self):
        self._value = None


class Calibrator:
    """Collects a number of good readings and takes their median as the baseline."""

    def __init__(self, samples: int = 30):
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.samples = samples
        self._collected = []

    @property
    def progress(self) -> Tuple[int, int]:
        return len(self._collected), self.samples

    def add(self, metrics: Metrics) -> bool:
        """Add a reading. True when enough have been collected."""
        self._collected.append(metrics)
        return len(self._collected) >= self.samples

    def result(self) -> Metrics:
        if not self._collected:
            raise ValueError("no readings collected")
        return Metrics(**{f.name: statistics.median(getattr(m, f.name) for m in self._collected) for f in fields(Metrics)})


class AlertTimer:
    """Turns on after bad posture has lasted alert_after_s, off after good posture has lasted clear_after_s.

    Both delays stop a single bad frame, or a single good one, from flipping the alert.
    Nobody in view counts as good, so walking away clears the alert.
    """

    def __init__(self, alert_after_s: float = 10.0, clear_after_s: float = 3.0):
        self.alert_after_s = alert_after_s
        self.clear_after_s = clear_after_s
        self.alerting = False
        self._bad_since: Optional[float] = None
        self._good_since: Optional[float] = None

    def update(self, bad: bool, t_s: float) -> bool:
        if bad:
            self._good_since = None
            if self._bad_since is None:
                self._bad_since = t_s
            if not self.alerting and t_s - self._bad_since >= self.alert_after_s:
                self.alerting = True
        else:
            self._bad_since = None
            if self._good_since is None:
                self._good_since = t_s
            if self.alerting and t_s - self._good_since >= self.clear_after_s:
                self.alerting = False
        return self.alerting


@dataclass(frozen=True)
class Reading:
    visible: bool                 # shoulders and ears were found this frame
    metrics: Optional[Metrics]    # smoothed
    issues: Tuple[str, ...]
    alerting: bool
    calibrated: bool
    calibration_progress: Optional[Tuple[int, int]]  # (collected, needed) while calibrating, else None


class PostureAnalyzer:
    def __init__(self, thresholds: Thresholds = Thresholds(), alert_after_s: float = 10.0,
                 clear_after_s: float = 3.0, calibration_samples: int = 30):
        self.thresholds = thresholds
        self.baseline: Optional[Metrics] = None
        self._smoother = Smoother()
        self._timer = AlertTimer(alert_after_s, clear_after_s)
        self._calibration_samples = calibration_samples
        self._calibrator: Optional[Calibrator] = None

    @property
    def calibrating(self) -> bool:
        return self._calibrator is not None

    def start_calibration(self):
        self._calibrator = Calibrator(self._calibration_samples)

    def clear_calibration(self):
        self._calibrator = None
        self.baseline = None

    def update(self, pose: Optional[Pose], frame_w: int, frame_h: int, t_s: float) -> Reading:
        raw = measure(pose, frame_w, frame_h) if pose is not None else None
        if raw is None:
            self._smoother.reset()
            self._timer.update(False, t_s)
            return Reading(False, None, (), self._timer.alerting, self.baseline is not None,
                           self._calibrator.progress if self._calibrator else None)

        smoothed = self._smoother.update(raw, t_s)
        progress = None
        if self._calibrator is not None:
            if self._calibrator.add(smoothed):
                self.baseline = self._calibrator.result()
                self._calibrator = None
            else:
                progress = self._calibrator.progress
        # No judging while calibrating: the user is being asked to sit well, not being graded.
        issues = () if self._calibrator is not None else find_issues(smoothed, self.baseline, self.thresholds)
        alerting = self._timer.update(bool(issues), t_s)
        return Reading(True, smoothed, issues, alerting, self.baseline is not None, progress)
