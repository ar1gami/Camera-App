import numpy as np

from camapp.modes.posture_mode import RED, PostureMode
from camapp.posture import PostureAnalyzer
from tests.helpers import make_pose, photo_like


class FakeTracker:
    def __init__(self, pose=None):
        self.pose = pose
        self.closed = False

    def detect(self, frame, t_ms):
        return self.pose

    def close(self):
        self.closed = True


def frame():
    return photo_like(120, 160)


def test_no_person_leaves_frame_alone_and_says_so():
    mode = PostureMode(FakeTracker(None))
    f = frame()
    before = f.copy()
    assert np.array_equal(mode.process(f, 0), before)
    assert "in view" in mode.status()


def test_a_person_gets_lines_drawn():
    mode = PostureMode(FakeTracker(make_pose()))
    f = frame()
    before = f.copy()
    mode.process(f, 0)
    assert not np.array_equal(f, before)
    assert "press c" in mode.status()


def test_calibration_key_then_good_status():
    mode = PostureMode(FakeTracker(make_pose()), PostureAnalyzer(calibration_samples=3))
    mode.on_key(ord("c"))
    mode.process(frame(), 0)
    assert "calibrating 1/3" in mode.status()
    mode.process(frame(), 100)
    mode.process(frame(), 200)
    mode.process(frame(), 300)
    assert mode.status() == "Posture: good"
    mode.on_key(ord("x"))
    mode.process(frame(), 400)
    assert "press c" in mode.status()


def test_sustained_slouch_adds_a_red_border():
    analyzer = PostureAnalyzer(alert_after_s=1, calibration_samples=2)
    tracker = FakeTracker(make_pose())
    mode = PostureMode(tracker, analyzer)
    mode.on_key(ord("c"))
    for t in range(0, 500, 100):
        mode.process(frame(), t)
    tracker.pose = make_pose(ear_y=0.52)
    f = None
    for t in range(500, 3000, 100):
        f = mode.process(frame(), t)
    assert mode.reading.alerting
    assert tuple(f[0, 0]) == RED
    assert "head dropping" in mode.status() and "sit up" in mode.status()


def test_close_closes_tracker():
    t = FakeTracker()
    PostureMode(t).close()
    assert t.closed
