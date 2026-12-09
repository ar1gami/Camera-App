import threading
import time

import cv2
import numpy as np
import pytest

from camapp.app import run
from camapp.camera import VideoFileSource, WebcamSource
from camapp.modes.base import LazyMode, Mode
from camapp.recorder import Recorder
from tests.helpers import photo_like


def make_video(path, n=12, size=(96, 64), fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for i in range(n):
        f = np.full((size[1], size[0], 3), (i * 5) % 250, np.uint8)
        w.write(f)
    w.release()
    return path


class FakeDisplay:
    def __init__(self, keys=(), close_after=None):
        self.keys = list(keys)
        self.frames = []
        self.close_after = close_after

    def show(self, frame):
        self.frames.append(frame.copy())

    def poll_key(self):
        return self.keys.pop(0) if self.keys else -1

    def closed(self):
        return self.close_after is not None and len(self.frames) >= self.close_after

    def close(self):
        pass


class Probe(Mode):
    def __init__(self, name="Probe", fail_on=None):
        self.name = name
        self.fail_on = fail_on
        self.times, self.keys, self.closed = [], [], False

    def process(self, frame, t_ms):
        self.times.append(t_ms)
        if self.fail_on is not None and len(self.times) == self.fail_on:
            raise ValueError("boom")
        return frame

    def on_key(self, key):
        self.keys.append(key)

    def close(self):
        self.closed = True


# ---- sources ----

def test_video_source_reads_all_frames_then_ends_with_its_own_clock(tmp_path):
    src = VideoFileSource(make_video(tmp_path / "a.mp4", n=5, fps=10))
    ts = []
    while True:
        f = src.read()
        if f is None:
            break
        ts.append(src.timestamp_ms)
    assert len(ts) == 5 and src.ended
    assert ts == pytest.approx([0, 100, 200, 300, 400])
    src.close()


def test_video_source_loop_and_bad_path(tmp_path):
    src = VideoFileSource(make_video(tmp_path / "a.mp4", n=3), loop=True)
    assert all(src.read() is not None for _ in range(8)) and not src.ended
    src.close()
    with pytest.raises(RuntimeError):
        VideoFileSource(tmp_path / "missing.mp4")


class FakeCap:
    def __init__(self, frames, opened=True, fail_every=None):
        self.frames, self.opened, self.i, self.released = frames, opened, 0, False
        self.fail_every = fail_every
        self.lock = threading.Lock()

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(0.002)
        with self.lock:
            self.i += 1
            if self.fail_every and self.i % self.fail_every == 0:
                return False, None
            return True, np.full((8, 8, 3), self.i % 250, np.uint8)

    def release(self):
        self.released = True


def test_webcam_gives_newest_frames_and_never_the_same_one_twice():
    cap = FakeCap(None)
    src = WebcamSource(capture_factory=lambda *a: cap)
    seen = []
    for _ in range(10):
        f = src.read(timeout=1)
        assert f is not None
        seen.append(int(f[0, 0, 0]))
    assert len(set(seen)) == len(seen)
    src.close()
    assert cap.released


def test_webcam_skips_transient_failures_and_times_out_when_nothing_comes():
    src = WebcamSource(capture_factory=lambda *a: FakeCap(None, fail_every=2))
    assert all(src.read(timeout=1) is not None for _ in range(5))
    src.close()
    dead = FakeCap(None, fail_every=1)
    src = WebcamSource(capture_factory=lambda *a: dead)
    assert src.read(timeout=0.05) is None
    assert src.failures > 0
    src.close()


def test_webcam_that_cannot_open_gives_a_helpful_error():
    cap = FakeCap(None, opened=False)
    with pytest.raises(RuntimeError, match="--camera"):
        WebcamSource(capture_factory=lambda *a: cap)
    assert cap.released


# ---- recorder ----

def test_recorder_writes_a_playable_file_and_resizes_odd_frames(tmp_path):
    rec = Recorder(tmp_path / "out", fps=10)
    assert not rec.recording
    rec.write(photo_like(64, 96))  # ignored, not recording
    path = rec.start(photo_like(64, 96))
    for i in range(6):
        rec.write(photo_like(64, 96, i))
    rec.write(photo_like(30, 40))  # wrong size gets resized
    assert rec.stop() == path and not rec.recording
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 7 and (int(cap.get(3)), int(cap.get(4))) == (96, 64)


def test_two_recordings_and_photos_never_overwrite_each_other(tmp_path):
    rec = Recorder(tmp_path, fps=10)
    a = rec.start(photo_like(32, 32)); rec.stop()
    b = rec.start(photo_like(32, 32)); rec.stop()
    assert a != b
    p1, p2 = rec.screenshot(photo_like(20, 20)), rec.screenshot(photo_like(20, 20))
    assert p1 != p2 and cv2.imread(str(p1)).shape == (20, 20, 3)


# ---- loop ----

def test_loop_runs_a_video_through_the_mode_with_the_sources_clock(tmp_path):
    mode = Probe()
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=6, fps=10))
    disp = FakeDisplay()
    s = run(src, [mode], disp)
    assert s.frames == 6 and s.stopped_because == "end of video"
    assert mode.times == pytest.approx([0, 100, 200, 300, 400, 500])
    assert len(disp.frames) == 6 and mode.closed


def test_mirror_flips_what_the_mode_sees(tmp_path):
    seen = []

    class Grab(Probe):
        def process(self, frame, t_ms):
            seen.append(frame.copy())
            return frame

    path = tmp_path / "m.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 32))
    f = np.zeros((32, 64, 3), np.uint8)
    f[:, :8] = 255  # white strip on the left
    for _ in range(2):
        w.write(f)
    w.release()
    run(VideoFileSource(path), [Grab()], FakeDisplay(), mirror=True)
    assert seen[0][:, -8:].mean() > 200 and seen[0][:, :8].mean() < 50
    seen.clear()
    run(VideoFileSource(path), [Grab()], FakeDisplay(), mirror=False)
    assert seen[0][:, :8].mean() > 200


def test_keys_quit_switch_modes_and_pass_through(tmp_path):
    a, b = Probe("A"), Probe("B")
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=30), loop=True)
    keys = [-1, 9, -1, ord("x"), ord("1"), ord("2"), ord("9"), ord("h"), ord("q")]
    s = run(src, [a, b], FakeDisplay(keys))
    assert s.stopped_because == "quit"
    # TAB went to B, so x reached B. 1 then 2 switched A then B, and 9 is not a mode so it reached B.
    assert b.keys == [ord("x"), ord("9")] and a.keys == []
    assert len(a.times) >= 2 and len(b.times) >= 2
    assert a.closed and b.closed


def test_window_close_and_frame_limit_stop_the_loop(tmp_path):
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=30), loop=True)
    assert run(src, [Probe()], FakeDisplay(close_after=3)).stopped_because == "window closed"
    assert run(src, [Probe()], FakeDisplay(), max_frames=4).frames == 4


def test_a_failing_mode_shows_the_error_and_keeps_running(tmp_path):
    mode = Probe(fail_on=2)
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=5))
    disp = FakeDisplay()
    s = run(src, [mode], disp)
    assert s.frames == 5 and len(s.errors) == 1 and "boom" in s.errors[0]


def test_dead_camera_ends_the_loop_instead_of_hanging():
    class Dead:
        ended = False
        timestamp_ms = None
        def read(self, timeout=1.0):
            return None
        def close(self):
            pass

    s = run(Dead(), [Probe()], FakeDisplay(), max_missed=5)
    assert s.stopped_because == "camera stopped delivering frames"


def test_recording_and_clean_photo_from_the_loop(tmp_path):
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=40), loop=True)
    rec = Recorder(tmp_path / "rec", fps=10)
    keys = [-1, ord("r")] + [-1] * 5 + [ord("s")] + [-1] * 3 + [ord("r"), -1, ord("q")]
    s = run(src, [Probe()], FakeDisplay(keys), recorder=rec)
    assert s.stopped_because == "quit" and not rec.recording
    videos = list((tmp_path / "rec").glob("*.mp4"))
    photos = list((tmp_path / "rec").glob("*.png"))
    assert len(videos) == 1 and len(photos) == 1
    assert rec.frames >= 8
    # the saved photo has no HUD text: it is a flat grey image like the source frame
    img = cv2.imread(str(photos[0]))
    assert img.std() < 20


def test_recording_stops_when_the_app_exits(tmp_path):
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=10))
    rec = Recorder(tmp_path / "rec", fps=10)
    run(src, [Probe()], FakeDisplay([ord("r")]), recorder=rec)
    assert not rec.recording
    assert len(list((tmp_path / "rec").glob("*.mp4"))) == 1


def test_run_validates_and_lazy_mode_reports_errors_on_screen(tmp_path):
    with pytest.raises(ValueError):
        run(None, [], FakeDisplay())

    def broken():
        raise RuntimeError("no model")

    lazy = LazyMode("Posture", broken)
    src = VideoFileSource(make_video(tmp_path / "v.mp4", n=3))
    s = run(src, [lazy], FakeDisplay())
    assert s.frames == 3 and "no model" in lazy.status()
