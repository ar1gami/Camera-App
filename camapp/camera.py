"""Frame sources: a webcam read on its own thread, and a video file for demos and tests."""
import sys
import threading
import time

import cv2


class FrameSource:
    ended = False
    timestamp_ms = None  # sources with their own clock (video files) set this per frame

    def read(self, timeout=1.0):
        """Return the next BGR frame, or None if none arrived in time."""
        raise NotImplementedError

    def close(self):
        pass


def _default_capture(index, width, height, fps):
    import cv2 as cv

    backend = cv.CAP_DSHOW if sys.platform.startswith("win") else cv.CAP_ANY
    cap = cv.VideoCapture(index, backend)
    cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))  # raw YUY2 is often stuck at low fps
    if width:
        cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv.CAP_PROP_FPS, fps)
    return cap


class WebcamSource(FrameSource):
    """Reads the camera on a background thread and always hands out the newest frame.

    With a plain loop the camera driver queues frames while the app is busy,
    so what is on screen lags behind. Here old frames are simply dropped.
    """

    def __init__(self, index=0, width=1280, height=720, fps=30, capture_factory=_default_capture):
        self._cap = capture_factory(index, width, height, fps)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(
                f"could not open camera {index}. Is another app using it, or is the index wrong? "
                "Try --camera 1."
            )
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._served = 0
        self._stop = False
        self._failures = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self._cap.read()
            with self._cond:
                if ok and frame is not None:
                    self._failures = 0
                    self._frame = frame
                    self._seq += 1
                    self._cond.notify_all()
                else:
                    self._failures += 1
            if not ok:
                time.sleep(0.01)  # transient failures happen, do not spin

    def read(self, timeout=1.0):
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != self._served or self._stop, timeout):
                return None
            if self._seq == self._served:
                return None
            self._served = self._seq
            return self._frame.copy()

    @property
    def failures(self):
        return self._failures

    def close(self):
        self._stop = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2)
        self._cap.release()


class VideoFileSource(FrameSource):
    """Plays a video file frame by frame, as fast as the app asks. Optionally loops."""

    def __init__(self, path, loop=False):
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video file {path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._loop = loop
        self._index = 0
        self.timestamp_ms = 0.0

    def read(self, timeout=1.0):
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            self.ended = True
            return None
        self.timestamp_ms = self._index * 1000.0 / self.fps
        self._index += 1
        return frame

    def close(self):
        self._cap.release()
