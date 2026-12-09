"""Saving video and screenshots."""
import time
from pathlib import Path

import cv2


def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def _unique(folder, stem, suffix):
    path = folder / f"{stem}{suffix}"
    n = 1
    while path.exists():
        n += 1
        path = folder / f"{stem}-{n}{suffix}"
    return path


class Recorder:
    """Writes mp4 files into a folder. The size is fixed by the first frame, later frames are resized to match."""

    def __init__(self, folder="recordings", fps=30.0, fourcc="mp4v", writer_factory=cv2.VideoWriter):
        self.folder = Path(folder)
        self.fps = fps
        self.fourcc = fourcc
        self._factory = writer_factory
        self._writer = None
        self._size = None
        self.path = None
        self.frames = 0

    @property
    def recording(self):
        return self._writer is not None

    def start(self, first_frame):
        if self._writer is not None:
            return self.path
        self.folder.mkdir(parents=True, exist_ok=True)
        h, w = first_frame.shape[:2]
        path = _unique(self.folder, f"video-{_stamp()}", ".mp4")
        writer = self._factory(str(path), cv2.VideoWriter_fourcc(*self.fourcc), float(self.fps), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"could not start recording to {path}")
        self._writer, self._size, self.path, self.frames = writer, (w, h), path, 0
        return path

    def write(self, frame):
        if self._writer is None:
            return
        h, w = frame.shape[:2]
        if (w, h) != self._size:
            frame = cv2.resize(frame, self._size)
        self._writer.write(frame)
        self.frames += 1

    def stop(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.path

    def screenshot(self, frame):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = _unique(self.folder, f"photo-{_stamp()}", ".png")
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"could not save {path}")
        return path
