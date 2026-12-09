"""The main loop: read a frame, let the active mode draw on it, record, show, handle keys."""
import time
import traceback
from dataclasses import dataclass, field

import cv2

from .hud import draw_hud

KEY_QUIT = (ord("q"), ord("Q"), 27)
KEY_TAB = 9


class CvDisplay:
    """An OpenCV window."""

    def __init__(self, title="Camera"):
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        self._shown = False

    def show(self, frame):
        cv2.imshow(self.title, frame)
        self._shown = True

    def poll_key(self):
        key = cv2.waitKey(1)
        return -1 if key == -1 else key & 0xFF

    def closed(self):
        # Clicking the window's X button does not raise anything, the window just stops being visible.
        return self._shown and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1

    def close(self):
        cv2.destroyAllWindows()


@dataclass
class Summary:
    frames: int = 0
    seconds: float = 0.0
    stopped_because: str = ""
    errors: list = field(default_factory=list)

    @property
    def fps(self):
        return self.frames / self.seconds if self.seconds > 0 else 0.0


class _Meter:
    """Smoothed fps and per stage times in milliseconds."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self.times = {}

    def tick(self, dt):
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0 else self.fps + self.alpha * (inst - self.fps)

    def add(self, name, seconds):
        ms = seconds * 1000
        old = self.times.get(name)
        self.times[name] = ms if old is None else old + self.alpha * (ms - old)


def run(source, modes, display, recorder=None, mirror=True, start_mode=0, max_frames=None,
        max_missed=60, clock=time.perf_counter, show_timings=True):
    """Run until the user quits, the source ends, or max_frames is reached. Returns a Summary."""
    if not modes:
        raise ValueError("need at least one mode")
    active = start_mode % len(modes)
    show_help = False
    photo_pending = False
    last_error = None
    meter = _Meter()
    summary = Summary()
    missed = 0
    t0 = clock()
    last = t0
    saved_note, saved_until = "", 0.0

    try:
        while True:
            if max_frames is not None and summary.frames >= max_frames:
                summary.stopped_because = "frame limit"
                break
            if display.closed():
                summary.stopped_because = "window closed"
                break

            s = clock()
            frame = source.read()
            meter.add("read", clock() - s)
            if frame is None:
                if source.ended:
                    summary.stopped_because = "end of video"
                    break
                missed += 1
                if missed >= max_missed:
                    summary.stopped_because = "camera stopped delivering frames"
                    break
                if display.poll_key() in KEY_QUIT:
                    summary.stopped_because = "quit"
                    break
                continue
            missed = 0
            if mirror:
                frame = cv2.flip(frame, 1)

            now = clock()
            t_ms = source.timestamp_ms if source.timestamp_ms is not None else (now - t0) * 1000.0
            mode = modes[active]
            s = clock()
            try:
                frame = mode.process(frame, t_ms)
                last_error = None
            except Exception as exc:  # a broken mode must not close the camera
                last_error = f"{type(exc).__name__}: {exc}"
                summary.errors.append(traceback.format_exc())
            meter.add("mode", clock() - s)

            if recorder is not None and recorder.recording:
                s = clock()
                recorder.write(frame)
                meter.add("rec", clock() - s)

            note = saved_note if now < saved_until else ""
            lines = []
            if show_help:
                lines = ["q/Esc quit   Tab or 1-9 switch mode   r record   s photo   h help"]
                lines += [f"{i + 1}: {m.name}" for i, m in enumerate(modes)]
                if mode.help:
                    lines.append(mode.help)
            status = mode.status()
            if note:
                status = f"{status}   {note}" if status else note
            if photo_pending and recorder is not None:
                photo_pending = False
                try:
                    path = recorder.screenshot(frame)  # before the HUD is drawn, so the photo is clean
                    saved_note, saved_until = f"saved {path.name}", clock() + 3
                except Exception as exc:
                    saved_note, saved_until = f"photo failed: {exc}", clock() + 4
                status = f"{status}   {saved_note}" if status else saved_note
            draw_hud(frame, mode.name, status, meter.fps, meter.times,
                     recorder is not None and recorder.recording, last_error, lines, show_timings)

            s = clock()
            display.show(frame)
            key = display.poll_key()
            meter.add("show", clock() - s)

            summary.frames += 1
            tick = clock()
            meter.tick(tick - last)
            last = tick

            if key == -1:
                continue
            if key in KEY_QUIT:
                summary.stopped_because = "quit"
                break
            if key == KEY_TAB:
                active = (active + 1) % len(modes)
            elif ord("1") <= key <= ord("9") and key - ord("1") < len(modes):
                active = key - ord("1")
            elif key in (ord("h"), ord("H")):
                show_help = not show_help
            elif key in (ord("r"), ord("R")) and recorder is not None:
                if recorder.recording:
                    path = recorder.stop()
                    saved_note, saved_until = f"saved {path.name}", clock() + 3
                else:
                    try:
                        recorder.start(frame)
                    except Exception as exc:
                        saved_note, saved_until = f"recording failed: {exc}", clock() + 4
            elif key in (ord("s"), ord("S")) and recorder is not None:
                photo_pending = True
            else:
                mode.on_key(key)
    finally:
        if recorder is not None:
            recorder.stop()
        for m in modes:
            try:
                m.close()
            except Exception:
                pass
        summary.seconds = clock() - t0
    return summary
