"""The hand portal mode: two hands frame a window that shows a filtered picture."""
import cv2

from ..filters import FILTERS
from ..geometry import ClosingGestureDetector, portal_width, render_portal
from ..types import INDEX_TIP, THUMB_TIP, WRIST
from .base import Mode


def pick_hands(hands):
    """Return (left_on_screen, right_on_screen) or None when two hands are not in view.

    The model's own left/right labels are not used, since they flip depending
    on mirroring. The hand whose wrist is further left in the picture is the
    first one. With more than two hands the first two reported are used.
    """
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    return (a, b) if a[WRIST].x <= b[WRIST].x else (b, a)


def to_pixels(landmark, width, height):
    x = min(max(landmark.x, 0.0), 1.0) * (width - 1)
    y = min(max(landmark.y, 0.0), 1.0) * (height - 1)
    return int(round(x)), int(round(y))


class FiltersMode(Mode):
    name = "Filters"
    help = "n / p: next / previous filter. Bring your index fingers and thumbs together to switch."

    def __init__(self, tracker, filters=FILTERS, detector=None):
        if not filters:
            raise ValueError("need at least one filter")
        self.tracker = tracker
        self.filters = list(filters)
        self.detector = detector or ClosingGestureDetector()
        self.index = 0
        self.portal_visible = False

    @property
    def current(self):
        return self.filters[self.index]

    def _step(self, delta):
        self.index = (self.index + delta) % len(self.filters)

    def process(self, frame, t_ms):
        h, w = frame.shape[:2]
        pair = pick_hands(self.tracker.detect(frame, t_ms))
        self.portal_visible = pair is not None
        if pair is None:
            return frame
        left, right = pair
        p1 = to_pixels(left[INDEX_TIP], w, h)
        p2 = to_pixels(left[THUMB_TIP], w, h)
        p3 = to_pixels(right[INDEX_TIP], w, h)
        p4 = to_pixels(right[THUMB_TIP], w, h)
        if self.detector.update(portal_width(p1, p2, p3, p4), w):
            self._step(1)
        render_portal(frame, p1, p2, p3, p4, self.current[1])
        return frame

    def status(self):
        name = self.current[0]
        if self.portal_visible:
            return name
        return f"{name} (show both hands to open the portal)"

    def on_key(self, key):
        if key in (ord("n"), ord("N")):
            self._step(1)
        elif key in (ord("p"), ord("P")):
            self._step(-1)

    def close(self):
        close = getattr(self.tracker, "close", None)
        if close:
            close()
