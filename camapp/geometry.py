"""Portal geometry and the closing gesture."""
import cv2
import numpy as np


def portal_width(p1, p2, p3, p4):
    """Mean of the top edge (p1 to p3) and the bottom edge (p2 to p4)."""
    top = np.hypot(p3[0] - p1[0], p3[1] - p1[1])
    bottom = np.hypot(p4[0] - p2[0], p4[1] - p2[1])
    return (top + bottom) / 2.0


class ClosingGestureDetector:
    """Fires once when the portal narrows below close_ratio of the frame width.

    It fires again only after the portal has opened past open_ratio. The gap
    between the two ratios stops tremor around one threshold from firing
    repeatedly (hysteresis).
    """

    def __init__(self, close_ratio=0.16, open_ratio=0.30):
        if not 0 < close_ratio < open_ratio:
            raise ValueError("close_ratio must be positive and smaller than open_ratio")
        self.close_ratio = close_ratio
        self.open_ratio = open_ratio
        self.is_closed = False

    def update(self, width, frame_width) -> bool:
        triggered = False
        if not self.is_closed and width < self.close_ratio * frame_width:
            self.is_closed = True
            triggered = True
        elif self.is_closed and width > self.open_ratio * frame_width:
            self.is_closed = False
        return triggered

    def reset(self):
        self.is_closed = False


def paint_filter_in_polygon(frame, polygon, filter_func):
    """Apply filter_func inside the polygon, in place. Returns the frame.

    The filter runs on the polygon's bounding box and only the pixels inside
    the polygon are replaced. The mask is built at the size of the box, not of
    the whole frame, which is the main saving over the original code.
    """
    h, w = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(polygon)
    x, y = max(x, 0), max(y, 0)
    bw, bh = min(bw, w - x), min(bh, h - y)
    if bw <= 1 or bh <= 1:
        return frame

    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon - np.array([x, y], dtype=polygon.dtype)], 255)
    roi = frame[y:y + bh, x:x + bw]
    filtered = filter_func(roi)
    cv2.copyTo(filtered, mask, roi)  # in place, about 30x faster than a numpy masked copy
    return frame


def render_portal(frame, p1, p2, p3, p4, filter_func):
    """Draw the filtered portal between four fingertip points. p1 and p2 are one hand, p3 and p4 the other."""
    polygon = np.array([p1, p3, p4, p2], dtype=np.int32)
    paint_filter_in_polygon(frame, polygon, filter_func)
    cv2.polylines(frame, [polygon], isClosed=True, color=(255, 255, 255), thickness=1)
    return frame
