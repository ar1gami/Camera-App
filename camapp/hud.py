"""On screen text. Drawn after recording, so videos stay clean."""
import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(frame, text, origin, scale=0.55, colour=(255, 255, 255)):
    """Text on a dark box so it stays readable on any picture."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = origin
    h, w = frame.shape[:2]
    x2, y2 = min(x + tw + 8, w), min(y + th + base + 6, h)
    if x < w and y < h:
        roi = frame[y:y2, x:x2]
        roi[:] = (roi * 0.4).astype(roi.dtype)
    cv2.putText(frame, text, (x + 4, y + th + 2), FONT, scale, colour, 1, cv2.LINE_AA)
    return y + th + base + 8


def draw_hud(frame, mode_name, status, fps, timings, recording, error, help_lines=None, show_timings=True):
    y = 6
    y = put_text(frame, f"{mode_name}   {fps:.0f} fps" + ("   REC" if recording else ""), (6, y),
                 colour=(80, 80, 255) if recording else (255, 255, 255))
    if status:
        y = put_text(frame, status, (6, y))
    if show_timings and timings:
        y = put_text(frame, "  ".join(f"{k} {v:.1f}ms" for k, v in timings.items()), (6, y), scale=0.45,
                     colour=(200, 200, 200))
    if error:
        y = put_text(frame, f"error: {error}", (6, y), colour=(60, 60, 255))
    for line in help_lines or []:
        y = put_text(frame, line, (6, y), scale=0.5, colour=(180, 255, 180))
    return frame
