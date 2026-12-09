"""The 14 portal filters.

These come from the Filters project by mishu006 (MIT licence, see NOTICE.md),
as extended in the ar1gami fork. The looks are the same. What changed:

- The slow ones are faster. Halftone, duotone and sepia no longer build a full
  coordinate grid or float arrays on every frame, and the cartoon filter runs
  its bilateral blur at half size on large regions. tests/test_filters.py checks
  each against the original code, and scripts/benchmark_filters.py times both.
- Two crashes and one flicker are fixed. Pixelate failed with a zero size error
  when the portal was under 20 pixels wide or tall, and glitch blacked out a
  whole band when the random shift came out as 0.
"""
import cv2
import numpy as np

_rng = np.random.default_rng()


def _gray(roi):
    return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)


# ---- duotone -----------------------------------------------------------

def _duotone_table():
    table = np.empty((256, 3), dtype=np.uint8)
    levels = np.arange(256)
    table[levels < 60] = (15, 8, 10)
    table[(levels >= 60) & (levels < 130)] = (118, 30, 214)
    table[(levels >= 130) & (levels < 195)] = (35, 140, 235)
    table[levels >= 195] = (235, 240, 240)
    return table


_DUOTONE = _duotone_table()


def duotone(roi):
    return _DUOTONE[_gray(roi)]


# ---- halftone dots -----------------------------------------------------

def _dot_thresholds(cell, radius_divisor):
    """For each position in one dot cell, how many gray levels get a dot there.

    A pixel gets a dot when its distance from the cell centre is below the dot
    radius, and the radius shrinks as the pixel gets brighter. So at each cell
    position the dots are exactly the gray levels below some threshold. It is
    worked out here with the same arithmetic as the original code, so the
    result is identical, and per frame only a comparison is left.
    """
    offsets = np.arange(cell) - cell / 2
    distance = np.sqrt(offsets[:, None] ** 2 + offsets[None, :] ** 2)
    radius = (1 - np.arange(256) / 255.0) * (cell / radius_divisor)
    return (radius[None, None, :] > distance[:, :, None]).sum(axis=2).astype(np.uint8)


_THRESHOLDS = {(6, 1.4): _dot_thresholds(6, 1.4), (5, 1.3): _dot_thresholds(5, 1.3)}


def _halftone(roi, cell, radius_divisor, background, dot):
    gray = _gray(roi)
    h, w = gray.shape
    thresholds = np.tile(_THRESHOLDS[(cell, radius_divisor)], (h // cell + 1, w // cell + 1))[:h, :w]
    dots = cv2.compare(thresholds, gray, cv2.CMP_GT)  # 255 where a dot goes
    out = np.empty_like(roi)
    out[:] = background
    cv2.copyTo(np.full_like(roi, dot), dots, out)
    return out


def halftone_bw(roi):
    return _halftone(roi, 6, 1.4, 245, (15, 15, 15))


def halftone_pink(roi):
    return _halftone(roi, 5, 1.3, (215, 190, 245), (55, 20, 130))


# ---- the rest ------------------------------------------------------------

def chromatic(roi):
    shift = 6
    b, g, r = cv2.split(roi)
    out = cv2.merge([np.roll(b, shift, axis=1), g, np.roll(r, -shift, axis=1)])
    out[::3, :, :] = (out[::3, :, :] * 0.72).astype(np.uint8)
    return out


def thermal(roi):
    return cv2.applyColorMap(_gray(roi), cv2.COLORMAP_JET)


_SEPIA = np.array(
    [[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]]
)


def sepia(roi):
    h, w = roi.shape[:2]
    toned = cv2.transform(roi, _SEPIA)
    toned = np.clip(toned, 0, 255).astype(np.uint8)
    # Distance from the centre without building two full coordinate grids.
    cy, cx = h / 2, w / 2
    dist = np.sqrt(((np.arange(h) - cy) ** 2)[:, None] + ((np.arange(w) - cx) ** 2)[None, :])
    max_dist = np.sqrt(cx ** 2 + cy ** 2) or 1.0
    vignette = np.clip(1 - 0.5 * (dist / max_dist), 0, 1).astype(np.float32)[..., None]
    out = (toned * vignette).astype(np.uint8)
    grain = np.empty_like(out)
    cv2.randu(grain, 0, 25)
    return cv2.add(out, grain)


def frosted(roi):
    blurred = cv2.GaussianBlur(roi, (35, 35), 0)
    return cv2.addWeighted(blurred, 0.55, np.full_like(roi, 255), 0.45, 0)


def grid(roi):
    out = roi.copy()
    h, w = out.shape[:2]
    step = 22
    overlay = out.copy()
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), (235, 235, 235), 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), (235, 235, 235), 1)
    return cv2.addWeighted(overlay, 0.75, out, 0.25, 0)


def sketch(roi):
    gray = _gray(roi)
    blurred = cv2.GaussianBlur(cv2.bitwise_not(gray), (21, 21), 0)
    return cv2.cvtColor(cv2.divide(gray, cv2.bitwise_not(blurred), scale=256.0), cv2.COLOR_GRAY2BGR)


def glitch(roi):
    out = roi.copy()
    h, w = out.shape[:2]
    for _ in range(10):
        height = int(_rng.integers(5, 30))
        if h <= height:
            continue
        y = int(_rng.integers(0, h - height + 1))
        shift = int(_rng.integers(-30, 30))
        if shift == 0:  # the original blanked the whole band here
            continue
        shift = max(-(w - 1), min(w - 1, shift))
        block = np.roll(out[y:y + height], shift, axis=1)
        if shift > 0:
            block[:, :shift] = 0
        else:
            block[:, shift:] = 0
        out[y:y + height] = block
    return out


_CARTOON_HALF_SIZE_ABOVE = 60000  # pixels. Larger regions get the blur at half size.


def cartoon(roi):
    gray = cv2.medianBlur(_gray(roi), 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    h, w = roi.shape[:2]
    if h * w > _CARTOON_HALF_SIZE_ABOVE and h >= 4 and w >= 4:
        small = cv2.resize(roi, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small = cv2.bilateralFilter(small, 5, 300, 300)
        color = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        color = cv2.bilateralFilter(roi, 9, 300, 300)
    return cv2.bitwise_and(color, color, mask=edges)


_EMBOSS = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)


def emboss(roi):
    out = cv2.filter2D(roi, -1, _EMBOSS)
    return np.clip(cv2.addWeighted(out, 0.5, roi, 0.5, 128), 0, 255).astype(np.uint8)


def negative(roi):
    return cv2.bitwise_not(roi)


def pixelate(roi):
    h, w = roi.shape[:2]
    factor = 20
    small = cv2.resize(roi, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


# Same order as the original project, so the cycle feels the same.
FILTERS = [
    ("Grid", grid),
    ("Duotone", duotone),
    ("Halftone B&W", halftone_bw),
    ("Chromatic Aberration", chromatic),
    ("Thermal", thermal),
    ("Sepia Vintage", sepia),
    ("Frosted Glass", frosted),
    ("Pink Halftone", halftone_pink),
    ("Sketch", sketch),
    ("Glitch", glitch),
    ("Cartoon", cartoon),
    ("Emboss", emboss),
    ("Negative", negative),
    ("Pixelate", pixelate),
]
