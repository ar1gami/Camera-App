"""Time the original filters (tests/reference_*.py) against the ported ones.

    python scripts/benchmark_filters.py

For each filter it times the whole step the app does per frame: apply the
filter to a portal-shaped region of a 1280x720 frame and blend it in. The
portal sizes are a small one (hands close together) and a large one (hands
wide apart). Numbers depend on the machine, so compare the two columns only.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from camapp import filters as new  # noqa: E402
from camapp.geometry import paint_filter_in_polygon  # noqa: E402
from tests import reference_filters as old  # noqa: E402
from tests.helpers import photo_like  # noqa: E402
from tests.reference_geometry import paint_filter_in_polygon as old_paint  # noqa: E402

FRAME = photo_like(720, 1280)
PORTALS = {
    "small portal (about 300x200)": np.array([(500, 250), (800, 260), (790, 450), (510, 440)], dtype=np.int32),
    "large portal (about 1000x600)": np.array([(100, 60), (1100, 70), (1090, 660), (110, 650)], dtype=np.int32),
}


def per_frame_ms(paint, polygon, func, repeats):
    frame = FRAME.copy()
    paint(frame, polygon, func)
    start = time.perf_counter()
    for _ in range(repeats):
        paint(frame, polygon, func)
    return (time.perf_counter() - start) / repeats * 1000


def main():
    for label, polygon in PORTALS.items():
        print(label)
        print(f"  {'filter':22s} {'original':>10s} {'ported':>10s}")
        total_old = total_new = 0.0
        for (name, new_func), old_func in zip(new.FILTERS, old.FILTROS):
            a = per_frame_ms(old_paint, polygon, old_func, 15)
            b = per_frame_ms(paint_filter_in_polygon, polygon, new_func, 15)
            total_old += a
            total_new += b
            print(f"  {name:22s} {a:8.2f} ms {b:8.2f} ms")
        print(f"  {'mean over the 14':22s} {total_old / 14:8.2f} ms {total_new / 14:8.2f} ms\n")


if __name__ == "__main__":
    main()
