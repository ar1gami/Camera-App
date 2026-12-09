"""The ported filters against the original code, plus the fixes."""
import cv2
import numpy as np
import pytest

from camapp import filters as new
from camapp.geometry import (
    ClosingGestureDetector,
    paint_filter_in_polygon,
    portal_width,
    render_portal,
)
from tests import reference_filters as old
from tests.helpers import photo_like
from tests.reference_geometry import paint_filter_in_polygon as old_paint

SHAPES = [(120, 160), (97, 211), (300, 400), (31, 33), (64, 5)]

EXACT = [
    ("duotone", old.filtro_1),
    ("halftone_bw", old.filtro_2),
    ("chromatic", old.filtro_3),
    ("thermal", old.filtro_5),
    ("frosted", old.filtro_blanco),
    ("halftone_pink", old.filtro_rosa),
    ("grid", old.filtro_grid),
    ("sketch", old.filtro_sketch),
    ("emboss", old.filtro_emboss),
    ("negative", old.filtro_negative),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name, original", EXACT, ids=[n for n, _ in EXACT])
def test_filter_matches_the_original_exactly(name, original, shape):
    roi = photo_like(*shape)
    assert np.array_equal(getattr(new, name)(roi.copy()), original(roi.copy()))


@pytest.mark.parametrize("shape", [(120, 160), (97, 211), (31, 33), (200, 300)])
def test_pixelate_matches_the_original_when_it_works(shape):
    roi = photo_like(*shape)
    assert np.array_equal(new.pixelate(roi), old.filtro_pixelate(roi))


@pytest.mark.parametrize("shape", [(10, 200), (200, 10), (5, 5), (1, 40), (19, 19)])
def test_pixelate_no_longer_crashes_on_a_small_portal(shape):
    roi = photo_like(*shape)
    with pytest.raises(cv2.error):
        old.filtro_pixelate(roi)  # the original fails here
    out = new.pixelate(roi)
    assert out.shape == roi.shape and out.dtype == np.uint8


@pytest.mark.parametrize("shape", [(120, 160), (97, 211), (31, 33), (200, 250)])
def test_sepia_matches_the_original_apart_from_the_random_grain(monkeypatch, shape):
    roi = photo_like(*shape)
    monkeypatch.setattr(np.random, "randint", lambda low, high, size=None, dtype=int: np.zeros(size, dtype=np.uint8))
    monkeypatch.setattr(cv2, "randu", lambda arr, low, high: arr.__setitem__(slice(None), 0))
    difference = np.abs(new.sepia(roi).astype(int) - old.filtro_6(roi).astype(int))
    assert difference.max() <= 1  # float32 against float64 rounding


def test_sepia_grain_stays_within_the_original_range():
    roi = np.full((100, 100, 3), 100, dtype=np.uint8)
    flat = new.sepia(roi).astype(int)
    # The same picture twice differs only by grain, which is 0 to 24 per channel.
    again = new.sepia(roi).astype(int)
    assert np.abs(flat - again).max() <= 24
    assert np.abs(flat - again).mean() > 1  # and it really is random


@pytest.mark.parametrize("shape", [(120, 160), (97, 211), (200, 250)])
def test_cartoon_matches_the_original_below_the_half_size_threshold(shape):
    assert shape[0] * shape[1] <= 60000
    roi = photo_like(*shape)
    assert np.array_equal(new.cartoon(roi), old.filtro_cartoon(roi))


def test_cartoon_half_size_path_stays_close_to_the_original():
    roi = photo_like(480, 640)
    a, b = new.cartoon(roi).astype(int), old.filtro_cartoon(roi).astype(int)
    assert a.shape == b.shape
    assert np.abs(a - b).mean() < 12  # a visible blur difference is expected, a different picture is not


@pytest.mark.parametrize("name, func", new.FILTERS, ids=[n for n, _ in new.FILTERS])
@pytest.mark.parametrize("shape", [(2, 2), (1, 50), (50, 1), (30, 30), (240, 320)])
def test_every_filter_keeps_shape_and_type_and_does_not_change_its_input(name, func, shape):
    roi = photo_like(*shape)
    before = roi.copy()
    out = func(roi)
    assert out.shape == roi.shape and out.dtype == np.uint8
    assert np.array_equal(roi, before)


def test_there_are_fourteen_filters_in_the_original_order_with_unique_names():
    assert len(new.FILTERS) == 14 == len(old.FILTROS)
    assert [n for n, _ in new.FILTERS] == old.FILTER_NAMES
    assert len({n for n, _ in new.FILTERS}) == 14


class _FixedRng:
    def __init__(self, values):
        self.values = iter(values)

    def integers(self, low, high=None):
        return next(self.values)


def test_glitch_leaves_the_picture_alone_when_the_shift_is_zero(monkeypatch):
    # (height, y, shift) for each of the 10 bands. A shift of 0 blanked the band in the original.
    values = [10, 5, 0] * 10
    monkeypatch.setattr(new, "_rng", _FixedRng(values))
    roi = photo_like(100, 100) + 1
    assert np.array_equal(new.glitch(roi), roi)


def test_a_single_glitch_band_never_blanks_its_rows():
    # One band at a time (the original blanked it entirely when the shift was 0).
    for shift in (-29, -1, 1, 29):
        values = [10, 20, shift] + [5, 0, 0] * 9  # the other nine bands get shift 0 and are skipped
        new_rng = _FixedRng(values)
        old_rng = new._rng
        new._rng = new_rng
        try:
            out = new.glitch(np.full((100, 100, 3), 200, dtype=np.uint8))
        finally:
            new._rng = old_rng
        assert (out[20:30].reshape(10, -1).max(axis=1) == 200).all()
        assert (out[:20] == 200).all() and (out[30:] == 200).all()


def test_glitch_changes_the_picture_and_handles_tiny_ones():
    roi = photo_like(100, 100)
    assert any(not np.array_equal(new.glitch(roi), roi) for _ in range(20))
    for shape in [(3, 3), (4, 100), (100, 4)]:
        small = photo_like(*shape)
        assert new.glitch(small).shape == small.shape


# ---- geometry ----

POLYGONS = {
    "inside": [(60, 50), (200, 70), (210, 180), (50, 170)],
    "partly off the left and top": [(-40, -30), (120, 10), (110, 100), (-20, 90)],
    "partly off the right and bottom": [(250, 150), (400, 160), (390, 300), (240, 280)],
    "fully off screen": [(-300, -300), (-200, -300), (-200, -200), (-300, -200)],
    "thin sliver": [(50, 50), (51, 50), (51, 150), (50, 150)],
    "triangle": [(30, 30), (230, 40), (130, 200)],
}


@pytest.mark.parametrize("which", POLYGONS)
def test_paint_in_polygon_matches_the_original(which):
    polygon = np.array(POLYGONS[which], dtype=np.int32)
    frame = photo_like(240, 320)
    ours = paint_filter_in_polygon(frame.copy(), polygon, new.negative)
    theirs = old_paint(frame.copy(), polygon, old.filtro_negative)
    assert np.array_equal(ours, theirs)


def test_render_portal_draws_the_filter_and_a_white_outline():
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    out = render_portal(frame, (50, 50), (50, 150), (250, 50), (250, 150), new.negative)
    assert tuple(out[100, 150]) == (205, 205, 205)  # inside: 255 - 50
    assert tuple(out[10, 10]) == (50, 50, 50)  # outside: untouched
    assert tuple(out[50, 150]) == (255, 255, 255)  # the outline


def test_portal_width_is_the_mean_of_top_and_bottom_edges():
    assert portal_width((0, 0), (0, 10), (100, 0), (60, 10)) == pytest.approx(80.0)


def test_closing_gesture_fires_once_per_close_and_needs_to_open_again():
    detector = ClosingGestureDetector(close_ratio=0.16, open_ratio=0.30)
    width = 1000
    assert [detector.update(w, width) for w in (500, 300, 150)] == [False, False, True]
    assert detector.update(100, width) is False  # still closed, no repeat
    assert detector.update(200, width) is False  # between the two ratios, no re-arm
    assert detector.update(150, width) is False
    assert detector.update(350, width) is False  # opens past 0.30
    assert detector.update(150, width) is True  # and can fire again


def test_closing_gesture_validates_and_resets():
    with pytest.raises(ValueError):
        ClosingGestureDetector(close_ratio=0.3, open_ratio=0.2)
    detector = ClosingGestureDetector()
    assert detector.update(10, 1000) is True
    detector.reset()
    assert detector.update(10, 1000) is True
