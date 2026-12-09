import numpy as np
import pytest

from camapp.modes.filters_mode import FiltersMode, pick_hands, to_pixels
from camapp.types import HAND_POINTS, INDEX_TIP, THUMB_TIP, WRIST, Hand, Landmark
from tests.helpers import photo_like


def make_hand(wrist_x, index, thumb, label=""):
    pts = [Landmark(wrist_x, 0.9) for _ in range(HAND_POINTS)]
    pts[WRIST] = Landmark(wrist_x, 0.9)
    pts[INDEX_TIP] = Landmark(*index)
    pts[THUMB_TIP] = Landmark(*thumb)
    return Hand(tuple(pts), label)


class FakeTracker:
    def __init__(self, hands=()):
        self.hands = list(hands)
        self.closed = False
        self.calls = []

    def detect(self, frame, t_ms):
        self.calls.append(t_ms)
        return self.hands

    def close(self):
        self.closed = True


def wide_pair(swap=False):
    left = make_hand(0.2, (0.2, 0.3), (0.2, 0.7), "Right" if swap else "Left")
    right = make_hand(0.8, (0.8, 0.3), (0.8, 0.7), "Left" if swap else "Right")
    return [right, left]  # reported in the "wrong" order on purpose


def narrow_pair():
    left = make_hand(0.45, (0.45, 0.4), (0.45, 0.6))
    right = make_hand(0.55, (0.55, 0.4), (0.55, 0.6))
    return [left, right]


def test_pick_hands_orders_by_wrist_position_not_by_label():
    a, b = pick_hands(wide_pair(swap=False))
    assert a[WRIST].x < b[WRIST].x
    a2, b2 = pick_hands(wide_pair(swap=True))
    assert (a2[WRIST].x, b2[WRIST].x) == (a[WRIST].x, b[WRIST].x)


def test_pick_hands_needs_two():
    assert pick_hands([]) is None
    assert pick_hands([make_hand(0.5, (0.5, 0.5), (0.5, 0.5))]) is None


def test_to_pixels_clamps_to_the_frame():
    assert to_pixels(Landmark(-0.5, 2.0), 100, 50) == (0, 49)
    assert to_pixels(Landmark(1.0, 0.0), 100, 50) == (99, 0)


def test_no_hands_leaves_the_frame_untouched():
    frame = photo_like(120, 160)
    before = frame.copy()
    mode = FiltersMode(FakeTracker())
    out = mode.process(frame, 0)
    assert np.array_equal(out, before)
    assert "show both hands" in mode.status()


def test_two_hands_draw_a_filtered_portal():
    frame = photo_like(120, 160)
    before = frame.copy()
    mode = FiltersMode(FakeTracker(wide_pair()), filters=[("Negative", lambda r: 255 - r)])
    out = mode.process(frame, 5)
    # a point well inside the portal is inverted, one outside is unchanged
    assert np.array_equal(out[60, 80], 255 - before[60, 80])
    assert np.array_equal(out[60, 5], before[60, 5])
    assert mode.status() == "Negative"


def test_closing_the_portal_switches_filter_once_until_it_opens_again():
    tracker = FakeTracker(wide_pair())
    mode = FiltersMode(tracker)
    frame_size = (120, 160)
    mode.process(photo_like(*frame_size), 0)
    assert mode.index == 0
    tracker.hands = narrow_pair()
    for t in range(1, 4):
        mode.process(photo_like(*frame_size), t)
    assert mode.index == 1  # fired once, not three times
    tracker.hands = wide_pair()
    mode.process(photo_like(*frame_size), 5)
    tracker.hands = narrow_pair()
    mode.process(photo_like(*frame_size), 6)
    assert mode.index == 2


def test_keys_step_both_ways_and_wrap():
    mode = FiltersMode(FakeTracker(), filters=[("a", lambda r: r), ("b", lambda r: r), ("c", lambda r: r)])
    mode.on_key(ord("p"))
    assert mode.current[0] == "c"
    mode.on_key(ord("n"))
    mode.on_key(ord("n"))
    assert mode.current[0] == "b"
    mode.on_key(ord("x"))
    assert mode.current[0] == "b"


def test_every_filter_works_through_the_mode_on_a_tiny_frame():
    mode = FiltersMode(FakeTracker(wide_pair()))
    for _ in range(len(mode.filters)):
        out = mode.process(photo_like(40, 50), 0)
        assert out.shape == (40, 50, 3)
        mode.on_key(ord("n"))


def test_close_closes_the_tracker_and_empty_filters_are_rejected():
    tracker = FakeTracker()
    FiltersMode(tracker).close()
    assert tracker.closed
    with pytest.raises(ValueError):
        FiltersMode(tracker, filters=[])
