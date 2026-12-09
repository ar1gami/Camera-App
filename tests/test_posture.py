import math

import pytest

from camapp.posture import (
    AlertTimer,
    Calibrator,
    Metrics,
    PostureAnalyzer,
    Smoother,
    Thresholds,
    find_issues,
    measure,
)
from tests.helpers import make_pose

W, H = 640, 480


def good():
    return measure(make_pose(), W, H)


# ---- measure ----

def test_a_level_upright_pose_has_zero_tilts_and_a_known_neck_ratio():
    m = good()
    assert m.shoulder_tilt == pytest.approx(0.0, abs=1e-9)
    assert m.head_tilt == pytest.approx(0.0, abs=1e-9)
    assert m.head_offset == pytest.approx(0.0, abs=1e-9)
    # shoulder width 0.30 * 640 = 192 px, neck (0.65 - 0.40) * 480 = 120 px
    assert m.neck_ratio == pytest.approx(120 / 192)
    assert m.size == pytest.approx(0.30)


def test_shoulder_tilt_is_the_angle_in_pixels_and_signed():
    # right shoulder 0.04 lower than the left: dy = 19.2 px over dx = 192 px
    m = measure(make_pose(shoulder_dy=0.04), W, H)
    assert m.shoulder_tilt == pytest.approx(math.degrees(math.atan2(19.2, 192)))
    assert measure(make_pose(shoulder_dy=-0.04), W, H).shoulder_tilt == pytest.approx(-m.shoulder_tilt)


def test_measurements_do_not_depend_on_which_side_the_model_calls_left():
    a = measure(make_pose(shoulder_dy=0.03, ear_dy=0.02, head_dx=0.03), W, H)
    b = measure(make_pose(shoulder_dy=0.03, ear_dy=0.02, head_dx=0.03, swap_labels=True), W, H)
    assert a == b


def test_head_offset_follows_the_sideways_shift():
    m = measure(make_pose(head_dx=0.03), W, H)
    assert m.head_offset == pytest.approx(0.03 * 640 / 192)


@pytest.mark.parametrize("visibility", [0.0, 0.3, 0.49])
def test_a_pose_that_is_not_clearly_visible_gives_nothing(visibility):
    assert measure(make_pose(visibility=visibility), W, H) is None


def test_degenerate_shoulders_give_nothing():
    assert measure(make_pose(shoulder_half=0.0), W, H) is None


# ---- issues ----

def test_good_posture_has_no_issues_with_or_without_a_baseline():
    assert find_issues(good(), None) == ()
    assert find_issues(good(), good()) == ()


def test_tilts_are_judged_against_level_when_there_is_no_baseline():
    assert find_issues(measure(make_pose(shoulder_dy=0.04), W, H), None) == ("uneven shoulders",)
    assert find_issues(measure(make_pose(ear_dy=0.04), W, H), None) == ("head tilted",)


def test_a_natural_tilt_in_the_baseline_is_not_flagged_later():
    tilted = measure(make_pose(shoulder_dy=0.04), W, H)
    assert find_issues(tilted, tilted) == ()
    assert find_issues(good(), tilted) == ("uneven shoulders",)  # and level now counts as the change


def test_slouching_is_a_loss_of_neck_height():
    slouch = measure(make_pose(ear_y=0.48), W, H)
    assert find_issues(slouch, good()) == ("head dropping",)
    assert find_issues(slouch, None) == ()  # needs a baseline to know


def test_leaning_in_is_wider_shoulders():
    close = measure(make_pose(shoulder_half=0.18), W, H)
    assert "leaning toward the screen" in find_issues(close, good())


def test_moving_away_is_not_flagged():
    far = measure(make_pose(shoulder_half=0.10, ear_half=0.04), W, H)
    assert find_issues(far, good()) == ()


def test_sideways_head_shift_is_flagged():
    assert find_issues(measure(make_pose(head_dx=0.12), W, H), good()) == ("head shifted sideways",)


def test_thresholds_are_respected_at_the_edges():
    base = good()
    just_under = measure(make_pose(shoulder_dy=0.0, ear_y=0.40 + 0.011), W, H)  # about a 2% neck loss
    assert find_issues(just_under, base) == ()
    strict = Thresholds(neck_drop=0.01)
    assert find_issues(just_under, base, strict) == ("head dropping",)


def test_several_issues_are_all_reported():
    bad = measure(make_pose(shoulder_dy=0.05, ear_y=0.48, shoulder_half=0.18), W, H)
    assert set(find_issues(bad, good())) >= {"uneven shoulders", "head dropping", "leaning toward the screen"}


# ---- smoothing, calibration, alert timing ----

def test_smoother_passes_the_first_reading_and_moves_toward_new_ones_by_elapsed_time():
    s = Smoother(tau_s=0.4)
    a = Metrics(0, 0, 1.0, 0, 0.3)
    b = Metrics(10, 0, 1.0, 0, 0.3)
    assert s.update(a, 0.0) == a
    after_short = s.update(b, 0.1).shoulder_tilt
    s2 = Smoother(tau_s=0.4)
    s2.update(a, 0.0)
    after_long = s2.update(b, 1.0).shoulder_tilt
    assert 0 < after_short < after_long < 10
    assert after_short == pytest.approx(10 * (1 - math.exp(-0.1 / 0.4)))


def test_smoother_restarts_after_a_long_gap_and_on_reset():
    s = Smoother(tau_s=0.4, max_gap_s=2.0)
    s.update(Metrics(0, 0, 1, 0, 0.3), 0.0)
    b = Metrics(10, 0, 1, 0, 0.3)
    assert s.update(b, 5.0) == b
    s.reset()
    c = Metrics(3, 0, 1, 0, 0.3)
    assert s.update(c, 5.1) == c


def test_calibrator_takes_the_median_so_one_bad_reading_does_not_matter():
    c = Calibrator(samples=5)
    values = [1.0, 1.0, 1.0, 1.0, 9.0]
    done = [c.add(Metrics(0, 0, v, 0, 0.3)) for v in values]
    assert done == [False] * 4 + [True]
    assert c.result().neck_ratio == 1.0
    assert c.progress == (5, 5)


def test_calibrator_validates_and_needs_readings():
    with pytest.raises(ValueError):
        Calibrator(0)
    with pytest.raises(ValueError):
        Calibrator(3).result()


def test_alert_waits_then_stays_on_until_posture_has_been_good_for_a_while():
    t = AlertTimer(alert_after_s=10, clear_after_s=3)
    assert t.update(True, 0) is False
    assert t.update(True, 9.9) is False
    assert t.update(True, 10.0) is True
    assert t.update(False, 11.0) is True   # one good moment does not clear it
    assert t.update(False, 13.9) is True
    assert t.update(False, 14.0) is False  # three good seconds do
    assert t.update(True, 14.1) is False   # and the bad clock starts over


def test_a_short_correction_resets_the_bad_clock():
    t = AlertTimer(alert_after_s=10, clear_after_s=3)
    t.update(True, 0)
    t.update(True, 8)
    t.update(False, 9)   # sat up for a second
    t.update(True, 10)
    assert t.update(True, 18) is False  # only 8 s of continuous bad since 10
    assert t.update(True, 20) is True


# ---- the analyzer ----

def run(analyzer, pose, start, seconds, fps=10):
    reading = None
    for i in range(int(seconds * fps)):
        reading = analyzer.update(pose, W, H, start + i / fps)
    return reading


def test_full_flow_calibrate_then_slouch_alert_then_recover():
    a = PostureAnalyzer(alert_after_s=5, clear_after_s=2, calibration_samples=10)
    r = run(a, make_pose(), 0, 1)
    assert not r.calibrated and r.issues == ()

    a.start_calibration()
    assert a.calibrating
    r = a.update(make_pose(), W, H, 1.0)
    assert r.calibration_progress == (1, 10) and r.issues == ()
    r = run(a, make_pose(), 1.1, 1.5)
    assert r.calibrated and not a.calibrating and r.calibration_progress is None

    r = run(a, make_pose(ear_y=0.50), 3, 3)       # slouching for 3 s
    assert r.issues == ("head dropping",) and not r.alerting
    r = run(a, make_pose(ear_y=0.50), 6, 4)       # and on to 7 s in total
    assert r.alerting
    r = run(a, make_pose(), 10, 3)                # sits up again
    assert r.issues == () and not r.alerting


def test_nobody_in_view_clears_the_alert_and_reports_not_visible():
    a = PostureAnalyzer(alert_after_s=2, clear_after_s=1, calibration_samples=5)
    a.start_calibration()
    run(a, make_pose(), 0, 1)
    run(a, make_pose(ear_y=0.55), 1, 3)
    assert a.update(make_pose(ear_y=0.55), W, H, 4.0).alerting
    r = run(a, None, 5, 2)
    assert not r.visible and r.metrics is None and not r.alerting


def test_a_partly_hidden_person_is_treated_as_not_visible():
    a = PostureAnalyzer()
    r = a.update(make_pose(visibility=0.2), W, H, 0.0)
    assert not r.visible


def test_calibration_waits_through_frames_with_nobody_there():
    a = PostureAnalyzer(calibration_samples=5)
    a.start_calibration()
    run(a, make_pose(), 0, 0.3)  # 3 samples
    r = a.update(None, W, H, 0.4)
    assert r.calibration_progress == (3, 5)
    r = run(a, make_pose(), 1, 0.3)
    assert r.calibrated


def test_clear_calibration_returns_to_judging_against_level_only():
    a = PostureAnalyzer(calibration_samples=3)
    a.start_calibration()
    run(a, make_pose(ear_y=0.5), 0, 0.5)
    assert a.baseline is not None
    a.clear_calibration()
    assert a.baseline is None
    r = run(a, make_pose(ear_y=0.55), 1, 1)
    assert r.issues == () and not r.calibrated
