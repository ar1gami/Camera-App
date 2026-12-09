import cv2
import numpy as np
import pytest

from camapp.cli import build_modes, main, make_parser
from tests.test_app_io import FakeDisplay, make_video
from tests.test_filters_mode import FakeTracker, narrow_pair, wide_pair
from tests.helpers import make_pose


def test_defaults_and_mode_selection():
    a = make_parser().parse_args([])
    assert (a.camera, a.mode, a.track_width, a.out) == (0, "filters", 480, "recordings")
    modes, start = build_modes(make_parser().parse_args(["--mode", "posture"]))
    assert [m.name for m in modes] == ["Filters", "Posture"] and start == 1


def test_bad_arguments_are_rejected():
    with pytest.raises(SystemExit):
        make_parser().parse_args(["--mode", "nope"])


def test_whole_app_on_a_video_with_fake_trackers(tmp_path, capsys):
    video = make_video(tmp_path / "v.mp4", n=8, size=(160, 120))
    hands = FakeTracker(wide_pair())
    code = main(
        ["--video", str(video), "--out", str(tmp_path / "o"), "--max-frames", "6"],
        display_factory=lambda: FakeDisplay(),
        hand_tracker=lambda path, width: hands,
        pose_tracker=lambda path, width: FakeTracker(make_pose()),
    )
    assert code == 0
    assert "6 frames" in capsys.readouterr().out
    assert len(hands.calls) == 6 and hands.closed


def test_switching_to_posture_with_tab_in_the_whole_app(tmp_path):
    video = make_video(tmp_path / "v.mp4", n=10, size=(160, 120))
    pose = FakeTracker(make_pose())
    disp = FakeDisplay([-1, 9, -1, -1, ord("q")])
    main(["--video", str(video), "--out", str(tmp_path / "o")], display_factory=lambda: disp,
         hand_tracker=lambda p, w: FakeTracker(wide_pair()), pose_tracker=lambda p, w: pose)
    assert pose.closed  # built, used, and closed at exit


def test_missing_model_shows_up_in_the_mode_not_as_a_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CAMAPP_MODEL_DIR", str(tmp_path / "nowhere"))
    import camapp.models as models
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    video = make_video(tmp_path / "v.mp4", n=3, size=(96, 64))
    disp = FakeDisplay()
    code = main(["--video", str(video), "--out", str(tmp_path / "o")], display_factory=lambda: disp)
    assert code == 0 and len(disp.frames) == 3


def test_unopenable_inputs_return_an_error_code(tmp_path, capsys):
    assert main(["--video", str(tmp_path / "nope.mp4")], display_factory=lambda: FakeDisplay()) == 1
    assert "could not open" in capsys.readouterr().err
