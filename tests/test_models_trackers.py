import io

import numpy as np
import pytest

from camapp import models
from camapp.models import ModelError, ensure_model
from camapp.trackers import _Base, hands_from_result, pose_from_result


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ensure_model_downloads_once_then_uses_the_cache(tmp_path):
    calls = []

    def opener(url, timeout):
        calls.append(url)
        return FakeResponse(b"model-bytes")

    p = ensure_model("hand", folder=tmp_path, opener=opener)
    assert p.read_bytes() == b"model-bytes" and p.name == "hand_landmarker.task"
    assert ensure_model("hand", folder=tmp_path, opener=opener) == p
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.part"))


def test_failed_download_leaves_no_file_and_explains_what_to_do(tmp_path):
    def opener(url, timeout):
        raise OSError("no network")

    with pytest.raises(ModelError) as e:
        ensure_model("pose", folder=tmp_path, opener=opener)
    msg = str(e.value)
    assert "--pose-model" in msg and "pose_landmarker_lite.task" in msg and "no network" in msg
    assert list(tmp_path.iterdir()) == []


def test_empty_download_is_an_error(tmp_path):
    with pytest.raises(ModelError):
        ensure_model("hand", folder=tmp_path, opener=lambda u, timeout: FakeResponse(b""))
    assert list(tmp_path.iterdir()) == []


def test_explicit_path_must_exist_and_wins(tmp_path):
    f = tmp_path / "mine.task"
    f.write_bytes(b"x")
    assert ensure_model("hand", explicit_path=f, opener=None) == f
    with pytest.raises(ModelError):
        ensure_model("hand", explicit_path=tmp_path / "nope.task")


def test_unknown_kind_and_env_override(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        ensure_model("face")
    monkeypatch.setenv("CAMAPP_MODEL_DIR", str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c"


def test_timestamps_are_strictly_increasing_even_when_the_clock_repeats():
    b = _Base(480)
    assert [b._timestamp(t) for t in (10, 10, 9, 20.7)] == [10, 11, 12, 20]


def test_track_width_is_validated():
    with pytest.raises(ValueError):
        _Base(10)


# ---- converters, using MediaPipe's real result containers ----

mp = pytest.importorskip("mediapipe")
from mediapipe.tasks.python import vision  # noqa: E402
from mediapipe.tasks.python.components.containers import category as C  # noqa: E402
from mediapipe.tasks.python.components.containers import landmark as L  # noqa: E402


def nl(x, y, z=0.0, vis=None):
    return L.NormalizedLandmark(x=x, y=y, z=z, visibility=vis, presence=None, name=None)


def test_hands_from_real_result_container():
    pts = [nl(i / 100, 0.5, 0.01) for i in range(21)]
    res = vision.HandLandmarkerResult(
        handedness=[[C.Category(index=0, score=0.9, display_name="", category_name="Left")]],
        hand_landmarks=[pts],
        hand_world_landmarks=[[]],
    )
    hands = hands_from_result(res)
    assert len(hands) == 1 and hands[0].handedness == "Left"
    assert hands[0][8].x == pytest.approx(0.08) and len(hands[0].landmarks) == 21


def test_no_hands_gives_empty_list_and_no_pose_gives_none():
    assert hands_from_result(vision.HandLandmarkerResult([], [], [])) == []
    assert pose_from_result(vision.PoseLandmarkerResult([], [], None)) is None


def test_pose_from_real_result_keeps_visibility_and_defaults_missing_to_one():
    pts = [nl(0.1, 0.2, 0.0, 0.3)] + [nl(0.5, 0.5)] * 32
    pose = pose_from_result(vision.PoseLandmarkerResult([pts], [[]], None))
    assert len(pose.landmarks) == 33
    assert pose[0].visibility == pytest.approx(0.3) and pose[1].visibility == 1.0
