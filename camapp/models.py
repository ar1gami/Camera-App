"""Finding and downloading the MediaPipe model files.

The new MediaPipe API keeps its models in separate .task files. They are
downloaded once to a cache folder the first time they are needed.
"""
import os
import shutil
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hand": ("hand_landmarker.task", f"{BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
    "pose": ("pose_landmarker_lite.task", f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
}


class ModelError(RuntimeError):
    pass


def cache_dir() -> Path:
    override = os.environ.get("CAMAPP_MODEL_DIR")
    return Path(override) if override else Path.home() / ".cache" / "camapp" / "models"


def ensure_model(kind, explicit_path=None, folder=None, opener=urllib.request.urlopen, timeout=60) -> Path:
    """Return the path of a model file, downloading it first if needed.

    explicit_path wins and must exist. Otherwise the cache folder is used. A
    failed download raises ModelError saying where to put the file by hand.
    """
    if kind not in MODELS:
        raise ValueError(f"unknown model kind {kind!r}")
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_file():
            raise ModelError(f"model file not found: {path}")
        return path

    filename, url = MODELS[kind]
    folder = Path(folder) if folder else cache_dir()
    target = folder / filename
    if target.is_file() and target.stat().st_size > 0:
        return target

    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with opener(url, timeout=timeout) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        if partial.stat().st_size == 0:
            raise ModelError("the download was empty")
        partial.replace(target)
    except Exception as exc:
        if partial.exists():
            partial.unlink()
        raise ModelError(
            f"could not download the {kind} model ({type(exc).__name__}: {exc}). "
            f"Download {url} yourself and either save it as {target} or pass its path "
            f"with --{kind}-model."
        ) from exc
    return target
