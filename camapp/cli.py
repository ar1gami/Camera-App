"""Command line entry point: python -m camapp"""
import argparse
import sys

from .app import CvDisplay, run
from .camera import VideoFileSource, WebcamSource
from .models import ensure_model
from .modes.base import LazyMode
from .modes.filters_mode import FiltersMode
from .modes.posture_mode import PostureMode
from .recorder import Recorder
from . import __version__

MODE_ORDER = ["filters", "posture"]


def make_parser():
    p = argparse.ArgumentParser(prog="camapp", description="Camera app with a hand portal filters mode and a posture checker.")
    p.add_argument("--version", action="version", version=f"camapp {__version__}")
    p.add_argument("--mode", choices=MODE_ORDER, default="filters", help="mode to start in (Tab switches)")
    src = p.add_argument_group("input")
    src.add_argument("--camera", type=int, default=0, help="camera index, default 0")
    src.add_argument("--video", help="play a video file instead of the camera")
    src.add_argument("--loop", action="store_true", help="loop the video file")
    src.add_argument("--width", type=int, default=1280)
    src.add_argument("--height", type=int, default=720)
    src.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-mirror", action="store_true", help="do not flip the picture like a mirror")
    p.add_argument("--track-width", type=int, default=480,
                   help="tracking runs on a copy this many pixels wide. Smaller is faster, larger sees further")
    p.add_argument("--hand-model", help="path to hand_landmarker.task (downloaded automatically otherwise)")
    p.add_argument("--pose-model", help="path to pose_landmarker_lite.task (downloaded automatically otherwise)")
    p.add_argument("--out", default="recordings", help="folder for videos and photos")
    p.add_argument("--no-timings", action="store_true", help="hide the per stage timings")
    p.add_argument("--max-frames", type=int, help="stop after this many frames (for testing)")
    return p


def build_modes(args, hand_tracker=None, pose_tracker=None):
    """Both modes are built lazily, so a missing model only affects the mode that needs it.

    hand_tracker and pose_tracker are factories taking (model_path, track_width). Tests pass fakes.
    """

    def hand():
        if hand_tracker is not None:
            return FiltersMode(hand_tracker(None, args.track_width))
        from .trackers import HandTracker
        return FiltersMode(HandTracker(ensure_model("hand", args.hand_model), args.track_width))

    def pose():
        if pose_tracker is not None:
            return PostureMode(pose_tracker(None, args.track_width))
        from .trackers import PoseTracker
        return PostureMode(PoseTracker(ensure_model("pose", args.pose_model), args.track_width))

    modes = {
        "filters": LazyMode("Filters", hand, FiltersMode.help),
        "posture": LazyMode("Posture", pose, PostureMode.help),
    }
    return [modes[name] for name in MODE_ORDER], MODE_ORDER.index(args.mode)


def main(argv=None, display_factory=CvDisplay, hand_tracker=None, pose_tracker=None):
    args = make_parser().parse_args(argv)
    try:
        if args.video:
            source = VideoFileSource(args.video, loop=args.loop)
        else:
            source = WebcamSource(args.camera, args.width, args.height, args.fps)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    modes, start = build_modes(args, hand_tracker, pose_tracker)
    recorder = Recorder(args.out, fps=getattr(source, "fps", args.fps))
    display = display_factory()
    try:
        summary = run(source, modes, display, recorder, mirror=not args.no_mirror, start_mode=start,
                      max_frames=args.max_frames, show_timings=not args.no_timings)
    except KeyboardInterrupt:
        return 0
    finally:
        source.close()
        display.close()
    print(f"{summary.frames} frames, {summary.fps:.1f} fps average, stopped: {summary.stopped_because}")
    for text in summary.errors[:3]:
        print(text, file=sys.stderr)
    return 0
