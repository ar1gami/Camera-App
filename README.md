# Camera App

A desktop camera app built with Python, OpenCV, and MediaPipe featuring two real-time modes:

- **Filters mode:** Hold up both hands and use your index fingers and thumbs as the corners of a window. Inside that portal, the live video feed is filtered. Pinch your fingers together to switch to the next filter (14 filters included).
- **Posture mode:** Monitors your shoulders and ears through the webcam and alerts you if you slouch or lean for too long.

Press **Tab** (or **1** / **2**) to switch between modes on the fly, record `.mp4` videos, and capture clean screenshots.

## Install

Requires Python 3.10 or newer. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

*(If `pip` cannot find a prebuilt `mediapipe` wheel for a brand-new Python release, create the virtual environment with Python 3.12 instead, e.g., `py -3.12 -m venv .venv`.)*

## Run

Run from the root repository folder using `python -m camapp` (or `py -m camapp` on Windows):

```powershell
python -m camapp                      # filters mode on camera 0
python -m camapp --mode posture       # start in posture mode
python -m camapp --camera 1           # use another camera
python -m camapp --video clip.mp4     # use a video file instead of a webcam
python -m camapp --help               # view all CLI options
```

> **Note:** Always run the application as a module (`python -m camapp`) from the root folder rather than running `camapp/app.py` directly, so `camapp/types.py` does not shadow Python's built-in `types` module.

The first time each mode is launched, it automatically downloads its MediaPipe model (a few MB) into `~/.cache/camapp/models`. If a download fails, the error message on screen specifies where to place the file manually or which CLI flag to pass (`--hand-model`, `--pose-model`). Set the `CAMAPP_MODEL_DIR` environment variable to customize the cache directory.

## Controls

| Key | Action |
| :--- | :--- |
| `Tab`, `1`, `2` | Switch between Filters mode and Posture mode |
| `r` | Start or stop recording (`.mp4` saved to `recordings/`) |
| `s` | Save a clean screenshot (without on-screen text) |
| `h` | Toggle the on-screen help overlay |
| `q` or `Esc` | Quit the application |

- **Filters mode:** Press `n` or `p` to cycle to the next or previous filter (in addition to the pinch gesture).
- **Posture mode:** Press `c` to calibrate your baseline posture, or `x` to clear calibration.

## Posture Mode

Sit upright in your desired posture, press `c`, and hold still for about one second. The app then compares your live position against that baseline to detect:
- Uneven shoulders
- Head tilt
- Forward/downward head drop
- Leaning toward the screen
- Sideways shift

Before calibration, it checks whether your shoulders and ears are level. If a posture issue persists for 10 seconds, a red border appears around the frame and clears after 3 seconds of good posture. Threshold values are defined in `camapp/posture.py` (`Thresholds` class) and can be tuned to match your camera angle and seating distance.

## Project Structure

```text
camapp/
├── types.py        # Plain Landmark, Hand, and Pose data types
├── trackers.py     # MediaPipe Tasks API integration
├── filters.py      # 14 real-time image filters
├── geometry.py     # Hand-portal polygon and pinch gesture detection
├── posture.py      # Posture metrics, calibration, and alert timing
├── modes/          # FiltersMode and PostureMode implementations
├── camera.py       # Threaded webcam capture and video file reader
├── app.py          # Main OpenCV display and event loop
└── recorder.py     # Video and clean screenshot saving
```

Modes operate strictly on plain landmark data, allowing unit tests to run against synthetic landmarks without requiring a physical camera.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

All 14 filters are verified against reference outputs across randomized test images, while tracking, recording, and UI loops are tested using mock trackers and generated video frames.

## Acknowledgments & Improvements

This project is a ground up completed version of a previous project of mine, https://github.com/ar1gami/Filters 

- **Modern MediaPipe Tasks API:** Migrated away from the deprecated `mp.solutions` API removed in newer MediaPipe releases.
- **Threaded Capture & Faster Tracking:** Reads webcam frames on a dedicated background thread to prevent input lag and runs tracking on a downscaled frame (`--track-width`, default `480`).
- **Optimized Filter Pipeline:** Reduced average filter processing time on a 1280×720 frame from 17.9 ms to 4.5 ms for large portals, and from 2.0 ms to 0.6 ms for small portals (`scripts/benchmark_filters.py`).
- **Bug Fixes & Stability:** Fixed a crash in the pixelate filter on portals smaller than 20 pixels, prevented black-band artifacts in the glitch filter, and removed reliance on handedness labels so mirrored webcams never invert portal corners.
- **Media Capture:** Added built-in `.mp4` video recording and clean photo snapshots.

## License

Distributed under the MIT License. See `NOTICE.md` for details.
