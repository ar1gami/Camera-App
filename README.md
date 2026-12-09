# Camera App

A modular desktop camera application built with Python, OpenCV, and MediaPipe. It features two real time modes, combining interactive visual effects with posture monitoring.

## Features

- **Filters mode:** Hold up both hands and use your index fingers and thumbs as the corners of an interactive portal. The live camera feed is transformed by one of 14 visual filters within the portal. Pinch your fingers together to switch to the next filter.
- **Posture mode:** Monitors your shoulders and ears through the webcam and alerts you when posture deviations persist for too long.
- **Camera and video input:** Use a webcam or provide a video file as input.
- **Video recording:** Record camera sessions as `.mp4` files.
- **Photo capture:** Save clean screenshots without the on-screen interface.
- **Live mode switching:** Switch between Filters and Posture modes without restarting the application.

Press **Tab** (or **1** / **2**) to switch between modes.

## Installation

Requires Python 3.10 or newer.

On Windows, create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

If `pip` cannot find a prebuilt MediaPipe wheel for a newer Python release, create the environment using Python 3.12 instead:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Application

Run the application from the repository root using:

```bash
python -m camapp
```

Available commands:

```bash
python -m camapp                      # Filters mode on camera 0
python -m camapp --mode posture       # Start in Posture mode
python -m camapp --camera 1           # Use another camera
python -m camapp --video clip.mp4     # Use a video file instead of a webcam
python -m camapp --help               # View all CLI options
```

**Important:** Always launch the application as a module (`python -m camapp`) from the repository root rather than running `camapp/app.py` directly. This prevents `camapp/types.py` from shadowing Python's built in `types` module.

### MediaPipe Models

The first time each mode is launched, its required MediaPipe model is automatically downloaded into:

```text
~/.cache/camapp/models
```

The models are downloaded separately and are not included in the repository.

If a download fails, the application displays an error specifying where to place the model manually or which CLI argument to use (`--hand-model`, `--pose-model`).

Set the `CAMAPP_MODEL_DIR` environment variable to customize the model cache directory.

## Controls

| Key | Action |
|---|---|
| `Tab`, `1`, `2` | Switch between Filters and Posture modes |
| `r` | Start or stop video recording (`recordings/`) |
| `s` | Save a clean screenshot without on-screen text |
| `h` | Toggle the on-screen help overlay |
| `q` or `Esc` | Quit the application |

Additional mode specific controls:

- **Filters mode:** Press `n` or `p` to cycle to the next or previous filter, in addition to using the pinch gesture.
- **Posture mode:** Press `c` to calibrate your baseline posture, or `x` to clear the calibration.

## Posture Mode

Sit in your desired posture, press `c`, and remain still for approximately one second.

The application establishes a baseline using your shoulder and ear positions and compares subsequent measurements against it.

It monitors for:

- Uneven shoulders
- Head tilt
- Forward or downward head displacement
- Leaning toward the screen
- Sideways shifting

Before calibration, it checks whether your shoulders and ears are level.

If a detected posture deviation persists for 10 seconds, a red border appears around the frame. The border clears after 3 seconds of good posture.

Threshold values are defined in `camapp/posture.py`, within the `Thresholds` class. They can be adjusted to accommodate different camera angles and seating distances.

## Project Structure

```text
camapp/
├── types.py        # Plain Landmark, Hand, and Pose data types
├── trackers.py     # MediaPipe Tasks API integration
├── filters.py      # 14 real-time image filters
├── geometry.py     # Hand-portal polygon and pinch gesture detection
├── posture.py      # Posture metrics, calibration, and alert timing
├── modes/
│   ├── base.py
│   ├── filters_mode.py
│   └── posture_mode.py
├── camera.py       # Threaded webcam capture and video file reader
├── app.py          # Main OpenCV display and event loop
├── cli.py          # Command-line interface
├── models.py       # MediaPipe model management
└── recorder.py     # Video and clean screenshot saving
```

The application uses a modular architecture in which individual modes operate on plain landmark data rather than directly depending on MediaPipe objects or camera hardware.

This separation allows much of the application logic to be tested using synthetic landmarks without requiring a physical camera.

## Tests

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the test suite:

```bash
python -m pytest
```

The filter implementations are tested against reference outputs generated by the original implementations across randomized test images.

Tracking, recording, posture detection, and application logic are also tested using mock trackers, synthetic landmarks, and generated video frames.

## Development and Improvements

This application is a substantial redevelopment of an earlier hand controlled Filters project, expanding its scope into a modular camera application with additional functionality.

Major engineering improvements include:

- **Modern MediaPipe Tasks API:** Replaced the deprecated `mp.solutions` API with the newer MediaPipe Tasks API.
- **Threaded Camera Capture:** Webcam frames are captured on a dedicated background thread to reduce input lag.
- **Faster Tracking:** Hand tracking operates on a downscaled frame (`--track-width`, default `480`) to reduce processing overhead.
- **Optimized Filter Pipeline:** Reduced average filter processing time on a 1280×720 frame from 17.9 ms to 4.5 ms for large portals, and from 2.0 ms to 0.6 ms for small portals, according to `scripts/benchmark_filters.py`.
- **Improved Stability:** Fixed crashes in the pixelate filter on portals smaller than 20 pixels and prevented black band artifacts in the glitch filter.
- **Improved Hand Tracking Robustness:** Removed reliance on handedness labels so mirrored webcams do not invert portal corners.
- **Independent Posture Mode:** Introduced posture measurements, baseline calibration, threshold based detection, and timed alerts.
- **Media Capture:** Added built-in `.mp4` recording and clean photo snapshots.
- **Automated Testing:** Introduced reference based filter tests, synthetic landmark tests, and application level testing.

## Acknowledgments

The Filters mode builds upon the original [Filters project by mishu006](https://github.com/mishu006/Filters) and its subsequent development in my extended fork (https://github.com/ar1gami/Filters).

The original project introduced the hand controlled portal and initial filter collection. The extended fork expanded the collection from eight to fourteen filters.

See [`NOTICE.md`](NOTICE.md) for further details regarding project history, inherited implementations, and third-party licensing.
## License

This project is distributed under the MIT License. See [`NOTICE.md`](NOTICE.md) for third party attribution and licensing information.
