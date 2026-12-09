# camapp

A desktop camera app with two modes.

Filters: hold up both hands and use your index fingers and thumbs as the corners of a window. Inside it the picture is filtered. Bring the fingers together to switch to the next filter. There are 14 filters.

Posture: watches your shoulders and ears through the webcam and warns you if you slouch for too long.

Press Tab to switch between modes. It records video and saves photos.

## Install

Python 3.10 or newer. On Windows:

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

If pip cannot find a mediapipe build for your Python version (this can happen on the newest Python releases), make the environment with an older one, for example `py -3.12 -m venv .venv`.

## Run

    py -m camapp                      filters mode on camera 0
    py -m camapp --mode posture       start in posture mode
    py -m camapp --camera 1           another camera
    py -m camapp --video clip.mp4     use a video file instead of a camera
    py -m camapp --help               all options

The first time each mode is used it downloads its MediaPipe model (a few MB) into `~/.cache/camapp/models`. If the download fails the mode shows the reason on screen, and the message says where to put the file by hand or which flag to use (`--hand-model`, `--pose-model`). Set `CAMAPP_MODEL_DIR` to change the cache folder.

## Keys

    q or Esc      quit
    Tab, 1, 2     switch mode
    r             start or stop recording (mp4 in the recordings folder)
    s             save a photo (without the on-screen text)
    h             show help on screen

Filters mode: n and p go to the next and previous filter.
Posture mode: c calibrates, x forgets the calibration.

## Posture mode

Sit the way you want to sit, press c, and hold still for about a second. After that it compares you against that position. It reports uneven shoulders, a tilted head, the head dropping toward the shoulders, leaning toward the screen, and a sideways shift. Before calibrating it only checks that your shoulders and ears are level. If a problem lasts 10 seconds the picture gets a red border, and the border goes away after 3 seconds of good posture. The limits are in `camapp/posture.py` (class Thresholds) and are rough guesses, not medical advice. Expect to adjust them for your camera angle.

## How it is organised

    camapp/types.py        plain Landmark, Hand, Pose types
    camapp/trackers.py     the only file that uses MediaPipe
    camapp/filters.py      the 14 filters
    camapp/geometry.py     portal polygon and the closing gesture
    camapp/posture.py      posture measurements, calibration, alert timing
    camapp/modes/          FiltersMode and PostureMode, both small classes
    camapp/camera.py       webcam on its own thread, or a video file
    camapp/app.py          the main loop
    camapp/recorder.py     video and photo saving

Modes only see plain landmark data, so they are tested with made up landmarks and no camera.

## Compared with the original Filters project

- It uses the current MediaPipe Tasks API. The old `mp.solutions` API that the original code uses was removed from recent MediaPipe releases.
- The webcam is read on a thread so the picture does not lag behind when processing is slow. Tracking runs on a smaller copy of the frame (`--track-width`, default 480).
- The filters were made faster. On a 1280x720 frame with a large portal the average filter time went from 17.9 ms to 4.5 ms, and from 2.0 ms to 0.6 ms for a small portal (`scripts/benchmark_filters.py`, measured on a Linux CPU, so your numbers will differ).
- Fixed: pixelate crashed on a portal under 20 pixels, and glitch could black out a band.
- The left and right hand labels from the model are not used, so mirroring cannot swap the corners.
- Recording and photos are new.

## Tests

    pip install -r requirements-dev.txt
    py -m pytest

The 14 filters are compared against the original code on many random images. Everything else is tested with fake trackers, a generated video file and a fake window.

## What has not been checked

This was built in a machine with no webcam, no display and no access to Google's model server. So these have never run:

- A real webcam, including the DirectShow settings used on Windows.
- The real MediaPipe hand and pose models. The conversion from MediaPipe's result objects is tested with its real result types, but no model has produced a result. The download addresses in `camapp/models.py` are from memory and could be wrong. If so, download the models from the MediaPipe documentation and use the flags.
- The OpenCV window, including closing it with the X button.
- The posture limits on a real person, and how well the pose model sees shoulders and ears from a laptop camera.
- Frame rate with real tracking. The loop itself ran at over 200 fps with the tracker faked, so the tracker will be what limits it.

Start with `py -m camapp --max-frames 100` and watch the timings in the top left.
