"""What every mode provides. Deliberately small: a mode turns a frame into a frame."""


class Mode:
    name = "Mode"
    help = ""  # one line of key help shown in the help overlay

    def process(self, frame, t_ms):
        """Return the frame to show. May draw on it in place. t_ms is milliseconds since the app started."""
        raise NotImplementedError

    def status(self) -> str:
        """A short line for the screen, such as the current filter name."""
        return ""

    def on_key(self, key: int) -> None:
        """Called with keys the app itself does not use."""

    def close(self) -> None:
        pass


class LazyMode(Mode):
    """Builds the real mode the first time it is used.

    Starting the app should not load a pose model that may never be needed, and
    a failed model download should show a message on screen instead of
    stopping the whole app.
    """

    def __init__(self, name, factory, help=""):
        self.name = name
        self.help = help
        self._factory = factory
        self._mode = None
        self.error = None

    def _ensure(self):
        if self._mode is None and self.error is None:
            try:
                self._mode = self._factory()
            except Exception as exc:  # shown on screen, not raised
                self.error = f"{type(exc).__name__}: {exc}"
        return self._mode

    def process(self, frame, t_ms):
        mode = self._ensure()
        if mode is None:
            return frame
        return mode.process(frame, t_ms)

    def status(self):
        if self.error:
            return f"could not start: {self.error}"
        return self._mode.status() if self._mode else ""

    def on_key(self, key):
        if self._mode:
            self._mode.on_key(key)

    def close(self):
        if self._mode:
            self._mode.close()
