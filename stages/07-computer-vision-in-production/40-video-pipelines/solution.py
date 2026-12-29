"""The latest frame and an alarm that does not flicker: reference solution"""
import threading


class LatestFrame:
    """One slot: the camera thread overwrites, the model thread takes the newest frame."""

    def __init__(self):
        self._ready = threading.Condition()
        self._frame, self._closed = None, False
        self.dropped = 0  # frames overwritten before anyone read them

    def put(self, frame):
        """Never blocks."""
        with self._ready:
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._ready.notify()

    def get(self, timeout=None):
        """Wait for a frame not yet taken and return it. None on timeout, or when closed and empty."""
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None or self._closed, timeout)
            frame, self._frame = self._frame, None
            return frame

    def close(self):
        """No more frames: wake up whoever is waiting."""
        with self._ready:
            self._closed = True
            self._ready.notify_all()


class Hysteresis:
    """Turns on after the score stays >= on for `hold` seconds, off after it stays < off for `hold` seconds."""

    def __init__(self, on, off, hold):
        self.on, self.off, self.hold = on, off, hold
        self.active, self.since = False, None

    def update(self, t, score):
        """t: capture time in seconds. Return "start", "end" or None. Any score that breaks the condition resets the wait."""
        wants_change = score < self.off if self.active else score >= self.on
        if not wants_change:
            self.since = None
            return None
        if self.since is None:
            self.since = t
        if t - self.since < self.hold:
            return None
        self.active, self.since = not self.active, None
        return "start" if self.active else "end"
