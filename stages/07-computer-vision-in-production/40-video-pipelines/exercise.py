"""The latest frame and an alarm that does not flicker

Instructions in README.md. Check your work with: python learn.py check 40
"""
import threading


class LatestFrame:
    """One slot: the camera thread overwrites, the model thread takes the newest frame."""

    def __init__(self):
        self._ready = threading.Condition()
        self._frame, self._closed = None, False
        self.dropped = 0  # frames overwritten before anyone read them

    def put(self, frame):
        """Never blocks."""
        raise NotImplementedError("your turn")

    def get(self, timeout=None):
        """Wait for a frame not yet taken and return it. None on timeout, or when closed and empty."""
        raise NotImplementedError("your turn")

    def close(self):
        """No more frames: wake up whoever is waiting."""
        raise NotImplementedError("your turn")


class Hysteresis:
    """Turns on after the score stays >= on for `hold` seconds, off after it stays < off for `hold` seconds."""

    def __init__(self, on, off, hold):
        self.on, self.off, self.hold = on, off, hold
        self.active, self.since = False, None

    def update(self, t, score):
        """t: capture time in seconds. Return "start", "end" or None. Any score that breaks the condition resets the wait."""
        raise NotImplementedError("your turn")
