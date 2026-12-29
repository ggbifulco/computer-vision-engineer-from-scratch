"""Swap models without dropping a request

Instructions in README.md. Check your work with: python learn.py check 41
"""
import threading


class ModelSlot:
    """A model is any function features -> number."""

    def __init__(self, version, model):
        self._lock = threading.Lock()
        self._live, self._previous = (version, model), None
        self._shadow, self.shadow_log = None, []

    def predict(self, features):
        """{"version", "prediction"} from the live model: both must come from the same version, even during a swap.

        If a shadow is set, call it too and append (live prediction, shadow prediction) to shadow_log;
        a shadow that raises is logged as None and must never affect the answer.
        """
        raise NotImplementedError("your turn")

    def deploy(self, version, model, checks):
        """checks: [(features, low, high)]. Make the model live only if every prediction is within range.

        Return the list of problems (strings), empty on success. A model that raises is a problem, not a crash.
        """
        raise NotImplementedError("your turn")

    def rollback(self):
        """Return to the previous version and return its name. RuntimeError if there isn't one (only one step back)."""
        raise NotImplementedError("your turn")

    def set_shadow(self, model):
        """Start (or stop, with None) shadowing, with an empty log."""
        raise NotImplementedError("your turn")
