"""Swap models without dropping a request: reference solution"""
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
        version, model = self._live  # one read: a concurrent swap can't mix versions
        prediction = model(features)
        shadow = self._shadow
        if shadow is not None:
            try:
                seen = shadow(features)
            except Exception:
                seen = None
            self.shadow_log.append((prediction, seen))
        return {"version": version, "prediction": prediction}

    def deploy(self, version, model, checks):
        """checks: [(features, low, high)]. Make the model live only if every prediction is within range.

        Return the list of problems (strings), empty on success. A model that raises is a problem, not a crash.
        """
        problems = []
        for features, low, high in checks:
            try:
                p = model(features)
                if not low <= p <= high:
                    problems.append(f"{features}: {p} outside [{low}, {high}]")
            except Exception as error:
                problems.append(f"{features}: {error!r}")
        if not problems:
            with self._lock:
                self._previous, self._live = self._live, (version, model)
        return problems

    def rollback(self):
        """Return to the previous version and return its name. RuntimeError if there isn't one (only one step back)."""
        with self._lock:
            if self._previous is None:
                raise RuntimeError("nothing to roll back to")
            self._live, self._previous = self._previous, None
            return self._live[0]

    def set_shadow(self, model):
        """Start (or stop, with None) shadowing, with an empty log."""
        self.shadow_log, self._shadow = [], model
