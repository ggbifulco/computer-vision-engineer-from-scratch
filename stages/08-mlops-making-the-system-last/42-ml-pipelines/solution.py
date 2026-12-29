"""Run only what changed: reference solution"""
import hashlib
import inspect
import json
import pickle
from pathlib import Path


def fingerprint(fn, params, upstream):
    """Hex digest that changes when the source of fn, its params (dict, order irrelevant) or the
    upstream digests (list, order relevant) change."""
    text = json.dumps([inspect.getsource(fn), params, upstream], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


class Pipeline:
    def __init__(self, store):
        self.store, self.steps, self.executed = Path(store), {}, []
        self.store.mkdir(parents=True, exist_ok=True)

    def add(self, name, fn, needs=(), **params):
        self.steps[name] = (fn, tuple(needs), params)

    def run(self, target):
        """Return the result of `target`, called as fn(*results of needs, **params).

        A step whose fingerprint is already in the store is loaded, not executed; upstream results are
        loaded only if needed. Append the name of each executed step to self.executed.
        Raise ValueError on a circular dependency. A step that fails must leave nothing behind:
        write to a temporary file and rename it.
        """
        return self._result(target, self._digest(target, ()))

    # Add the helper methods you need below this line
    def _digest(self, name, path):
        if name in path:
            raise ValueError("circular dependency: " + " -> ".join(path + (name,)))
        fn, needs, params = self.steps[name]
        return fingerprint(fn, params, [self._digest(n, path + (name,)) for n in needs])

    def _result(self, name, digest):
        file = self.store / digest
        if file.exists():
            return pickle.loads(file.read_bytes())
        fn, needs, params = self.steps[name]
        result = fn(*[self._result(n, self._digest(n, ())) for n in needs], **params)
        self.executed.append(name)
        temporary = file.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(result))
        temporary.replace(file)
        return result
