"""Finds the code that the tests of a lesson should check."""
import importlib.util
import os
import sys
from pathlib import Path


def load(test_file):
    """The module next to test_file: exercise.py, or solution.py with `pytest --solution`."""
    name = "solution" if os.environ.get("CHECK_SOLUTION") else "exercise"
    path = Path(test_file).with_name(f"{name}.py")
    unique = f"{path.parent.name}/{name}"
    spec = importlib.util.spec_from_file_location(unique, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module
