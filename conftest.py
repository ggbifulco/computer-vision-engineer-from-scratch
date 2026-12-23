import os


def pytest_addoption(parser):
    parser.addoption("--solution", action="store_true", help="test the reference solutions instead of your exercises")


def pytest_configure(config):
    if config.getoption("--solution"):
        os.environ["CHECK_SOLUTION"] = "1"
    else:
        os.environ.pop("CHECK_SOLUTION", None)
