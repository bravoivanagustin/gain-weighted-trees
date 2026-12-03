"""Skip the ``control`` tests (spec 03, §5.3; ~20 min) unless ``-m`` names them."""

import pytest


def pytest_collection_modifyitems(config, items):
    if "control" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="distribution control; run with `pytest -m control`")
    for item in items:
        if "control" in item.keywords:
            item.add_marker(skip)
