import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("ANYZOOM_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set ANYZOOM_NETWORK_TESTS=1 to read from the DANDI bucket")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
