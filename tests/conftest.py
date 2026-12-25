"""Tests use the defaults, not what the user's shell happens to export."""
import os

import pytest


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for name in list(os.environ):
        if name.startswith("SLIMTOKEN_"):
            monkeypatch.delenv(name)
