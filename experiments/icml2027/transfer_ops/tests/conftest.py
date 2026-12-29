"""No unmocked scheduler, network or Git commands in these synthetic tests."""

import pytest

from ops import controller as ops
from transfer_ops import campaign


@pytest.fixture(autouse=True)
def forbid_remote(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("unmocked external command")

    monkeypatch.setattr(ops, "q", reject)
    monkeypatch.setattr(ops, "git", reject)
    monkeypatch.setattr(campaign, "replay", reject)
