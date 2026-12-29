"""Drop cached synthetic inventory hashes before returning to other suites."""

import pytest

from confirmation_schedule import plan


@pytest.fixture(autouse=True)
def isolated_order_cache():
    plan.order_id.cache_clear()
    yield
    plan.order_id.cache_clear()
