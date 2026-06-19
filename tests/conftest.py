"""Shared fixtures: a deterministic price frame every test can rely on."""

from __future__ import annotations

import pytest

from quantbt.data import PriceData, SyntheticDataSource


@pytest.fixture(scope="session")
def price_data() -> PriceData:
    """A fixed synthetic series (seed=42) used across the test suite."""
    return SyntheticDataSource(seed=42).fetch(
        "TEST", start="2016-01-01", end="2023-12-31"
    )
