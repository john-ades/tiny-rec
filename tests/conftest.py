"""Shared runners can measure elapsed time but cannot guarantee CPU capacity."""

import math
import warnings

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--report-only-timings",
        action="store_true",
        help="Warn on missed latency and throughput targets on shared hardware.",
    )


@pytest.fixture
def check_timing(pytestconfig):
    def check(label, measured, limit, unit="ms"):
        assert math.isfinite(measured) and measured > 0
        assert math.isfinite(limit) and limit > 0
        if measured < limit:
            return
        message = f"{label} took {measured:.3f} {unit}, expected < {limit:.3f} {unit}"
        if not pytestconfig.getoption("--report-only-timings"):
            pytest.fail(message)
        warnings.warn(f"Timing target missed: {message}", stacklevel=2)

    return check
