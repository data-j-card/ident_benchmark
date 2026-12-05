import pytest

from benchid.cost import usd_from_gpu_seconds


def test_gpu_seconds_to_usd():
    assert usd_from_gpu_seconds(3600, usd_per_hour=0.8) == pytest.approx(0.8)
