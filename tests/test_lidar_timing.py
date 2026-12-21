import struct

import pytest

from robot_utils.nodes.lidar.codec import SIZE
from robot_utils.nodes.lidar.timing import DeviceClock


def sample(sweep, *, origin=0, step=632, mode=4, low=0, lag=0):
    raw = bytearray(SIZE * 60)
    times = []
    for i in range(60):
        tick = 50000 * sweep + step * i
        struct.pack_into(">IIB", raw, SIZE * i + 15, (origin + tick) % 2**32, low, mode)
        times.append(43 + tick * 1e-6 + lag)
    return bytes(raw), tuple(times)


def test_mode4_clock_and_wifi_bursts():
    c = DeviceClock()
    results = [c.update(*sample(i, lag=0.008 if i % 2 else 0)) for i in range(120)]
    assert results[0]["timing"]["status"] == "warming"
    assert results[0]["t_sensor"] is None
    d = results[-1]
    assert d["t_device_us"] == 119 * 50000 + 59 * 632
    assert d["t_sensor"] == pytest.approx(43 + d["t_device_us"] * 1e-6, abs=1e-8)
    assert d["timing"]["excess_ms"] == pytest.approx(8)
    assert len(d["timing"]["packet_device_us"]) == 60
    assert d["timing"]["span_us"] == 59 * 632
    assert d["timing"]["first_sensor"] == pytest.approx(43 + 119 * 0.05)
    assert d["timing"]["mapped"] and d["timing"]["resets"] == 0


def test_modular_wrap_then_reset():
    c = DeviceClock()
    for i in range(13):
        d = c.update(*sample(i, origin=2**32 - 610000))
    assert d["timing"]["mapped"] and d["timing"]["first_device_us"] > d["t_device_us"]
    assert d["timing"]["resets"] == 0
    reset = c.update(*sample(0))
    assert reset["t_sensor"] is None and reset["timing"]["resets"] == 1


@pytest.mark.parametrize("kw", [dict(mode=0), dict(mode=2), dict(low=1), dict(step=0), dict(step=1000)])
def test_unknown_or_bad_clock(kw):
    d = DeviceClock().update(*sample(1, **kw))
    assert not d["timing"]["raw_valid"]
    assert d["t_sensor"] is None and d["t_device_us"] is None


def test_replay_not_mapped():
    c = DeviceClock()
    for i in range(20):
        d = c.update(*sample(i), live=False)
        assert d["t_sensor"] is None and d["timing"]["status"] == "replay"
        assert d["t_device_us"] is not None
    with pytest.raises(ValueError):
        c.update(b"", ())


def test_bad_clock_scale_does_not_stay_locked():
    c = DeviceClock()
    for i in range(42):
        raw, times = sample(i)
        d = c.update(raw, tuple(t + i * .01 for t in times))
    assert d["t_sensor"] is None and d["timing"]["resets"] == 1
