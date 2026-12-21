import asyncio

import numpy as np
import pytest

from robot_utils.frontend.client import Service
from robot_utils.frontend.workstation import managed_service
from robot_utils.nodes.lidar_slam.inputs import planar
from robot_utils.nodes.lidar_slam.motion import Motion


def test_projection_is_relative_and_fresh():
    motion = Motion()
    motion.sync(5.0)
    transform = planar(3, 4, np.pi / 2)
    status = dict(
        state="running",
        localized=True,
        t=8.0,
        epoch=1,
        session="live",
        pose=transform.tolist(),
        map_from_odom=transform.tolist(),
    )
    motion.update([(8.0, 0, 0, 0, 1, True), (8.01, 0.01, 0, 0.1, 1, True), (8.02, 0.02, 0, 0.2, 1, True)])
    r = motion.project(status, 3.03)
    assert r["lead_ms"] == 20
    assert r["age_ms"] == 10
    np.testing.assert_allclose(r["pose"], transform @ planar(0.02, 0, 0.2))
    assert r["path"][0] == [8, 3, 4, 0]
    assert not motion.project(status, 3.4)
    for key, val in [("session", "recording"), ("localized", False), ("state", "degraded")]:
        assert not motion.project({**status, key: val}, 3.03)
    motion.update([(8.03, 0, 0, 0, 2, True)])
    assert not motion.project(status, 3.04)


def test_managed_allowlist():
    assert not Service(name="other", port=1234, kind="loopback").managed
    with pytest.raises(ValueError):
        Service(name="other", port=1234, kind="loopback", managed=True)


def test_dont_adopt_existing_port(tmp_path):
    async def run():
        srv = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
        async with srv:
            with pytest.raises(RuntimeError, match="occupied"):
                async with managed_service("lidar", srv.sockets[0].getsockname()[1], 8189, tmp_path):
                    pytest.fail()

    asyncio.run(run())


def test_latest_skips_backlog_after_pause():
    import threading
    from collections import Counter

    from robot_utils.nodes.lidar_slam.inputs import latest

    release = threading.Event()
    queued = threading.Event()
    stop = threading.Event()
    stats = Counter()

    def stream():
        yield 0
        assert release.wait(2)
        yield from range(1, 101)
        queued.set()

    paired = latest(stream(), stop, stats)
    assert next(paired) == 0
    release.set()
    assert queued.wait(2)
    assert list(paired) == [100]
    assert stats["skipped"] == 99


def test_prediction_bounded_and_separate():
    motion = Motion()
    motion.sync(0)
    status = dict(
        state="running",
        localized=True,
        session="live",
        t=8.0,
        epoch=1,
        pose=np.eye(4).tolist(),
        map_from_odom=np.eye(4).tolist(),
    )
    motion.update([(8.0, 0, 0, 0, 1, True, 1, 0, 0), (8.01, 0.01, 0, 0, 1, True, 1, 0, 0)])
    p = motion.project(status, 8.14)
    assert p["predicted_t"] == pytest.approx(8.09)
    assert p["predicted_pose"][0][3] == pytest.approx(0.09)
    assert p["pose"][0][3] == 0.01
    assert not motion.project(status, 8.2)
    from robot_utils.nodes.lidar_slam.motion import advance

    assert np.allclose(advance(np.eye(4), (1, 0, 1), np.pi / 2), planar(1, 1, np.pi / 2))
