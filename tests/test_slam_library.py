import json

import numpy as np
import pytest

pytest.importorskip("small_gicp")
pytest.importorskip("gtsam")

from fastapi.testclient import TestClient

from robot_utils.nodes.lidar_slam import server
from robot_utils.nodes.lidar_slam.engine import Mapper
from robot_utils.nodes.lidar_slam.inputs import Sweep, planar


def data(tmp_path):
    rng = np.random.default_rng(12)
    p = rng.uniform(-3, 3, (2400, 3))
    for j in range(3):
        p[j::3, j] = 2
    samples = [
        Sweep(i * 0.05, planar(x, 0, 0), p - [x, 0, 0], 0, 2, 1, i)
        for i, x in enumerate([0, 0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.50])
    ]
    m = Mapper()
    m.step(samples[0])
    folder = tmp_path / "lidar-maps"
    folder.mkdir()
    m.save(folder / "lab.npz")
    (folder / "lab.json").write_text(
        json.dumps(dict(options=dict(session="test", near=1, far=15), status=dict(keyframes=1, loops=0), track=[]))
    )
    return samples


@pytest.mark.parametrize("keep", [True, False])
def test_protected_working(tmp_path, monkeypatch, keep):
    samples = data(tmp_path)
    r = server.Runner(tmp_path, "http://localhost")
    core = r.library.promote("lab", "Lab")
    path = r.library.path(core)
    original = path.read_bytes()
    r.library.preload(core)
    with TestClient(server.create_app(tmp_path)) as c:
        assert c.get("/state").json()["saved"] == core
        assert c.post("/cores", json={"source": "lab", "title": "Lab"}).status_code == 409
        assert c.post("/preload?name=lab").status_code == 422
    monkeypatch.setattr(server, "live", lambda *args, **kwargs: iter(samples))
    r.open_map(core)
    r.start(server.Run())
    r.thread.join(5)
    assert r.status["state"] == "complete", r.status
    assert r.draft and r.status["working"] > 0
    assert r.catalog()["maps"] == [core, "lab"]
    with pytest.raises(server.HTTPException):
        r.start(server.Run())
    r.finish(keep)
    assert not r.draft
    assert len(r.catalog()["maps"]) == 2 + keep
    assert path.read_bytes() == original
    assert (r.status["saved"] == core) is (not keep)


def test_nomatch(tmp_path):
    sample = data(tmp_path)[0]
    m = Mapper(tmp_path / "lidar-maps/lab.npz", auto=True)
    sample.points = sample.points + 100
    assert not m.step(sample)
    assert m.last_odom is None and len(m.scans) == 1 and m.reason
    sample.points -= 100
    sample.t += 2
    assert m.step(sample)
    assert m.confirmations == 1


@pytest.mark.parametrize("automatic", [False, True])
def test_odometry_constrains_every_scan(tmp_path, monkeypatch, automatic):
    from robot_utils.nodes.lidar_slam import engine

    samples = data(tmp_path)
    m = Mapper(tmp_path / "lidar-maps/lab.npz", fixed=not automatic, auto=automatic)
    assert m.step(samples[0])
    start = m.pose.copy()

    # Alternate noisy map matches while stationary, then translate and turn.
    def match(target, source, guess):
        return start @ sample.odom @ planar(0.025 * (-1) ** i, 0, 0), 0.95

    monkeypatch.setattr(engine, "match", match)
    poses = []
    for i in range(1, 81):
        sample = Sweep(0.05 * i, planar(0, 0, 0), samples[0].points, 0, 1, 1, i)
        assert m.step(sample)
        poses.append(m.pose[0, 3])
    assert np.ptp(poses[-20:]) < 0.002
    prior = m.pose
    sample = Sweep(4.05, planar(0.02, 0, 0.03), samples[0].points, 0, 1, 1, 81)
    assert m.step(sample)
    error = engine.delta(prior @ sample.odom, m.pose)
    assert np.linalg.norm(error[:2, 3]) < 0.002 and engine.angle(error) < 0.001
    # A sustained map correction must still overcome stationary confidence.
    monkeypatch.setattr(engine, "match", lambda *args: (start @ sample.odom @ planar(0.025, 0, 0), 0.95))
    for i in range(82, 282):
        sample.t = 0.05 * i
        assert m.step(sample)
    assert m.pose[0, 3] - start[0, 3] > 0.038
