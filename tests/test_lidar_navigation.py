import asyncio
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from robot_utils.frontend.slam.lidar import Navigator, Refused, Scene, WindowGrid, local_window, reference
from robot_utils.nodes.common.base_path import Curve
from robot_utils.nodes.pose_servo.planner import Caps, Goal, Motion
from test_pose_servo_planner import Sim


def scene(x=0, y=0, yaw=0):
    floor = np.mgrid[0.25:1:0.02, -0.4:0.4:0.02].reshape(2, -1).T
    return Scene(
        time.monotonic(), ("live", 1), np.array([x, y, yaw]), np.array([x, y, yaw]), np.empty((0, 2)), floor, 1
    )


def test_front_and_obstacle():
    s = scene()
    p = np.linspace([0, 0], [0.25, 0], 14)
    s.check(p)
    assert s.check(-p) == 0.05
    s.hazards = np.array([[0.46, 0.13]])
    with pytest.raises(Refused):
        s.check(p)
    assert scene().check(p[:, ::-1]) == 0.05
    s = scene()
    s.floor = s.floor[:1]
    assert s.check(p) == 0.05
    g = WindowGrid(np.zeros((100, 250), int), np.array([-1.0, -1.0]), 0.06)
    assert len(g.plan(np.zeros(2), np.array([10.0, 0.0]), 0.37)) > 500


def test_transform():
    s = scene(1, 2, math.pi / 2)
    s.odom = np.array([-1.0, 2.0, 0.0])
    goal = reference(s, np.linspace([1, 2], [1, 2.2], 12), math.pi / 2, 17)
    assert [goal["x"], goal["y"], goal["theta"]] == pytest.approx([-0.8, 2, 0])
    assert goal["curve"]["previous_goal"] == 17


@pytest.mark.parametrize("stuck", [False, True])
def test_window_refresh(stuck):
    sim = Sim(Caps(0.15, 0.5, 0.2, 0.8, 0.8, 3), breakaway=2 if stuck else 0)
    a = np.linspace(0, 1.25, 70)
    path = np.c_[np.sin(a), 1 - np.cos(a)]
    i = 0
    speeds = []
    for tick in range(1300):
        if (not tick or sim.servo.goal) and tick % 42 == 0 and math.dist((sim.x, sim.y), path[-1]) > 0.035:
            s = scene(sim.x, sim.y, sim.th)
            i, p, yaw = local_window(path, s.pose, i)
            s.check(p)
            g = reference(s, p, yaw, 1 if tick else None)
            curve = Curve(**g["curve"]).reference(s.odom, p[-1], 1, 2)
            m = Motion(0.08, 0.5, 0.2, 0.8, 0.8, 3, mode="independent", pos_tol=0.015)
            goal = Goal(*p[-1], yaw, m, 1, curve)
            if tick:
                sim.servo.continue_curve(goal, s.odom)
            else:
                sim.servo.set_goal(goal)
        sim.step()
        if not sim.servo.active:
            break
        if 1 < sim.t < 13:
            speeds.append(math.hypot(sim.prev.vx, sim.prev.vy))
    assert not sim.bad
    if stuck:
        assert sim.servo.result["result"] == "stalled"
        return
    print("min speed", min(speeds), "end", sim.t)
    assert min(speeds) > 0.05
    assert sim.servo.result["result"] == "reached"


@pytest.mark.parametrize("failure", ["track", "obstacle", "cancel"])
def test_interrupt(failure):
    async def exercise():
        stopped = []

        async def stop():
            stopped.append(1)

        n = Navigator(SimpleNamespace(stop=stop), (1, 2))
        s = scene()

        async def sense():
            a = scene()
            if n.issued:
                if failure == "track":
                    raise Refused("Lost")
                if failure == "obstacle":
                    a.hazards = np.array([[0.45, 0]])
            return a

        async def stream(p, generation):
            n.turning = False
            n.issued = True
            await asyncio.sleep(5)

        async def ready(_):
            return (), {}

        async def radius():
            return 0.37

        async def raster(_):
            return SimpleNamespace(clear_path=lambda *a: True)

        n.ready, n.scene, n.stream, n.raster, n.robot.radius = ready, sense, stream, raster, radius
        p = SimpleNamespace(
            session=(),
            caps={},
            start=s,
            headings=np.zeros(51),
            deadline=s.stamp + 10,
            radius=0.37,
            points=np.linspace([0.0, 0.0], [1.0, 0.0], 51),
        )
        n.task = asyncio.create_task(n.execute(p, 0))
        if failure == "cancel":
            await asyncio.sleep(0.02)
            await n.stop()
        await asyncio.wait_for(n.task, 0.6)
        assert stopped and n.progress["status"] == "interrupted"

    asyncio.run(exercise())


def test_live_failure_does_not_stop_subscriber(monkeypatch):
    import threading
    from collections import Counter

    from robot_utils.nodes.lidar_slam import inputs

    stops = []

    def paired(url, cancel, *args, **kwargs):
        stops.append(cancel)
        if len(stops) == 1:
            raise ConnectionRefusedError()
        yield 42

    monkeypatch.setattr(inputs, "paired", paired)
    shutdown = threading.Event()
    with pytest.raises(ConnectionRefusedError):
        list(inputs.live("test", shutdown, Counter()))
    assert stops[0].is_set() and not shutdown.is_set()
    assert list(inputs.live("test", shutdown, Counter())) == [42]


def test_streamed_turn():
    s = scene(1.0, 2.0, 0.0)
    goal = reference(s, s.pose[None, :2], 1.3, None)
    ref = Curve(**goal["curve"]).reference(s.odom, s.odom, 1, 2)
    assert ref.at(0) == (1.0, 2.0)
    assert ref.follow(1, 2, 0)[3] == 0
    assert goal["theta"] == pytest.approx(1.3)


def test_direct_enable_needs_no_attestation():
    from fastapi.testclient import TestClient
    from robot_utils.frontend.slam.server import create_app

    app = create_app("http://test/nodes/", None, ports=(8196, 8197))
    calls = []

    async def enable():
        calls.append("enable")
        return {"enabled": True}

    async def live():
        return scene()

    with TestClient(app) as c:
        ctrl = app.state.controller
        ctrl.scene = live
        ctrl.robot.enable = enable
        assert 'type="checkbox"' not in c.get("/").text
        assert c.post("/enable", json={}).json() == {"enabled": True}
        assert calls == ["enable"]
        assert c.post("/run", json={}).status_code == 422

def test_near_cable_only_blocks_swept_moves():
    from robot_utils.frontend.slam.lidar import plan_route
    s = scene()
    s.hazards = np.array([[.298, .173], [.286, .188], [.281, .168]])
    def preview(goal):
        g = WindowGrid(np.zeros((100,100), int), np.array([-3., -3.]), .06)
        return plan_route(g, s, np.array(goal))
    assert preview([.6, 0])[1].startswith("Low obstacle")
    assert preview([-.6, 0])[1] is None
    assert preview([0, -.6])[1] is None
    s.check(np.zeros((1,2)), True)
    s.hazards = np.array([[0., .29]])
    assert preview([.6, 0])[1] is None
    with pytest.raises(Refused):
        s.check(np.zeros((1,2)), True)
