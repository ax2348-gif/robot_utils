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

        async def sense(*args):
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

        caps = dict(max_speed=.3, max_accel=.5, max_jerk=2., max_distance=3.)
        async def ready(_):
            return (), caps

        async def radius():
            return 0.37

        async def raster(_):
            return SimpleNamespace(safe=lambda *a: True)

        n.ready, n.scene, n.stream, n.raster, n.robot.radius = ready, sense, stream, raster, radius
        p = SimpleNamespace(
            session=(),
            caps=caps,
            start=s, detection="full", odom_limit_m=3.,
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
    # A detour is now possible even when a cable lies close to the start.
    with pytest.raises(Refused):
        s.check(np.linspace([0.,0.],[.6,0.],31))
    detour, reason = preview([.6, 0])
    assert reason is None and np.min(detour[:,1]) < -.1
    s.check(detour)
    assert preview([-.6, 0])[1] is None
    assert preview([0, -.6])[1] is None
    s.check(np.zeros((1,2)), True)
    s.hazards = np.array([[0., .29]])
    assert preview([.6, 0])[1] is None
    with pytest.raises(Refused):
        s.check(np.zeros((1,2)), True)

def test_rejoin_from_pivot_offset():
    p = np.linspace([0., 0.], [1., 0.], 51)
    s = scene(0., .09, math.pi/2)
    _, path, yaw = local_window(p, s.pose, 0)
    np.testing.assert_allclose(path[0], s.pose[:2])
    assert abs(path[-1,1]) < .005
    s.check(path)
    g = reference(s, path, yaw, 1)
    Curve(**g["curve"]).reference(s.odom, path[-1], 1, 2)
    s.hazards = np.array([[-.09, -.42]])
    with pytest.raises(Refused, match="swept"):
        s.check(path)


def test_loss_reacquire_and_distance_budget():
    from robot_utils.frontend.slam.lidar import estimate
    a = scene()
    a.pose = np.array([1., 2., math.pi/2])
    state = dict(run_id="live", session="live", epoch=1, state="degraded", slip_risk=False, tilt_rad=[0,0])
    m = dict(epoch=1, t=1., odom=[.4,0.,0.])
    def step(prev, limit=3.):
        return estimate(state, m, a.hazards, a.floor, prev, limit)
    with pytest.raises(Refused):
        step(None)
    b = step(a)
    np.testing.assert_allclose(b.pose, [1., 2.4, math.pi/2])
    m["odom"] = [0.,0.,0.]
    c = step(b)
    assert c.predicted and c.uncorrected == pytest.approx(.8)
    with pytest.raises(Refused, match="limit"):
        step(b, .75)
    with pytest.raises(Refused):
        step(b, 0.)
    state.update(epoch=2)
    with pytest.raises(Refused):
        step(b)
    state.update(epoch=1, slip_risk=True)
    with pytest.raises(Refused):
        step(b)
    state.update(slip_risk=False, localized=True, state="running", overlap=.8, revision=1,
                 map_from_odom=np.eye(4).tolist(), t=1.)
    fresh = step(c)
    assert not fresh.predicted and fresh.uncorrected == 0.


def test_detection_modes_filter_history_and_fresh_points():
    import json
    from robot_utils.frontend.slam.lidar import decode, DTYPE
    p = np.zeros(2, DTYPE)
    p["hazard"] = 1
    p["x_cm"] = [33, 44]
    p["height_mm"] = [12, 36]
    meta = json.dumps(dict(state="live", cells=2, span_ms=800, age_ms=20, slip_risk=False,
                           remembered_xy_m=[[.5,0],[.6,0]], remembered_height_mm=[15,40])).encode()
    raw = len(meta).to_bytes(4, "little") + meta + p.tobytes()
    assert len(decode(raw)[1]) == 4
    assert decode(raw, "reduced")[1][:,0].tolist() == [.44,.6]
    assert not len(decode(raw, "off")[1])


def test_map_reacquisition_is_not_base_motion():
    from robot_utils.frontend.slam.lidar import continuity
    a, b = scene(), scene(.005, 0., .045)
    b.stamp = a.stamp + .1
    b.pose = np.array([.005, -.075, .045])
    assert continuity(a, b)["map_correction_m"] == pytest.approx(.075)
    b.odom[0] = .4
    with pytest.raises(Refused, match="Odometry moved"):
        continuity(a, b)
    b.stamp += .5
    with pytest.raises(Refused, match="monitor missed"):
        continuity(a, b)


def test_enable_inherits_servo_defaults():
    from robot_utils.frontend.slam.lidar import DirectServo
    import httpx
    import json

    async def exercise():
        def handle(request):
            if request.method == "POST":
                assert json.loads(request.content) == {"client": "slam_navigation"}
                return httpx.Response(200, json={"enabled": True})
            return httpx.Response(200, json={"version": 1})
        async with httpx.AsyncClient(base_url="http://test/", transport=httpx.MockTransport(handle)) as c:
            assert (await DirectServo(c).enable())["enabled"]
    asyncio.run(exercise())


def test_fused_fix_during_odometry_disagreement():
    from robot_utils.frontend.slam.lidar import estimate
    a = scene()
    state = dict(run_id="live", session="live", epoch=1, state="running", slip_risk=True, tilt_rad=[0,0],
                 localized=True, overlap=.95, t=1., map_from_odom=np.eye(4).tolist(), revision=1)
    m = dict(epoch=1, t=1., odom=[0.,0.,0.])
    assert not estimate(state, m, a.hazards, a.floor, a, 3.).predicted
    state.update(localized=False)
    with pytest.raises(Refused, match="slip"):
        estimate(state, m, a.hazards, a.floor, a, 3.)


def test_servo_speed_and_dispatch_reprojection():
    from robot_utils.frontend.slam.lidar import motion_window, at_servo
    horizon, reserve = motion_window(dict(max_speed=.30, max_accel=.5, max_jerk=2., max_distance=3.))
    assert horizon > .30 * .85 + reserve
    s = scene()
    s.hazards = np.array([[1.,0.]])
    a = at_servo(s, dict(estimator=dict(reset_id=1), latest=dict(t=s.stamp+.15, x=.045, y=0., theta=0.)))
    assert a.hazards[0,0] == pytest.approx(.955)
    _, path, yaw = local_window(np.linspace([0.,0.],[3.,0.],151), a.pose, 0, horizon)
    assert a.check(path, speed=.30) == .30
    g = reference(a, path, yaw, 2)
    Curve(**g["curve"]).reference(a.odom, path[-1], 1, 3)

@pytest.mark.parametrize("radius", [1., -1.5, 2.])
def test_broad_turn_keeps_speed(radius):
    from robot_utils.frontend.slam.lidar import motion_window, REFRESH
    sim = Sim(Caps(.3, .8, .5, 1.5, 2., 6.))
    horizon, _ = motion_window(dict(max_speed=.3, max_accel=.5, max_jerk=2., max_distance=3.))
    r = abs(radius)
    a = np.linspace(0, math.pi / 2, round(r * math.pi / .04) + 1)
    route = np.vstack([np.c_[np.arange(0., 1., .02), np.zeros(50)],
                       np.c_[1 + r * np.sin(a), r * (1 - np.cos(a))],
                       np.c_[np.full(50, 1 + r), r + np.arange(1, 51) * .02]])
    route[:, 1] *= np.sign(radius)
    i = due = 0
    speeds, rates, errors = [], [], []
    for tick in range(1500):
        if tick >= due and math.dist((sim.x, sim.y), route[-1]) > .035:
            s = scene(sim.x, sim.y, sim.th)
            s.floor = np.mgrid[.25:1.1:.045, -.6:.6:.045].reshape(2, -1).T
            i, path, yaw = local_window(route, s.pose, i, horizon)
            limit = s.check(path, speed=.3)
            g = reference(s, path, yaw, 1 if tick else None)
            curve = Curve(**g["curve"]).reference(s.odom, path[-1], 1, 3)
            m = Motion(limit, .8, .5, 1.5, 2., 6., mode="independent", pos_tol=.015)
            goal = Goal(*path[-1], yaw, m, 1, curve)
            if tick:
                sim.servo.continue_curve(goal, s.odom)
            else:
                sim.servo.set_goal(goal)
            due = tick + round(REFRESH / .02) + tick % 4
        sim.step()
        if not sim.servo.active:
            break
        if 1 < sim.x and abs(sim.y) < r:
            speeds.append(math.hypot(sim.prev.vx, sim.prev.vy))
            rates.append(sim.prev.w)
            errors.append(abs(math.hypot(sim.x - 1, sim.y - radius) - r))
    assert not sim.bad and sim.servo.result["result"] == "reached"
    assert min(speeds) > .27 and max(errors) < .02
    assert np.std(rates) < .06
