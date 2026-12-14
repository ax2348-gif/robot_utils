"""Drive the mounted node through the real proxy with a synthetic CPU-only robot."""

import time

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from robot_utils.frontend.client import Registry, create_client
from robot_utils.frontend.slam.mapping import Camera, Grid, Refused
from robot_utils.nodes.agent_interface.server import GoalIn, PlanCheckIn
from robot_utils.nodes.common.protocol import pack_record

URL = "/nodes/slam/"
HOST = "http://127.0.0.1:8189"


def calibration():
    def intr(k):
        return dict(width=640 * k, height=360 * k, fx=310 * k, fy=310 * k, cx=320 * k, cy=180 * k, distortion={})

    c, s = np.cos(0.32), np.sin(0.32)
    return dict(
        ready=True,
        base_calibration=dict(calibrated=True),
        color=intr(2),
        depth_grid=intr(1),
        base_to_color=[[0, -s, c, 0.14], [-1, 0, 0, 0.05], [0, -c, -s, 1], [0, 0, 0, 1]],
    )


class Sim:
    def __init__(self):
        self.cal = calibration()
        self.cam = Camera(self.cal)
        self.pose = [0.0, 0.0, 0.0]
        self.gid = self.stops = 0
        self.stamp = 100.0
        self.cap = 3.0
        self.epoch = 3
        self.block = self.timeout = self.latch = False
        self.result = "reached"
        self.sent = []
        self.paused = False
        self.pixel = [640, 600]
        z = np.divide(-1, self.cam.rays[..., 2], out=np.zeros((360, 640)), where=self.cam.rays[..., 2] < -0.25)
        self.depth = np.rint(z * 1000).astype("<u2")
        self.rgb = cv2.imencode(".jpg", np.full((720, 1280, 3), 95, np.uint8))[1].tobytes()

    async def __call__(self, req):
        path = req.url.path

        def reply(**kw):
            return httpx.Response(200, json=kw)

        if path == "/api/nodes":
            return reply(
                nodes=[dict(name=n, enabled=True) for n in ("estimator", "3d_perception", "agent_interface")]
            )
        assert req.headers["via"].startswith("1.1 ru-")
        if path == "/nodes/3d_perception/frame":
            assert req.url.params["color"] == req.url.params["depth"] == "true"
            self.stamp += 0.25
            h = dict(
                type="fused",
                mode="full",
                t_color=self.stamp,
                color=dict(offset=0, len=len(self.rgb)),
                depth=dict(width=640, height=360, dtype="<u2", units="mm", offset=len(self.rgb), len=460800),
            )
            return httpx.Response(200, content=pack_record(h, self.rgb + self.depth.tobytes()))
        if path == "/nodes/3d_perception/calibration":
            return reply(**self.cal)
        if path == "/nodes/estimator/pose_at":
            p = dict(
                t_query=self.stamp,
                t=self.stamp,
                x=self.pose[0],
                y=self.pose[1],
                theta=self.pose[2],
                vx=0,
                vy=0,
                omega=0,
                imu_ok=True,
                odom_ok=True,
            )
            return reply(poses=[p, p], reset_id=self.epoch)
        p = path.removeprefix("/nodes/agent_interface/")
        if p == "state":
            return reply(
                session=dict(id="session"),
                reset_id=self.epoch,
                pose_world=self.pose,
                pose_servo=dict(
                    enabled=True, status="idle", holder="agent_interface: Ink", goal=dict(goal_id=self.gid)
                ),
                chocked=False,
                covered=False,
                estop=dict(latched=False),
                anomaly=dict(pushing=False),
                goals={},
                latch=self.latch,
                caps=dict(max_distance=self.cap, max_speed=0.1, max_rotation=3.2),
            )
        if p == "arms":
            return reply(arms=["arm_left"])
        if p == "arms/arm_left/geometry":
            return reply(
                which="measured",
                boxes=[
                    dict(center=dict(base=[0.1, 0, 0.8]), size_m=[0.2, 0.1, 0.3], axes_base=np.eye(3).tolist())
                ],
            )
        if p == "look":
            return reply(snapshot="s1", moving=False, pose_world=self.pose)
        check = dict(checked=True, obstacle_points_in_path=int(self.block), snapshot_age_s=0.2, warnings=[])
        if p == "plan/check":
            self.checked = PlanCheckIn.model_validate_json(req.content)
            return reply(check=check)
        if p == "goal":
            goal = GoalIn.model_validate_json(req.content)
            assert goal.frame == "global" and goal.reflex and goal.speed <= 0.08
            self.gid += 1
            self.sent.append(goal)
            if self.timeout:
                raise httpx.ReadTimeout("lost acknowledgement")
            self.pose = [goal.x, goal.y, goal.theta]
            return reply(goal_id=self.gid, reflex=dict(on=True), check=check)
        if p == f"goals/{self.gid}/wait":
            if self.paused:
                import asyncio

                await asyncio.sleep(0.02)
            return reply(goal_id=self.gid, done=not self.paused, result=dict(result=self.result))
        if p == "stop":
            self.stops += 1
            self.paused = False
            return reply(status="braking")
        raise AssertionError(path)


def fake_app(sim):
    return create_client(
        "http://robot.invalid",
        Registry(client_nodes=[dict(name="slam", kind="slam")]),
        transport=httpx.MockTransport(sim),
    )


@pytest.fixture
def rig(monkeypatch, request):
    sim = Sim()
    from robot_utils.frontend.slam import server

    old = server.Mapper

    def prepared(path):
        m = old(path)
        m.grid.base.fill(0)  # Previously covered floor, including the near blind strip.
        if getattr(request, "param", None) == "obstacle":
            m.grid.base[160:201, 226:230] = 100
        return m

    monkeypatch.setattr(server, "Mapper", prepared)
    with TestClient(fake_app(sim), base_url=HOST) as client:
        yield client, sim


def preview(c, view="rgb", pixel=(640, 600)):
    r = c.post(URL + "observe", json={})
    assert r.status_code == 200, r.text[:200]
    d = r.json()
    r = c.post(URL + "preview", json=dict(view=view, pixel=pixel, stamp=d["stamp"]))
    assert r.status_code == 200, r.text[:200]
    p = r.json()
    assert d["bev"] != p["bev"] and d["rgb"] != p["rgb"] and len(p["path_m"]) > 2
    return r


def wait(c):
    for _ in range(300):
        d = c.get(URL + "state").json()
        if not d["busy"]:
            return d
        time.sleep(0.01)
    pytest.fail("run did not finish")


@pytest.mark.parametrize("view,pixel", [("rgb", (640, 600)), ("bev", (250, 209))])
def test_one_shot(rig, view, pixel):
    c, s = rig
    assert c.get(URL).status_code == 200
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409
    r = preview(c, view, pixel)
    assert s.gid == 0
    assert c.post(URL + "run", json={"confirm": True, "path": []}).status_code == 422
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409
    status = wait(c)
    assert status["status"] == "reached", status
    assert np.allclose([s.pose[:2]], r.json()["path_m"][-1])
    assert s.gid == 1


def test_stale_tab_and_stop(rig):
    c, s = rig
    tag = preview(c).headers["etag"]
    preview(c)
    for h in ({"Origin": HOST}, {"If-Match": tag}):
        assert c.post(URL + "run", json={"confirm": True}, headers=h).status_code == 409
    c.post(URL + "stop")
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409
    assert not s.gid


@pytest.mark.parametrize("reason", ["block", "moved", "latch", "epoch", "timeout", "aborted", "goal", "depth"])
def test_fail_closed(rig, reason):
    c, s = rig
    preview(c)
    if reason == "moved":
        s.pose[0] += 0.2
    elif reason == "epoch":
        s.epoch += 1
    elif reason == "aborted":
        s.result = "aborted"
    elif reason == "goal":
        s.gid += 1
    elif reason == "depth":
        s.depth[230:350, 300:340] = 1200
    else:
        setattr(s, reason, True)
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    status = wait(c)
    assert status["status"] == "interrupted", status
    assert len(s.sent) == int(reason in ("timeout", "aborted"))
    assert s.stops == int(reason in ("timeout", "aborted"))
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409


def test_expiry(rig, monkeypatch):
    from robot_utils.frontend.slam import server

    c, s = rig
    monkeypatch.setattr(server, "TTL", 0.05)
    tag = preview(c).headers["etag"]
    time.sleep(0.1)
    assert c.post(URL + "run", json={"confirm": True}, headers={"If-Match": tag}).status_code == 409
    assert not s.sent


def test_grid_around_block():
    grid = Grid(np.zeros((180, 180), np.int8), np.array([-3.0, -3.0]), 0.04)
    grid.base[71:81, 92:99] = 100
    grid.update([])
    path = grid.plan(np.array([0.0, 0.0]), np.array([1.8, 0.0]), 0.37)
    assert abs(path[:, 1]).max() > 0.5
    assert all(grid.check(a, b, 0.37) and np.linalg.norm(b - a) <= 0.021 for a, b in zip(path, path[1:]))
    grid.base[:, 90] = -1
    grid.update([])
    with pytest.raises(Refused):
        grid.plan(path[0], path[-1], 0.37)


def test_survey_and_locked_previews_cannot_move(rig):
    c, s = rig
    s.latch = {"why": "held"}
    tag = preview(c)
    assert not tag.json()["runnable"] and "etag" not in tag.headers
    s.latch = False
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409
    view = c.post(URL + "observe", json={"survey": True}).json()
    assert c.post(URL + "preview", json=dict(view="bev", pixel=[250, 209], stamp=view["stamp"])).status_code == 409
    assert s.gid == 0


def test_stop_during_route(rig):
    c, s = rig
    s.paused = True
    preview(c)
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    for _ in range(200):
        if s.gid:
            break
        time.sleep(0.01)
    assert s.gid == 1
    assert c.post(URL + "stop").status_code == 200
    assert wait(c)["status"] == "interrupted"
    assert s.gid == 1 and s.stops >= 1


def test_preview_replacement_and_refresh(rig):
    c, s = rig
    r = preview(c)
    click = dict(view="bev", stamp=r.json()["stamp"], pixel=[240, 200])
    new = c.post(URL + "preview", json=click)
    assert new.status_code == 200
    assert c.post(URL + "run", headers={"If-Match": r.headers["etag"]}, json={"confirm": True}).status_code == 409
    assert c.post(URL + "observe", json={}).status_code == 200
    assert (
        c.post(URL + "run", headers={"If-Match": new.headers["etag"]}, json={"confirm": True}).status_code == 409
    )
    assert c.post(URL + "preview", json=click).status_code == 409
    assert s.gid == 0


def test_floor_projection_and_rejection():
    s = Sim()
    z = s.depth * 0.001
    x, y = s.cam.floor_click(s.pixel, z)
    assert np.linalg.norm(s.cam.project(np.array([[x, y, 0]]))[0] - s.pixel) < 2
    for invalid in [(10, 2), (-1, 0), (1280, 720)]:
        with pytest.raises(Refused):
            s.cam.floor_click(invalid, z)
    with pytest.raises(Refused):
        s.cam.floor_click(s.pixel, z * 0.65)


@pytest.mark.parametrize("rig", ["obstacle"], indirect=True)
def test_one_spline_preserves_pose_and_preview(rig):
    c, s = rig
    s.pose = [1.0, 2.0, 0.35]
    view = c.post(URL + "observe", json={}).json()
    click = dict(view="bev", pixel=[250, 209], stamp=view["stamp"], heading_rad=1.4, mode="independent")
    response = c.post(URL + "preview", json=click)
    assert response.status_code == 200, response.text[:150]
    plan = response.json()
    assert plan["curved"] and plan["rotation_mode"] == "independent"
    assert np.all(np.diff(plan["spread_m"]) > 0) and not plan["noise"]["calibrated"]
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    assert wait(c)["status"] == "reached"
    (goal,) = s.sent
    from robot_utils.frontend.slam.registration import rot

    assert np.allclose(goal.curve.xy, np.array(plan["path_m"]) @ rot(0.35) + [1.0, 2.0])
    assert goal.theta == pytest.approx(1.75) and goal.mode == "independent"
    assert goal.curve.reset_id == s.epoch
    assert goal.curve == s.checked.curve


def test_long_route_requires_operator_caps(rig):
    c, s = rig
    r = preview(c, "bev", (330, 209))
    assert r.json()["distance_m"] > 4 and not r.json()["runnable"] and "etag" not in r.headers
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409
    s.cap = 8.0
    r = preview(c, "bev", (330, 209))
    assert r.json()["runnable"] and r.json()["spread_m"][-1] > 0.15
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    assert wait(c)["status"] == "reached"
    (goal,) = s.sent
    assert len(goal.curve.xy) > 200


def test_drift_budget_blocks_nominally_clear_passage():
    from robot_utils.frontend.slam.trajectory import NOISE, spline

    grid = Grid(np.zeros((200, 200), np.int8), np.array([-1.0, -4.0]), 0.04)
    grid.base[:, 140] = 100
    grid.update([])
    a, b = np.zeros(2), np.array([4.1, 0.0])
    assert grid.check(a, b, 0.37)
    assert not grid.clear_path(spline([a, b], 1 / 3), 0.37, 0)
    assert NOISE.spread(3.0, 1.0) > NOISE.spread(3.0, 0) > NOISE.spread(1.0, 0)
    with pytest.raises(Refused, match="drift"):
        grid.plan(a, b, 0.37)


def test_mount_check_and_unobservable_yaw():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from robot_utils.frontend.slam.consistency import compare, floor_check
    from robot_utils.frontend.slam.registration import tf

    s = Sim()
    f = SimpleNamespace(z=s.depth * 0.001, camera=s.cam)
    assert floor_check(f)["status"] == "consistent"
    old = s.cam.rays.copy()
    s.cam.rays = old @ Rotation.from_euler("x", 3, degrees=True).as_matrix().T
    assert floor_check(f)["status"] == "mismatch"
    s.cam.rays = old @ Rotation.from_euler("z", 20, degrees=True).as_matrix().T
    assert floor_check(f)["status"] == "consistent"  # yaw is invisible to the plane
    rng = np.random.default_rng(1)
    xy = rng.uniform([0.8, -1.25], [2.8, 1.25], (700, 2))
    normals = rng.uniform(-np.pi, np.pi, 700)
    a = np.c_[xy, rng.uniform(0.2, 1.5, 700), np.cos(normals), np.sin(normals), np.zeros(700)]
    delta = np.array([0.28, 0.0, 0.0])
    b = tf(a, -delta)
    assert compare(a, b, delta)["status"] == "consistent"
    yaw = [0.0, 0.0, np.deg2rad(20)]
    assert compare(tf(a, yaw), tf(b, yaw), delta)["status"] == "mismatch"
    assert compare(a[:5], b[:5], delta)["status"] == "inconclusive"


def test_mismatch_aborts_and_prevents_next_run(rig, monkeypatch):
    from robot_utils.frontend.slam.consistency import MotionCheck

    c, s = rig
    s.paused = True
    preview(c)

    def fail_on_move(self, frame):
        if frame.odom[0] > 0.2:
            self.failure = "simulated discrepancy"
            self.last = {"status": "mismatch"}

    monkeypatch.setattr(MotionCheck, "add", fail_on_move)
    assert c.post(URL + "run", json={"confirm": True}).status_code == 202
    status = wait(c)
    assert status["status"] == "interrupted" and s.stops == 1 and s.gid == 1
    assert status["health"]["blocked"] == "simulated discrepancy"
    view = c.post(URL + "observe", json={}).json()
    r = c.post(URL + "preview", json=dict(view="rgb", pixel=s.pixel, stamp=view["stamp"]))
    assert r.status_code == 409 and "discrepancy" in r.text
    assert c.post(URL + "run", json={"confirm": True}).status_code == 409


def test_jump_requires_reseed_and_no_fallback_on_failed_match(monkeypatch):
    from robot_utils.frontend.slam import mapping

    s = Sim()
    m = mapping.Mapper(None)
    m.reference = object()

    def observe(t, d, ok=True, seed=None):
        m.scans.clear()
        monkeypatch.setattr(mapping, "localize", lambda *_: [ok, 0.9, 0.3, 0.8, 0.5, 5, d, 0.0, 0.0])
        m.add(mapping.Frame(t, np.zeros(3), 1, None, s.depth * 0.001, s.cam, time.monotonic()), seed)
        return m.trusted

    assert observe(1, 0)
    assert not observe(2, 0, False)
    assert not observe(3, 0.24) and m.reseed_required
    assert not observe(4, 0)
    assert observe(5, 0.24, seed=[0.24, 0, 0])


def test_history_projects_into_current_frame(monkeypatch):
    from robot_utils.frontend.slam import mapping
    from robot_utils.frontend.slam.registration import tf, rel, voxel

    s = Sim()
    m = mapping.Mapper(None)
    m.reference = object()
    world = np.array([[2.0, 1.0, 0.5, 1.0, 0.0, 0.0]])
    scans = []

    def capture(ref, window, pose):
        scans.append(window)
        return [0, 0.0, 0.0, 0.0, 0.0, 0.0, *pose]

    monkeypatch.setattr(mapping, "localize", capture)
    for t, pose in enumerate([np.zeros(3), np.array([0.25, 0.12, 0.53])]):
        expected = tf(world, rel(pose, np.zeros(3)))
        monkeypatch.setattr(mapping, "scan", lambda *a: (expected, None))
        m.add(mapping.Frame(t, pose, 1, None, s.depth * 0.001, s.cam, time.monotonic()))
    np.testing.assert_allclose(scans[-1], voxel(expected))


def test_slam_common_assets(rig):
    c, _ = rig
    html = c.get(URL).text
    assert 'data-page="slam"' in html and 'id="band"' in html
    assert "RU.estopButton" in html and "../agent_interface/estop" in html
    assert "RU.stateBand" in html and 'id="rgbHint"' in html
    assert "RU.estopButton" in c.get(URL + "common/ui.js").text
    assert ".ru-estop" in c.get(URL + "common/ui.css").text
    assert c.get(URL + "meta").json()["endpoints"]["state"] == "state"
