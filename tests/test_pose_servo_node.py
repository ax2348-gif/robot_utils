"""Pose servo end to end: simulated swerve node + estimator (odometry only: the fake camera's IMU
never rotates) + pose servo, real servers. Constraints are re-checked on the twists the servo
reports as accepted by the swerve node."""
import math
import threading
import time

import httpx
import pytest

from helpers import serve, wait_for
from robot_utils.nodes.common.client import NodeClient
from robot_utils.nodes.estimator.node import EstimatorNode
from robot_utils.nodes.estimator.server import create_app as estimator_app
from robot_utils.nodes.pose_servo.node import FIELDS, PERIOD, PoseServoNode
from robot_utils.nodes.pose_servo.planner import Caps, Cmd, check_step, within
from robot_utils.nodes.pose_servo.server import create_app as servo_app

NO_IMU = {"require_imu": False}


def stop(srv, t):
    srv.should_exit = True
    t.join(10)


class Recorder:
    """Collects the pose servo's stream rows in a thread."""

    def __init__(self, url):
        self.rows, self.stop = [], threading.Event()
        self.t = threading.Thread(target=self._run, args=(url,), daemon=True)
        self.t.start()

    def _run(self, url):
        try:
            with NodeClient(url) as c:
                for _, rows in c.rows("/stream"):
                    for r in rows:
                        self.rows.append({n: float(r[n]) for n in FIELDS})
                    if self.stop.is_set():
                        return
        except Exception:        # the server went away at teardown
            pass


@pytest.fixture
def stack():
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as swerve_app
    from robot_utils.nodes.swerve.sim import start_sim, stop_sim

    sims, iface = start_sim()
    sw = SwerveNode(iface)
    sw_url, sw_srv, sw_t = serve(swerve_app(sw))
    wait_for(lambda: sw.status == "running", 10)
    est = EstimatorNode(sw_url, None)
    est_url, est_srv, est_t = serve(estimator_app(est))
    node = PoseServoNode(sw_url, est_url)
    url, srv, t = serve(servo_app(node))
    wait_for(lambda: httpx.get(url + "/state").json()["estimator"]["health"] in
             ("ok", "estimator heading is not IMU-fused (require_imu)"), 15)
    out = {"url": url, "swerve": sw_url, "est": est_url, "node": node, "est_server": (est_srv, est_t)}
    yield out
    stop(srv, t)
    if not out.get("est_stopped"):
        stop(est_srv, est_t)
    stop(sw_srv, sw_t)
    stop_sim(sims, iface)


def post(url, path, body=None):
    return httpx.post(url + path, json=body if body is not None else {}, timeout=5)


def state(stack):
    return httpx.get(stack["url"] + "/state").json()


def vx(stack):
    v = (state(stack)["latest"] or {}).get("vx")
    return 0.0 if v is None else v


def wait_result(stack, timeout=30):
    return wait_for(lambda: (g := state(stack)["goal"]) and g["result"] is not None and g, timeout, 0.05)


def check_sent(rows, caps: Caps):
    """Every accepted twist in order: the same checks as the planner's limiter, recomputed."""
    prev, n_sent, bad = Cmd(), 0, []
    for r in rows:
        if r["sent"] != 1.0:
            if r["status"] in (0.0, 1.0):
                prev = Cmd()            # idle / disabled: the swerve holds still
            continue
        c = Cmd(r["vx"], r["vy"], r["omega"], r["ax"], r["ay"], r["alpha"])
        v = within(check_step(prev, c, PERIOD), caps)
        if v:
            bad.append((r["t"], v))
        prev, n_sent = c, n_sent + 1
    return n_sent, bad


def test_enable_goal_reached_and_constraints_hold(stack):
    url = stack["url"]
    r = post(url, "/enable", {"client": "test", "config": NO_IMU})
    assert r.status_code == 200, r.text
    sw = httpx.get(stack["swerve"] + "/state").json()
    assert sw["lease"]["holder"].startswith("pose_servo") and sw["enabled"]
    assert sw["limits"]["soft"] == {"max_speed": 0.3, "max_omega": 0.8}
    rec = Recorder(url)
    p0 = httpx.get(stack["est"] + "/pose").json()
    g = post(url, "/goal", {"x": 0.4, "y": 0.2, "theta": 0.6})        # local by default
    assert g.status_code == 200, g.text
    res = wait_result(stack)
    assert res["result"] == "reached", res
    time.sleep(0.3)
    p = httpx.get(stack["est"] + "/pose").json()
    c, s = math.cos(p0["theta"]), math.sin(p0["theta"])
    gx, gy = p0["x"] + c * 0.4 - s * 0.2, p0["y"] + s * 0.4 + c * 0.2
    assert math.hypot(p["x"] - gx, p["y"] - gy) < 0.03, (p, gx, gy)
    assert abs(p["theta"] - (p0["theta"] + 0.6)) < 0.05
    rec.stop.set()
    n, bad = check_sent(rec.rows, Caps())
    assert n > 50 and not bad, bad[:5]
    st = state(stack)
    assert st["status"] == "idle" and st["violations"] == 0
    assert st["loop_hz"] > 40


def test_align_holds_wheels_for_a_unit_twist_with_drives_coasting(stack):
    """POST /align while idle: the swerve gets steer-only commands for that unit twist (drive motors off), the state
    reports when aligned; a goal ends it; it refuses while a goal runs and when disabled."""
    import math as _m
    url = stack["url"]
    assert post(url, "/align", {"twist": [1, 0, 0]}).status_code == 409                    # not enabled
    assert post(url, "/enable", {"client": "test", "config": NO_IMU}).status_code == 200
    a = post(url, "/align", {"twist": [0.0, 0.0, 3.0]})                                    # a turn in place
    assert a.status_code == 200 and a.json()["twist"] == [0.0, 0.0, 1.0]
    st = wait_for(lambda: (s := state(stack))["align"]["aligned"] and s, 5)
    sw = httpx.get(stack["swerve"] + "/state").json()["latest"]
    assert sw["steer_omega"] == 1.0 and sw["motors_enabled"] == 1
    for name in ("FL", "FR", "RR", "RL"):
        assert _m.isnan(sw[f"{name}_drive_sp"]) if sw[f"{name}_drive_sp"] is not None else True
    # a new direction is not aligned until the swerve reports its steer twist (it used to read the old one's at once)
    assert post(url, "/align", {"twist": [1, 0, 0]}).status_code == 200
    assert not state(stack)["align"]["aligned"]
    wait_for(lambda: state(stack)["align"]["aligned"], 5)
    assert post(url, "/align", {"twist": [0, 0, 0]}).status_code == 422                    # no direction
    g = post(url, "/goal", {"x": 0.1})
    assert g.status_code == 200 and state(stack)["align"]["twist"] is None                # a goal ends it
    assert post(url, "/align", {"twist": [1, 0, 0]}).status_code == 409                    # not while moving
    wait_result(stack)
    wait_for(lambda: state(stack)["status"] == "idle", 5)
    assert post(url, "/align", {"twist": [0.6, -0.8, 0.0]}).json()["twist"] == [0.6, -0.8, 0.0]
    assert httpx.delete(url + "/align").json()["twist"] is None
    post(url, "/disable")


def test_requires_imu_by_default_and_rejects_bad_goals(stack):
    url = stack["url"]
    assert post(url, "/goal", {"x": 0.1}).status_code == 409                   # not enabled
    assert post(url, "/enable", {"client": "t"}).status_code == 200
    r = post(url, "/goal", {"x": 0.1})
    assert r.status_code == 503 and "IMU" in r.json()["detail"]
    assert post(url, "/enable", {}).status_code == 409                           # already enabled
    assert post(url, "/disable").status_code == 200
    assert post(url, "/enable", {"config": {"require_imu": False, "max_distance": 1.0}}).status_code == 200
    r = post(url, "/goal", {"x": 1.2})
    assert r.status_code == 422 and "max_distance" in r.json()["detail"]
    assert post(url, "/goal", {"theta": 3.5}).status_code == 422                 # local, literal > max_rotation (pi)
    r = post(url, "/goal", {"x": 0.1, "speed": 0.5})
    assert r.status_code == 422 and "max_speed" in r.json()["detail"]
    assert post(url, "/goal", {"x": 0.1, "bogus": 1}).status_code == 422
    for raw in (b'{"theta": NaN}', b'{"x": Infinity}', b'{"x": 0.1, "speed": NaN}'):      # non-finite: refused
        r = httpx.post(url + "/goal", content=raw, headers={"Content-Type": "application/json"}, timeout=5)
        assert r.status_code == 422, raw
    assert post(url, "/config", {"max_speed": 2.5}).status_code == 422
    # global: shortest turn (theta = current + 2 pi - 0.1 is a -0.1 rad turn)
    th = state(stack)["latest"]["theta"]
    r = post(url, "/goal", {"frame": "global", "x": state(stack)["latest"]["x"], "y": state(stack)["latest"]["y"],
                             "theta": th + 2 * math.pi - 0.1})
    assert r.status_code == 200 and r.json()["rotation"] == pytest.approx(-0.1, abs=0.01)
    assert wait_result(stack)["result"] == "reached"


def test_goal_replaced_mid_motion_and_stop(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    rec = Recorder(url)
    post(url, "/goal", {"x": 0.8})
    wait_for(lambda: vx(stack) > 0.2, 10)
    r = post(url, "/goal", {"x": -0.3, "y": 0.3, "theta": -0.5})                # behind: brakes, reverses
    assert r.status_code == 200
    first = r.json()["goal_id"]
    wait_for(lambda: vx(stack) < 0, 10)
    post(url, "/goal", {"x": 0.8})
    wait_for(lambda: vx(stack) > 0.15, 10)
    assert post(url, "/stop").status_code == 200
    res = wait_result(stack)
    assert res["result"] == "stopped" and res["goal_id"] == first + 1
    wait_for(lambda: state(stack)["status"] == "idle", 5)
    rec.stop.set()
    n, bad = check_sent(rec.rows, Caps())
    assert n > 50 and not bad, bad[:5]
    assert state(stack)["enabled"]


def test_estimator_reset_aborts_and_brakes(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    rec = Recorder(url)
    post(url, "/goal", {"x": 1.0})
    wait_for(lambda: vx(stack) > 0.2, 10)
    post(stack["est"], "/reset", {})
    res = wait_result(stack, 5)
    assert res["result"] == "aborted" and "reset" in res["reason"], res
    wait_for(lambda: state(stack)["status"] == "idle", 5)
    rec.stop.set()
    n, bad = check_sent(rec.rows, Caps())
    assert not bad, bad[:5]
    braking = [r for r in rec.rows if r["status"] == 4.0]
    assert braking and braking[-1]["vx"] < braking[0]["vx"]                     # braked, did not jump to 0
    assert state(stack)["enabled"]


def test_estimator_lost_aborts(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    post(url, "/goal", {"x": 1.0})
    wait_for(lambda: vx(stack) > 0.1, 10)
    stop(*stack["est_server"])
    stack["est_stopped"] = True
    res = wait_result(stack, 5)
    assert res["result"] == "aborted" and "stale" in res["reason"], res
    wait_for(lambda: state(stack)["status"] == "idle", 5)
    assert post(url, "/goal", {"x": 0.1}).status_code == 503


def test_disable_is_immediate_and_releases(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    post(url, "/goal", {"x": 1.0})
    wait_for(lambda: vx(stack) > 0.2, 10)
    assert post(url, "/disable").status_code == 200
    st = state(stack)
    assert st["status"] == "disabled" and st["goal"]["result"] == "aborted"
    sw = wait_for(lambda: (s := httpx.get(stack["swerve"] + "/state").json()) and not s["lease"]["held"] and s, 3)
    assert not sw["enabled"]
    # someone else can take the swerve now
    assert httpx.post(stack["swerve"] + "/lease", json={"client": "other"}).status_code == 200


def test_swerve_lease_taken_away_disables(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    time.sleep(0.4)
    httpx.post(stack["swerve"] + "/estop", json={"reason": "test", "source": "pytest"})
    wait_for(lambda: state(stack)["status"] == "disabled", 3)
    assert "e-stop" in state(stack)["disabled_reason"]


def test_estop_forwards(stack):
    url = stack["url"]
    post(url, "/enable", {"client": "t", "config": NO_IMU})
    r = post(url, "/estop", {"reason": "button"})
    assert r.status_code == 200 and r.json()["forwarded"]
    sw = httpx.get(stack["swerve"] + "/state").json()
    assert sw["estop"]["latched"] and "pose_servo" in sw["estop"]["reason"]
    assert state(stack)["status"] == "disabled"
    assert post(url, "/enable", {}).status_code == 409                           # swerve e-stop latched


def test_page_and_meta(stack):
    with NodeClient(stack["url"]) as c:
        meta = c.get("/meta")
        assert meta["name"] == "pose_servo" and meta["actuated"] is True
        page = c.http.get("/").text
        assert 'src="common/ui.js"' in page and 'api("/' not in page and 'rows("/' not in page
        cfg = c.get("/config")
        assert cfg["config"]["max_distance"] == 3.0 and cfg["hard"]["steer_rate"] == pytest.approx(4 * math.pi)


def test_static_friction_options(stack):
    url = stack["url"]
    r = post(url, "/enable", {"client": "t", "config": {"require_imu": False, "min_wheel_speed": 0.1, "stall_s": 5}})
    assert r.status_code == 200 and r.json()["config"]["min_wheel_speed"] == 0.1
    assert post(url, "/config", {"min_wheel_speed": 0.5}).status_code == 422
    r = post(url, "/goal", {"theta": 0.3, "min_wheel_speed": 0.0, "stall_s": 0})
    assert r.status_code == 200 and r.json()["motion"]["min_wheel_speed"] == 0.0
    assert wait_result(stack)["result"] == "reached"
    with NodeClient(stack["url"]) as c:
        assert "boost" in c.get("/fields")["fields"]


def test_estimator_health_judges_the_pose_age_not_only_arrival():
    """A backlogged stream delivers old poses at full rate: arrival-based staleness stayed ok while the loop closed
    on old poses (code review 2026-11-21). A non-finite pose is refused too."""
    from robot_utils.nodes.pose_servo.node import EST_POSE_STALE_S
    n = PoseServoNode(None, None)
    import dataclasses
    n.config = dataclasses.replace(n.config, require_imu=False)
    now = 1000.0
    n.est.rx = now                                                   # it just arrived ...
    n.est.row = {"x": 0.0, "y": 0.0, "theta": 0.0, "t": now - 0.05, "odom_ok": 1.0}
    assert n.estimator_health(now) is None
    n.est.row["t"] = now - EST_POSE_STALE_S - 0.1                     # ... but the pose is old
    assert "old" in n.estimator_health(now)
    n.est.row["t"], n.est.row["theta"] = now - 0.05, math.nan
    assert "not finite" in n.estimator_health(now)


def test_same_direction_is_scale_free_and_needs_both():
    from robot_utils.nodes.pose_servo.node import _same_direction
    assert _same_direction((1, 0, 0), (0.3, 0, 0)) and _same_direction((0.6, -0.8, 0), (1.2, -1.6, 0))
    assert not _same_direction((1, 0, 0), (0, 1, 0)) and not _same_direction((1, 0, 0), (-1, 0, 0))
    assert not _same_direction(None, (1, 0, 0)) and not _same_direction((0, 0, 0), (1, 0, 0))

def test_navigation_stream(stack):
    url=stack["url"]
    post(url,"/enable",{"client":"slam_navigation","config":NO_IMU}).raise_for_status()
    def goal(previous=None,wrong=False):
        s=state(stack)
        x,y,th=[s["latest"][k] for k in ("x","y","theta")]
        pts=[[x+.02*i,y] for i in range(14)]
        return post(url,"/goal",dict(frame="global",x=x+.26,y=y,theta=th,
             curve=dict(reset_id=s["estimator"]["reset_id"],xy=pts,stream_t=time.monotonic(),
             previous_goal=previous,lease_id=s["swerve_lease_id"]+int(wrong)),speed=.08))
    wait_for(lambda: state(stack)["latest"]["x"] is not None,3)
    assert not goal(wrong=True).is_success
    g=goal()
    assert g.is_success,g.text
    gid=g.json()["goal_id"]
    time.sleep(.6)
    r=goal(gid)
    assert r.is_success and r.json()["goal_id"]==gid,r.text
    assert "expired" in wait_result(stack,6)["reason"]
    assert not goal(gid).is_success
