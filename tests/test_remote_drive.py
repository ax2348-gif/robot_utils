"""The remote's auto-drive (nodes/remote/drive.py): the clutch leases and enables the controller for the base alone,
arms with a new arm_seq per press, sends the command (repeated while still), and a release or a link loss disarms,
disables (the base coasts) and releases. A refused start refuses that press only. The config is durable."""
import math
import threading
import time

import pytest

from robot_utils.nodes.remote import drive as dr

ZERO = {"vx": 0.0, "vy": 0.0, "wz": 0.0}


def wait_for(cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.005)
    raise AssertionError("timed out")


class FakeLink:
    """Stands in for ControllerLink: records starts, datagrams, stops."""
    log: list = []
    refuse = None

    def __init__(self, target):
        self.target, self.arm_floor, self.sent = target, 7, 0
        self.lock = threading.Lock()

    def start(self):
        if FakeLink.refuse:
            raise RuntimeError(FakeLink.refuse)
        FakeLink.log.append(("start", self.target))

    yaw = 1.0

    def send(self, base, armed, arm_seq, heading=None):
        self.sent += 1
        FakeLink.log.append(("send", None if base is None else dict(base), armed, arm_seq,
                             None if heading is None else dict(heading)))

    def base_yaw(self):
        return FakeLink.yaw

    def state(self):
        return {"enabled": True, "armed": True, "parts": ["base"]}

    def stop(self):
        FakeLink.log.append(("stop",))

    def close(self):
        pass


@pytest.fixture
def drive(tmp_path):
    FakeLink.log, FakeLink.refuse, FakeLink.yaw = [], None, 1.0
    p = tmp_path / "remote.yaml"
    dr.save_config(p, dr.DriveConfig(auto_drive=True, controller="ctl", yaw_mode="rate"))
    d = dr.Drive(p, link_factory=FakeLink)
    d.start()
    yield d
    d.close()


def sends(kind=None):
    return [e for e in FakeLink.log if e[0] == "send"]


def test_press_starts_arms_and_drives_then_release_disarms_disables(drive):
    drive.update(ZERO, press=1)
    wait_for(lambda: len(sends()) >= 1)
    assert FakeLink.log[0] == ("start", "ctl") and drive.doc()["status"] == "driving"
    s = sends()[0]
    assert s[2] is True and s[3] == 8                        # armed above the session's floor (7)
    assert (s[1]["vx"], s[1]["vy"], s[1]["omega"]) == (0.0, 0.0, 0.0) and s[1]["frame"] == "base"
    drive.update({"vx": 1.0, "vy": 0.0, "wz": -0.5}, press=1)
    wait_for(lambda: sends()[-1][1]["vx"] == pytest.approx(0.3))
    assert sends()[-1][1]["omega"] == pytest.approx(-0.25) and sends()[-1][3] == 8
    n = len(sends())
    time.sleep(0.35)                                         # still remote: no events; the command repeats
    assert len(sends()) >= n + 2
    drive.update(None, press=1)                              # release (or link loss)
    wait_for(lambda: ("stop",) in FakeLink.log)
    last = sends()[-1]
    assert last[1] is None and last[2] is False              # armed: false before the disable
    assert drive.doc()["status"] == "idle" and drive.doc()["sent"] is None
    k = len(FakeLink.log)
    time.sleep(0.25)
    assert len(FakeLink.log) == k                            # nothing more after the release


def test_each_press_is_a_new_session_and_arming(drive):
    for press in (1, 2):
        drive.update(ZERO, press=press)
        wait_for(lambda: sum(e[0] == "start" for e in FakeLink.log) == press)
        wait_for(lambda: sends() and sends()[-1][2])
        drive.update(None, press=press)
        wait_for(lambda: sum(e == ("stop",) for e in FakeLink.log) == press)
    arms = sorted({e[3] for e in sends() if e[2]})
    assert arms == [8, 9]                                    # above the floor (7), and rising: a fresh arming each time


def test_a_refused_start_refuses_that_press_only(drive):
    FakeLink.refuse = "409: the swerve is leased by quest_teleop"
    drive.update(ZERO, press=1)
    wait_for(lambda: drive.doc()["status"] == "refused")
    assert "quest_teleop" in drive.doc()["reason"] and drive.doc()["refusals"] == 1
    time.sleep(0.3)
    assert drive.doc()["refusals"] == 1 and not sends()      # not retried within the press
    FakeLink.refuse = None
    drive.update(ZERO, press=2)                              # the next press tries again
    wait_for(lambda: drive.doc()["status"] == "driving")


def test_auto_drive_off_never_starts(drive):
    drive.set_config({"auto_drive": False})
    drive.update(ZERO, press=1)
    time.sleep(0.25)
    assert not FakeLink.log and drive.doc()["status"] == "off"


def test_config_is_durable_and_checked(tmp_path):
    p = tmp_path / "remote.yaml"
    d = dr.Drive(p, link_factory=FakeLink)
    assert d.doc()["config"]["auto_drive"] is False          # no file: defaults, auto-drive off
    d.set_config({"auto_drive": True, "max_speed": 0.5, "controller": "ik_wbc"})
    d2 = dr.Drive(p, link_factory=FakeLink)
    assert d2.doc()["config"] == {"auto_drive": True, "controller": "ik_wbc", "yaw_mode": "angle", "max_speed": 0.5,
                                  "max_omega": 0.5}                  # angle: the default
    for bad in ({"max_speed": 5}, {"max_omega": 0}, {"auto_drive": "yes"}, {"nope": 1}, {"controller": " "},
                {"yaw_mode": "spin"}):
        with pytest.raises(ValueError):
            d2.set_config(bad)
    assert dr.Drive(p, link_factory=FakeLink).doc()["config"]["max_speed"] == 0.5   # unchanged by the refusals


def test_a_config_from_before_the_rename_reads_the_new_names(tmp_path):
    """A remote.yaml written before the controllers' rename (ik_teleop, wbc) drives ik_wbc / qp_wbc."""
    p = tmp_path / "remote.yaml"
    for old, new in (("ik_teleop", "ik_wbc"), ("wbc", "qp_wbc"), ("http://bot/nodes/x", "http://bot/nodes/x")):
        p.write_text(f"auto_drive: true\ncontroller: {old}\n")
        assert dr.load_config(p).controller == new
    p.write_text("max_speed: 99\n")
    d3 = dr.Drive(p, link_factory=FakeLink)
    assert d3.doc()["config_error"] and d3.doc()["config"]["auto_drive"] is False    # a bad file: off, says why


def test_velocity_caps_the_translation_norm():
    cfg = dr.DriveConfig(max_speed=0.3, max_omega=0.5, yaw_mode="rate")
    v = dr.velocity({"vx": 1.0, "vy": -1.0, "wz": 1.0}, cfg)
    assert math.hypot(v["vx"], v["vy"]) == pytest.approx(0.3) and v["vx"] == pytest.approx(-v["vy"])
    assert v["omega"] == 0.5 and v["ttl"] == dr.TTL_S and v["ttl"] > dr.REPEAT_S
    assert dr.velocity({"vx": 0, "vy": 0, "wz": 1.0}, dr.DriveConfig())["omega"] == 0.0   # angle: the heading's


def turn(yaw):
    return {"vx": 0.0, "vy": 0.0, "wz": 0.0, "angles": {"yaw": dr.wrap(yaw), "tilt_fwd": 0.0, "tilt_right": 0.0}}


@pytest.fixture
def angle(drive):
    drive.set_config({"yaw_mode": "angle", "max_omega": 0.5})
    return drive


def headings():
    return [e[4] for e in sends() if e[2] and e[4] is not None]


def test_angle_mode_starts_at_the_robots_yaw_and_follows_the_turn(angle):
    FakeLink.yaw = 1.0
    angle.update(turn(0.0), press=1)
    wait_for(lambda: headings())
    h = headings()[0]
    assert h["yaw"] == 1.0 and h["omega"] == 0.0 and h["frame"] == "world"      # exactly the robot's yaw: no motion
    assert sends()[0][1]["omega"] == 0.0                                        # the velocity carries no yaw rate
    angle.update(turn(0.3), press=1)                                            # the remote turned 0.3 rad
    wait_for(lambda: abs(headings()[-1]["yaw"] - 1.3) < 1e-9, 3)                # reached, 1:1
    ys = [h["yaw"] for h in headings()]
    assert all(b >= a - 1e-12 for a, b in zip(ys, ys[1:]))                       # monotonic: no overshoot
    assert max(h["omega"] for h in headings()) <= 0.5 + 1e-9                     # never faster than max_omega
    t0 = len(headings())
    time.sleep(0.3)
    assert headings()[-1]["yaw"] == pytest.approx(1.3) and headings()[-1]["omega"] == 0.0 and len(headings()) > t0


def test_angle_mode_unwraps_a_turn_past_half_a_circle(angle):
    angle.update(turn(0.0), press=1)
    wait_for(lambda: headings())
    for k in range(1, 9):                                                       # 0.5 rad steps to 4 rad (> pi)
        angle.update(turn(0.5 * k), press=1)
        time.sleep(0.02)
    wait_for(lambda: abs(headings()[-1]["yaw"] - (1.0 + 4.0)) < 1e-6, 15)       # counted past +pi, never flipped
    assert angle.doc()["sent"]["turn_remote"] == pytest.approx(4.0)


def test_angle_mode_without_a_base_yaw_refuses_the_press(angle):
    FakeLink.yaw = None
    angle.update(turn(0.0), press=1)
    wait_for(lambda: ("stop",) in FakeLink.log)
    assert not headings() and angle.press_outcome(1) == "refused"
    FakeLink.yaw = 0.2
    angle.update(None, press=1)
    angle.update(turn(0.0), press=2)                                            # the next press tries again
    wait_for(lambda: headings() and headings()[-1]["yaw"] == 0.2)


def test_rate_mode_sends_no_heading(drive):
    drive.update({"vx": 0.0, "vy": 0.0, "wz": 1.0, "angles": {"yaw": 0.9}}, press=1)
    wait_for(lambda: sends())
    assert sends()[-1][4] is None and sends()[-1][1]["omega"] == pytest.approx(0.5)


def test_an_error_mid_press_ends_it_for_good(drive):
    """A failure in the drive loop (the controller restarting under the press): disarm, disable, release; the same
    press never starts again by itself."""
    drive.update(ZERO, press=1)
    wait_for(lambda: sends())
    real = FakeLink.send
    FakeLink.send = lambda self, *a, **k: (_ for _ in ()).throw(OSError("controller socket gone"))
    try:
        drive.update({"vx": 0.5, "vy": 0.0, "wz": 0.0}, press=1)
        wait_for(lambda: ("stop",) in FakeLink.log)
    finally:
        FakeLink.send = real
    n = sum(e[0] == "start" for e in FakeLink.log)
    time.sleep(0.35)                                          # the press still held: not restarted
    assert sum(e[0] == "start" for e in FakeLink.log) == n == 1 and drive.press_outcome(1) == "dropped"
    drive.update(None, press=1)
    drive.update(ZERO, press=2)                               # a new press starts again
    wait_for(lambda: sum(e[0] == "start" for e in FakeLink.log) == 2)


def test_auto_drive_off_mid_drive_ends_the_drive(drive):
    drive.update(ZERO, press=1)
    wait_for(lambda: drive.doc()["status"] == "driving")
    drive.set_config({"auto_drive": False})
    wait_for(lambda: ("stop",) in FakeLink.log)
    assert drive.doc()["status"] == "off" and drive.press_outcome(1) == "dropped"


def test_the_link_renews_its_lease_through_a_slow_enable(tmp_path):
    """The controller's client lease lasts 1 s and only datagrams renew it; an enable slower than that must not let it
    lapse (it would leave the controller enabled with nobody holding it)."""
    import threading as th
    from fastapi import FastAPI, Header
    from helpers import serve, stop as stop_srv
    app, log = FastAPI(), []

    @app.post("/lease")
    def lease(body: dict):
        log.append("lease")
        return {"token": "t", "heartbeat": 1.0}

    @app.post("/lease/renew")
    def renew(x_lease_token: str = Header(None)):
        log.append("renew")
        return {}

    @app.post("/enable")
    def enable(body: dict = None):
        time.sleep(1.5)
        log.append("enable")
        return {"parts": ["base"]}

    @app.post("/session")
    def session(body: dict = None):
        return {"session": 1, "udp_port": 9, "unix_socket": None, "arm_seq": 0}

    @app.post("/disable")
    def disable():
        log.append("disable")
        return {}

    @app.delete("/lease")
    def release(x_lease_token: str = Header(None)):
        log.append("release")
        return {}

    url, srv, t = serve(app)
    try:
        link = dr.ControllerLink(url)
        link.start()
        i_lease, i_enable = log.index("lease"), log.index("enable")
        assert log[i_lease:i_enable].count("renew") >= 4          # renewed through the 1.5 s enable
        link.stop()
        link.close()
        assert log[-2:] == ["disable", "release"]
        n = log.count("renew")
        time.sleep(0.6)
        assert log.count("renew") == n                            # the renewer stops with the link
    finally:
        stop_srv((srv, t))
