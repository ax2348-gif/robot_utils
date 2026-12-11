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

    def send(self, base, armed, arm_seq):
        self.sent += 1
        FakeLink.log.append(("send", None if base is None else dict(base), armed, arm_seq))

    def state(self):
        return {"enabled": True, "armed": True, "parts": ["base"]}

    def stop(self):
        FakeLink.log.append(("stop",))

    def close(self):
        pass


@pytest.fixture
def drive(tmp_path):
    FakeLink.log, FakeLink.refuse = [], None
    p = tmp_path / "remote.yaml"
    dr.save_config(p, dr.DriveConfig(auto_drive=True, controller="ctl"))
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
    assert d2.doc()["config"] == {"auto_drive": True, "controller": "ik_wbc", "max_speed": 0.5, "max_omega": 0.5}
    for bad in ({"max_speed": 5}, {"max_omega": 0}, {"auto_drive": "yes"}, {"nope": 1}, {"controller": " "}):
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
    cfg = dr.DriveConfig(max_speed=0.3, max_omega=0.5)
    v = dr.velocity({"vx": 1.0, "vy": -1.0, "wz": 1.0}, cfg)
    assert math.hypot(v["vx"], v["vy"]) == pytest.approx(0.3) and v["vx"] == pytest.approx(-v["vy"])
    assert v["omega"] == 0.5 and v["ttl"] == dr.TTL_S and v["ttl"] > dr.REPEAT_S
