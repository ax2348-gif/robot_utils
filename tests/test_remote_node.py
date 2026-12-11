"""The remote node (nodes/remote): the owner thread against a fake device (a pipe as the input event node, a file as
hidraw, an injected grab), the sysfs lookup, the API. No Bluetooth, no /dev/input."""
import math
import os
import struct
import time

import pytest
from fastapi.testclient import TestClient

from robot_utils.nodes.remote import clutch as cl
from robot_utils.nodes.remote import node as rn
from robot_utils.nodes.remote.server import create_app

EV = struct.Struct("llHHi")


def key(value, code=304):
    return EV.pack(1, 0, rn.EV_KEY, code, value) + EV.pack(1, 0, 0, 0, 0)       # the key event, then EV_SYN


def wait_for(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError("timed out")


class FakeRemote:
    """A pipe for the input device (closing its write end = the device is gone) and a file for hidraw."""

    def __init__(self, tmp_path):
        self.r, self.w = os.pipe()
        self.hidraw = tmp_path / "hidraw"
        self.hidraw.write_bytes(b"")
        self.present = True
        self.grabs = []
        self.firmware = rn.FIRMWARE
        self.q0, self.held = [32767, 0, 0, 0], False      # what the kernel holds at the session's start

    def read(self, fd):
        return (None if self.q0 is None else list(self.q0)), self.held

    def find(self, name):
        if not self.present:
            return None
        return {"event": f"/dev/fd/{self.r}", "hidraw": str(self.hidraw), "address": "b8:7b:4d:18:b2:22",
                "firmware": self.firmware}

    def press(self, value):
        os.write(self.w, key(value))

    def gone(self):
        self.present = False
        os.close(self.w)

    def reports(self):
        data = self.hidraw.read_bytes()
        return [data[i:i + 5] for i in range(0, len(data), 5)]


@pytest.fixture
def remote(tmp_path):
    fake = FakeRemote(tmp_path)
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None)
    node.start()
    yield node, fake
    node.close()


def words(fake):
    return [struct.unpack("<I", r[1:5])[0] & ((1 << 26) - 1) for r in fake.reports() if r[0] == rn.OUT_REPORT]


def masks(fake):
    return [w & 0x1FFFFFF for w in words(fake) if not w & rn.STATUS]


def seqs(fake):
    return [struct.unpack("<I", r[1:5])[0] >> 26 for r in fake.reports() if r[0] == rn.OUT_REPORT]


def interiors(fake):
    names = {v: k for k, v in rn.INNER.items()}
    return [names[(w >> 4) & 7] for w in words(fake) if w & rn.STATUS]


def test_connects_grabs_and_writes_the_grid(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    st = node.state()
    assert st["state"] == "connected" and st["device"]["writable"] and st["device"]["address"] == "b8:7b:4d:18:b2:22"
    assert len(fake.grabs) == 1                                    # the input device held exclusively
    wait_for(lambda: words(fake) == [rn.status_word(rn.BORDER_NODE, "off")])   # on connect: the node holds it


def test_presses_move_the_echo_dot_row_major(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    node.set_grid(echo=True)                                       # the debug pixels mode
    wait_for(lambda: masks(fake) == [0])
    for _ in range(3):
        fake.press(1)
        fake.press(0)
    wait_for(lambda: node.state()["button"]["releases"] == 3)
    st = node.state()
    assert st["button"]["presses"] == 3 and not st["button"]["pressed"]
    assert st["grid"]["cursor"] == 2 and st["grid"]["pixels"] == [0, 0, 1] + [0] * 22
    wait_for(lambda: masks(fake)[-1] == 1 << 2)
    assert masks(fake) == [0, 1 << 0, 1 << 1, 1 << 2]              # one write per press, the dot one pixel on
    assert len(words(fake)) == 5                                   # + the connect's status: releases write nothing
    assert [k["value"] for k in st["keys"]] == [1, 0] * 3 and all(k["code"] == 304 for k in st["keys"])


def test_the_dot_wraps_after_the_last_pixel(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    node.set_grid(echo=True)
    for _ in range(rn.PIXELS + 1):
        fake.press(1)
        fake.press(0)
    wait_for(lambda: node.state()["button"]["presses"] == rn.PIXELS + 1)
    assert node.state()["grid"]["cursor"] == 0 and node.state()["grid"]["mask"] == 1


def test_toggle_set_clear_and_echo_off(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    node.set_grid(toggle=0)
    node.set_grid(toggle=24)
    wait_for(lambda: masks(fake)[-1] == (1 | 1 << 24))
    node.set_grid(echo=False)
    fake.press(1)
    fake.press(0)
    wait_for(lambda: node.state()["button"]["presses"] == 1)
    assert node.state()["grid"]["mask"] == (1 | 1 << 24)            # echo off: a press leaves the grid alone
    node.set_grid(clear=True)
    wait_for(lambda: masks(fake)[-1] == 0)
    with pytest.raises(ValueError):
        node.set_grid(toggle=25)
    with pytest.raises(ValueError):
        node.set_grid(mask=1 << 25)


def test_link_loss_is_one_event_and_it_reconnects(tmp_path):
    fake = FakeRemote(tmp_path)
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        fake.press(1)
        wait_for(lambda: node.state()["button"]["pressed"])
        fake.gone()
        wait_for(lambda: not node.state()["link"]["connected"])
        st = node.state()
        assert st["link"]["losses"] == 1 and st["state"] == "waiting for AtomRemote"
        assert not st["button"]["pressed"]                         # a lost link is never a held button
        assert any("LINK LOST" in e["msg"] for e in st["events"])
        fake.r, fake.w = os.pipe()                                 # back (a new device node)
        fake.present = True
        wait_for(lambda: node.state()["link"]["connected"])
        assert node.state()["link"]["connects"] == 2 and len(fake.grabs) == 2
    finally:
        node.close()


def test_find_device_from_sysfs(tmp_path):
    sysr = tmp_path / "sys"
    ev = sysr / "class/input/event5/device"
    ev.mkdir(parents=True)
    (ev / "name").write_text("AtomRemote\n")
    (ev / "uniq").write_text("b8:7b:4d:18:b2:22\n")
    (ev / "id").mkdir()
    (ev / "id" / "version").write_text("0004\n")
    other = sysr / "class/input/event1/device"
    other.mkdir(parents=True)
    (other / "name").write_text("vc4-hdmi-0\n")
    (other / "uniq").write_text("\n")
    hr = sysr / "class/hidraw/hidraw0/device"
    hr.mkdir(parents=True)
    (hr / "uevent").write_text("DRIVER=hid-generic\nHID_NAME=AtomRemote\n")
    assert rn.find_device("AtomRemote", str(sysr), "/dev") == {
        "event": "/dev/input/event5", "hidraw": "/dev/hidraw0", "address": "b8:7b:4d:18:b2:22", "firmware": 4}
    assert rn.find_device("Other", str(sysr), "/dev") is None


def test_api(tmp_path):
    fake = FakeRemote(tmp_path)
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None)
    with TestClient(create_app(node)) as c:
        wait_for(lambda: c.get("/state").json()["link"]["connected"])
        assert c.get("/meta").json()["kind"] == "remote" and not c.get("/meta").json()["actuated"]
        assert c.post("/grid", json={"toggle": 12}).json()["grid"]["pixels"][12] == 1
        assert c.post("/grid", json={"mask": 3, "echo": False}).json()["grid"]["mask"] == 3
        assert c.post("/grid", json={"toggle": 99}).status_code == 422
        assert c.post("/grid", json={"display": "status"}).json()["grid"]["display"] == "status"
        assert c.post("/grid", json={"display": "rainbow"}).status_code == 422
        assert "LED grid" in c.get("/").text


def abs_ev(code, value):
    return EV.pack(1, 0, rn.EV_ABS, code, value) + EV.pack(1, 0, 0, 0, 0)


def test_writes_are_numbered_and_the_echo_times_them(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    for _ in range(3):
        fake.press(1)
        fake.press(0)
    wait_for(lambda: len(seqs(fake)) == 7)
    assert seqs(fake) == [1, 2, 3, 4, 5, 6, 7]                     # the connect write, then each press and release
    assert node.state()["latency"]["in_flight"] == 7
    os.write(fake.w, abs_ev(rn.ABS_ECHO, 5))                       # the remote applied write 5 (1-4 superseded)
    wait_for(lambda: node.state()["latency"]["echo_seq"] == 5)
    lat = node.state()["latency"]
    assert lat["n"] == 1 and lat["in_flight"] == 2 and lat["in_flight_max"] == 7 and lat["last_ms"] >= 0


def quat_ev(q):
    return b"".join(EV.pack(1, 0, rn.EV_ABS, code, round(v * 32767)) for code, v in zip(rn.ABS_QUAT, q)) + \
        EV.pack(1, 0, 0, 0, 0)


def axis_angle(axis, deg):
    a = math.radians(deg) / 2
    n = math.sqrt(sum(v * v for v in axis))
    return (math.cos(a),) + tuple(math.sin(a) * v / n for v in axis)


def test_orientation_is_raw(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    assert rn.orientation((1, 0, 0, 0))["gravity"] == (0, 0, -1)    # level: down along -z (world z up)
    os.write(fake.w, quat_ev(axis_angle((0, 0, 1), 90)))
    wait_for(lambda: abs(node.state()["orientation"]["yaw"] - math.pi / 2) < 1e-3)
    fake.press(1)                                                  # a press changes nothing in the raw orientation
    wait_for(lambda: node.state()["button"]["presses"] == 1)
    o = node.state()["orientation"]
    assert abs(o["yaw"] - math.pi / 2) < 1e-3 and "yaw_rel" not in o


# poses to engage at: level, face down (the Atom's own resting frame), tilted on two axes, turned
POSES = [(1, 0, 0, 0), axis_angle((1, 0, 0), 180), cl.qmul(axis_angle((0, 0, 1), 130), axis_angle((1, 2, 0), 35)),
         cl.qmul(axis_angle((0.3, -1, 0.2), 70), axis_angle((1, 0, 0), 180)), axis_angle((0, 0, 1), -170)]


@pytest.mark.parametrize("q0", POSES)
def test_engaging_without_moving_commands_exactly_nothing(q0):
    c = cl.Clutch()
    assert c.command(q0) is None                                   # disengaged: no command, not a zero one
    c.engage(q0)
    cmd = c.command(q0)
    assert (cmd["vx"], cmd["vy"], cmd["wz"]) == (0.0, 0.0, 0.0)
    assert all(abs(v) < 1e-9 for v in cmd["angles"].values())     # not just inside the deadband: no motion at all
    c.release()
    assert c.command(q0) is None


@pytest.mark.parametrize("q0", POSES)
def test_each_axis_from_the_motion_since_engagement(q0):
    c = cl.Clutch()
    c.engage(q0)
    f = cl.rotate(q0, cl.FORWARD)
    h = math.atan2(f[1], f[0])
    fwd, left = (math.cos(h), math.sin(h), 0), (-math.sin(h), math.cos(h), 0)

    def after(axis, deg):                                          # a world-frame turn applied after engagement
        return c.command(cl.qmul(axis_angle(axis, deg), q0))
    tip = after(left, 15)                                          # forward edge down
    assert tip["vx"] > 0.4 and abs(tip["vy"]) < 1e-6 and abs(tip["wz"]) < 1e-6
    assert after(left, -15)["vx"] < -0.4
    side = after(fwd, 15)                                          # right side down: strafe right (vy < 0)
    assert side["vy"] < -0.4 and abs(side["vx"]) < 1e-6 and abs(side["wz"]) < 1e-6
    turn = after((0, 0, 1), 30)                                    # counter-clockwise from above
    assert turn["wz"] > 0.4 and abs(turn["vx"]) < 1e-6 and abs(turn["vy"]) < 1e-6
    assert after((0, 0, 1), 90)["wz"] == 1.0 and after(left, 40)["vx"] == 1.0       # saturates
    small = after(left, 3)                                         # inside the deadband
    assert small["vx"] == 0.0 and small["angles"]["tilt_fwd"] > 0


def test_the_node_engages_at_the_press_report_and_releases(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    q0 = cl.qmul(axis_angle((0, 0, 1), 60), axis_angle((1, 0, 0), 170))
    assert node.state()["clutch"] == {"engaged": False, "command": None}
    # the press and its report's orientation in one frame: the clutch takes that frame's orientation
    os.write(fake.w, EV.pack(1, 0, rn.EV_KEY, 304, 1) + quat_ev(q0))
    wait_for(lambda: node.state()["clutch"]["engaged"])
    cmd = node.state()["clutch"]["command"]
    assert (cmd["vx"], cmd["vy"], cmd["wz"]) == (0.0, 0.0, 0.0)
    os.write(fake.w, quat_ev(cl.qmul(axis_angle((0, 0, 1), 30), q0)))
    wait_for(lambda: node.state()["clutch"]["command"]["wz"] > 0.4)
    fake.press(0)
    wait_for(lambda: not node.state()["clutch"]["engaged"])
    assert node.state()["clutch"]["command"] is None
    fake.press(1)                                                  # engaged again, then the link drops
    wait_for(lambda: node.state()["clutch"]["engaged"])
    assert node.state()["clutch"]["command"]["wz"] == 0.0          # re-engaging where it is: no jump
    fake.gone()
    wait_for(lambda: not node.state()["link"]["connected"])
    assert node.state()["clutch"] == {"engaged": False, "command": None}


class FakeDrive:
    """What the node reads of drive.Drive: the config's auto_drive, this press's outcome; on_change wakes the node."""

    def __init__(self, auto=True):
        self.cfg = type("C", (), {"auto_drive": auto})()
        self.outcomes, self.on_change, self.updates = {}, None, []

    def start(self):
        pass

    def close(self):
        pass

    def update(self, cmd, press):
        self.updates.append((cmd is not None, press))

    def press_outcome(self, press):
        return self.outcomes.get(press)

    def doc(self):
        return {}

    def set(self, press, what):
        self.outcomes[press] = what
        self.on_change()


@pytest.fixture
def driven(tmp_path):
    fake, drive = FakeRemote(tmp_path), FakeDrive()
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None, drive=drive)
    node.start()
    wait_for(lambda: node.state()["link"]["connected"])
    yield node, fake, drive
    node.close()


def test_status_answers_every_press_and_follows_the_drive_outcome(driven):
    node, fake, drive = driven
    fake.press(1)
    wait_for(lambda: interiors(fake)[-1:] == ["ack"])               # the press answered at once (white)
    drive.set(1, "starting")
    time.sleep(0.05)
    assert interiors(fake) == ["off", "ack"]                       # same look: no write
    drive.set(1, "driving")
    wait_for(lambda: interiors(fake)[-1] == "driving")
    n = len(words(fake))
    time.sleep(0.3)
    assert len(words(fake)) == n                                   # nothing changes: nothing written
    drive.set(1, "dropped")                                        # disarmed on the controller's side
    wait_for(lambda: interiors(fake)[-1] == "refused")
    fake.press(0)
    wait_for(lambda: interiors(fake)[-1] == "off")
    fake.press(1)                                                  # press 2: its own outcome, not press 1's
    wait_for(lambda: interiors(fake)[-1] == "ack" and len(interiors(fake)) == 6)
    drive.set(2, "refused")
    wait_for(lambda: interiors(fake)[-1] == "refused")
    assert all(w >> 0 & 3 == rn.BORDER_NODE for w in words(fake))


def test_auto_drive_off_is_white_and_a_clean_shutdown_says_no_node(tmp_path):
    fake, drive = FakeRemote(tmp_path), FakeDrive(auto=False)
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None, drive=drive)
    node.start()
    wait_for(lambda: node.state()["link"]["connected"])
    fake.press(1)
    wait_for(lambda: interiors(fake)[-1:] == ["ack"])
    drive.set(1, "driving")                                        # ignored: auto-drive is off
    time.sleep(0.05)
    assert interiors(fake)[-1] == "ack"
    node.close()
    assert words(fake)[-1] == rn.status_word(0, "off")             # no node: the firmware's blue border


def quat_ev(q):
    return b"".join(EV.pack(1, 0, rn.EV_ABS, c, round(v * 32767)) for c, v in zip(rn.ABS_QUAT, q)) + EV.pack(1, 0, 0, 0, 0)


def test_another_firmware_never_drives(tmp_path):
    """The remote reports another firmware version (its PnP ID): an error event, no command to the drive ever, a
    press shows the red X."""
    fake, drive = FakeRemote(tmp_path), FakeDrive()
    fake.firmware = rn.FIRMWARE - 1
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None, drive=drive)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        st = node.state()
        assert not st["device"]["firmware_ok"] and any(f"FIRMWARE v{rn.FIRMWARE - 1}" in e["msg"] for e in st["events"])
        fake.press(1)
        wait_for(lambda: interiors(fake)[-1:] == ["refused"])
        assert node.state()["clutch"]["engaged"] and drive.updates and not any(c for c, _ in drive.updates)
    finally:
        node.close()


def test_the_orientation_is_read_at_the_start_and_unknown_never_engages(tmp_path):
    """evdev reports changes only: the session reads the kernel's current values. Unreadable and not yet reported
    on every axis: a press does not engage (never against the placeholder)."""
    fake = FakeRemote(tmp_path)
    h = math.sqrt(0.5)
    fake.q0 = [round(h * 32767), 0, 0, round(h * 32767)]            # still, turned 90 deg: no events will come
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, press_grace=0, firmware=lambda a: None)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        assert abs(node.state()["orientation"]["yaw"] - math.pi / 2) < 1e-3
        fake.press(1)
        wait_for(lambda: node.state()["clutch"]["engaged"])
    finally:
        node.close()
    (tmp_path / "b").mkdir()
    fake2 = FakeRemote(tmp_path / "b")
    fake2.q0 = None                                                   # cannot be read
    drive = FakeDrive()
    node = rn.RemoteNode(find=fake2.find, grab=fake2.grabs.append, read=fake2.read, press_grace=0, drive=drive,
                         firmware=lambda a: None)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        fake2.press(1)
        wait_for(lambda: any("orientation is not known" in e["msg"] for e in node.state()["events"]))
        assert not node.state()["clutch"]["engaged"] and interiors(fake2)[-1] == "refused"
        assert not any(c for c, _ in drive.updates)                   # nothing to the drive
        fake2.press(0)
        os.write(fake2.w, quat_ev((1.0, 0.0, 0.0, 0.0)))              # every axis reported: known
        fake2.press(1)
        wait_for(lambda: node.state()["clutch"]["engaged"])
    finally:
        node.close()


@pytest.mark.parametrize("how", ["held_at_start", "first_report"])
def test_a_button_held_through_a_reconnect_is_not_a_press(tmp_path, how):
    """The button down when the session starts (the kernel's key state), or a key-down within the grace after it
    (the remote's first report after reconnecting): ignored, a red X, until released; the next press is a press."""
    fake, drive = FakeRemote(tmp_path), FakeDrive()
    fake.held = how == "held_at_start"
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, drive=drive, press_grace=0.5, firmware=lambda a: None)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        if how == "first_report":
            fake.press(1)                                             # at once: the held button's first report
        wait_for(lambda: interiors(fake)[-1:] == ["refused"])
        time.sleep(0.6)
        st = node.state()
        assert st["button"]["presses"] == 0 and not st["clutch"]["engaged"]
        assert not any(c for c, _ in drive.updates)
        fake.press(0)
        wait_for(lambda: interiors(fake)[-1] == "off")
        fake.press(1)                                                 # a real press, after the grace
        wait_for(lambda: node.state()["clutch"]["engaged"] and node.state()["button"]["presses"] == 1)
        assert interiors(fake)[-1] == "ack"
    finally:
        node.close()


def test_no_led_writes_never_drives(tmp_path):
    fake, drive = FakeRemote(tmp_path), FakeDrive()
    os.chmod(fake.hidraw, 0o444)                                      # the udev rule missing
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append, read=fake.read, drive=drive, press_grace=0, firmware=lambda a: None)
    node.start()
    try:
        wait_for(lambda: node.state()["link"]["connected"])
        assert not node.state()["device"]["writable"]
        fake.press(1)
        wait_for(lambda: node.state()["clutch"]["engaged"])
        time.sleep(0.05)
        assert drive.updates and not any(c for c, _ in drive.updates)
    finally:
        node.close()


@pytest.mark.parametrize("q0", POSES)
@pytest.mark.parametrize("order", ["pitch_then_yaw", "yaw_then_pitch"])
def test_angle_mode_tilt_turns_with_the_yaw_rate_mode_keeps_the_engagement_frame(q0, order):
    """Clutched, pitched forward by th, yawed by psi (either order; the pitch about the remote's own left at the
    time). Angle mode (follow_yaw): the tilt in the turned frame, so the body-frame command stays forward th.
    Rate mode: the tilt in the engagement frame, forward th cos psi and right -th sin psi."""
    th, psi = math.radians(12), math.radians(70)
    f = cl.rotate(q0, cl.FORWARD)
    h = math.atan2(f[1], f[0])
    left0 = (-math.sin(h), math.cos(h), 0.0)
    yaw = axis_angle((0, 0, 1), math.degrees(psi))
    if order == "pitch_then_yaw":
        q = cl.qmul(yaw, cl.qmul(axis_angle(left0, math.degrees(th)), q0))
    else:
        left1 = cl.rotate(yaw, left0)                          # the remote's left after the turn
        q = cl.qmul(axis_angle(left1, math.degrees(th)), cl.qmul(yaw, q0))
    a = cl.relative(q0, q, follow_yaw=True)
    assert a["yaw"] == pytest.approx(psi, abs=1e-6)
    assert a["tilt_fwd"] == pytest.approx(th, abs=1e-6) and a["tilt_right"] == pytest.approx(0.0, abs=1e-6)
    r = cl.relative(q0, q, follow_yaw=False)
    assert r["tilt_fwd"] == pytest.approx(th * math.cos(psi), abs=1e-3)
    assert r["tilt_right"] == pytest.approx(-th * math.sin(psi), abs=1e-3)
    c = cl.Clutch()
    c.engage(q0)
    assert c.command(q0, follow_yaw=True)["vx"] == 0.0 == c.command(q0)["vx"]   # still exactly zero at engagement


def test_the_live_firmware_version_over_dbus():
    """BlueZ's cached DeviceID keeps the kernel at the old version after a reflash: the PnP ID read live wins."""
    dev = "/org/bluez/hci0/dev_B8_7B_4D_18_B2_22"
    out = {("busctl", "--system", "tree", "--list", "org.bluez"): f"{dev}\n{dev}/service001e\n{dev}/service001e/char001f\n"
           f"{dev}/service0006/char0007\n",
           "uuid:" + dev + "/service001e/char001f": 's "00002a50-0000-1000-8000-00805f9b34fb"',
           "uuid:" + dev + "/service0006/char0007": 's "00002a05-0000-1000-8000-00805f9b34fb"',
           "read:" + dev + "/service001e/char001f": "ay 7 2 58 48 84 65 5 0"}

    def run(argv):
        if argv[2] == "tree":
            return out[tuple(argv)]
        return out[("uuid:" if argv[2] == "get-property" else "read:") + argv[4]]
    assert rn.live_firmware("b8:7b:4d:18:b2:22", run) == 5
    assert rn.live_firmware(None, run) is None
    assert rn.live_firmware("aa:bb:cc:dd:ee:ff", run) is None
