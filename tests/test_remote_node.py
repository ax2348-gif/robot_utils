"""The remote node (nodes/remote): the owner thread against a fake device (a pipe as the input event node, a file as
hidraw, an injected grab), the sysfs lookup, the API. No Bluetooth, no /dev/input."""
import os
import struct
import time

import pytest
from fastapi.testclient import TestClient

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

    def find(self, name):
        if not self.present:
            return None
        return {"event": f"/dev/fd/{self.r}", "hidraw": str(self.hidraw), "address": "b8:7b:4d:18:b2:22"}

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
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append)
    node.start()
    yield node, fake
    node.close()


def masks(fake):
    return [struct.unpack("<I", r[1:5])[0] for r in fake.reports() if r[0] == rn.OUT_REPORT]


def test_connects_grabs_and_writes_the_grid(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    st = node.state()
    assert st["state"] == "connected" and st["device"]["writable"] and st["device"]["address"] == "b8:7b:4d:18:b2:22"
    assert len(fake.grabs) == 1                                    # the input device held exclusively
    wait_for(lambda: masks(fake) == [0])                           # the grid as the node has it, on connect


def test_presses_move_the_echo_dot_row_major(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
    for _ in range(3):
        fake.press(1)
        fake.press(0)
    wait_for(lambda: node.state()["button"]["releases"] == 3)
    st = node.state()
    assert st["button"]["presses"] == 3 and not st["button"]["pressed"]
    assert st["grid"]["cursor"] == 2 and st["grid"]["pixels"] == [0, 0, 1] + [0] * 22
    wait_for(lambda: masks(fake)[-1] == 1 << 2)
    assert masks(fake) == [0, 1 << 0, 1 << 1, 1 << 2]              # one write per press, the dot one pixel on
    assert [k["value"] for k in st["keys"]] == [1, 0] * 3 and all(k["code"] == 304 for k in st["keys"])


def test_the_dot_wraps_after_the_last_pixel(remote):
    node, fake = remote
    wait_for(lambda: node.state()["link"]["connected"])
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
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append)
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
    other = sysr / "class/input/event1/device"
    other.mkdir(parents=True)
    (other / "name").write_text("vc4-hdmi-0\n")
    (other / "uniq").write_text("\n")
    hr = sysr / "class/hidraw/hidraw0/device"
    hr.mkdir(parents=True)
    (hr / "uevent").write_text("DRIVER=hid-generic\nHID_NAME=AtomRemote\n")
    assert rn.find_device("AtomRemote", str(sysr), "/dev") == {
        "event": "/dev/input/event5", "hidraw": "/dev/hidraw0", "address": "b8:7b:4d:18:b2:22"}
    assert rn.find_device("Other", str(sysr), "/dev") is None


def test_api(tmp_path):
    fake = FakeRemote(tmp_path)
    node = rn.RemoteNode(find=fake.find, grab=fake.grabs.append)
    with TestClient(create_app(node)) as c:
        wait_for(lambda: c.get("/state").json()["link"]["connected"])
        assert c.get("/meta").json()["kind"] == "remote" and not c.get("/meta").json()["actuated"]
        assert c.post("/grid", json={"toggle": 12}).json()["grid"]["pixels"][12] == 1
        assert c.post("/grid", json={"mask": 3, "echo": False}).json()["grid"]["mask"] == 3
        assert c.post("/grid", json={"toggle": 99}).status_code == 422
        assert "LED grid" in c.get("/").text
