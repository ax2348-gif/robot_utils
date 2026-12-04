"""The swerve node reopens a lost adapter on its own (2026-12-04: the kernel disabled the slcan CANable's USB port on
link errors, "EMI?", during teleop; the loop died on ENODEV, the cached bus kept the dead fd and only a node restart
reconnected). Now: the loop closes the bus on an OSError, the node's watcher rebuilds the drive, ending disabled."""
import errno

import pytest

from helpers import waiter
from robot_utils.nodes.swerve import node as swerve_node
from robot_utils.nodes.swerve.node import SwerveNode
from robot_utils.nodes.swerve.sim import start_sim, stop_sim

wait_for = waiter(5.0, 0.01)


@pytest.fixture
def running(monkeypatch):
    monkeypatch.setattr(swerve_node, "RECONNECT_WATCH_S", 0.05)
    monkeypatch.setattr(swerve_node, "RECONNECT_RETRY_S", 0.2)
    sims, iface = start_sim()
    node = SwerveNode(iface)
    node.start()
    wait_for(lambda: node.status == "running", 10)
    yield node
    node.close()
    stop_sim(sims, iface)


def unplug(drive, times=1):
    """The adapter vanishes under the drive: its next writes fail like the dead ttyACM did (ENODEV)."""
    t = drive.bus._transport
    left = [times]
    real = t.send

    def send(frame):
        if left[0] > 0:
            left[0] -= 1
            raise OSError(errno.ENODEV, "No such device")
        return real(frame)
    t.send = send


def test_a_lost_adapter_is_reopened_and_the_node_ends_disabled(running):
    node = running
    tok, _ = node.acquire("test")
    node.enable(tok)
    old = node.drive
    old_bus = old.bus
    unplug(old)
    node.drive.drive(0.1, 0.0, 0.0)                       # a command makes the loop send
    wait_for(lambda: node.reconnects == 1 and node.status == "running", 10)
    assert node.drive is not old and node.drive.bus is not old_bus
    assert not old_bus._running                           # the dead bus was closed (no receive thread left)
    assert node.drive.bus._running
    assert node.enabled is False                          # never resumes on its own
    st = node.state()
    assert st["reconnects"] == 1 and st["state"] == "running"
    tok, _ = node.acquire("test")                         # (the test's lease lapsed meanwhile: no heartbeats here)
    node.enable(tok)                                      # the holder enables again; it drives
    wait_for(lambda: (node.command(tok, twist=(0.1, 0.0, 0.0)) or True) and node.drive.tick_enabled, 5)


def test_reset_works_on_a_dead_adapter(running):
    node = running
    tok, _ = node.acquire("test")
    old = node.drive
    unplug(old, times=10**9)                               # never comes back on this transport
    old.drive(0.1, 0.0, 0.0)
    wait_for(lambda: old.error is not None, 5)
    try:
        node.renew(tok)
    except Exception:  # noqa: BLE001 - lapsed while waiting (no heartbeats here)
        tok, _ = node.acquire("test")
    node.reset(tok)                                        # tolerates the dead port, opens a fresh bus
    assert node.status == "running" and node.drive is not old


def test_a_software_error_is_not_reconnected(running):
    node = running
    d = node.drive

    def boom(drive):
        raise RuntimeError("a bug, not the adapter")
    d.pre_tick = boom
    wait_for(lambda: d.error is not None, 5)
    import time
    time.sleep(0.4)
    assert node.status == "error" and node.reconnects == 0 and node.drive is d


def test_state_route_carries_reconnects(running):
    from robot_utils.nodes.swerve.server import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(running, start=False)) as c:
        d = c.get("/state").json()
    assert d["reconnects"] == 0 and d["state"] == "running"
