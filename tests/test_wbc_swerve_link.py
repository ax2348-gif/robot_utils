"""The WBC's swerve link (wbc/links.py SwerveBase) against the real swerve node (virtual SPARKs), over the twist
channel and over HTTP: the same commanded twists in the swerve's telemetry, the same 0.25 s timeout, failures seen
the same way (failing_for), and the fallback to HTTP when the swerve node offers no channel."""
import math
import os
import shutil
import socket
import tempfile
import threading
import time

import numpy as np
import pytest
import uvicorn

from robot_utils.nodes.swerve import constants as c
from robot_utils.nodes.swerve.client import SwerveClient
from robot_utils.nodes.swerve.node import FIELDS, SwerveNode
from robot_utils.nodes.swerve.server import create_app
from robot_utils.nodes.swerve.sim import start_sim, stop_sim
from robot_utils.nodes.wbc.links import SwerveBase


def wait_for(pred, timeout=2.0, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(step)
    raise AssertionError("condition not met")


@pytest.fixture
def swerve(request):
    """(url, node): with a twist channel unless the test is parametrized with False (an older node)."""
    channel = getattr(request, "param", True)
    d = tempfile.mkdtemp(prefix="ruwl")
    sims, iface = start_sim()
    node = SwerveNode(iface, twist_socket=os.path.join(d, "sw.twist.sock") if channel else None)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(node), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    wait_for(lambda: server.started, 10)
    wait_for(lambda: node.status == "running", 10)
    yield f"http://127.0.0.1:{port}", node
    server.should_exit = True
    t.join(10)
    stop_sim(sims, iface)
    shutil.rmtree(d, ignore_errors=True)


def row(node):
    return dict(zip(FIELDS, node.hub.recent(1, "tick")[0]))


def drive(base, node, twists, dt=0.01):
    """Send each twist at 100 Hz; the swerve's requested twist (req_*) seen after each, once it lands."""
    seen = []
    for tw in twists:
        base.send(tw)
        time.sleep(dt)
        wait_for(lambda: tuple(row(node)[k] for k in ("req_vx", "req_vy", "req_omega")) == pytest.approx(tw))
        r = row(node)
        seen.append((r["req_vx"], r["req_vy"], r["req_omega"], r["cmd_vx"], r["cmd_vy"], r["cmd_omega"]))
    return seen


def run_link(url, node, transport):
    base = SwerveBase(url, transport=transport)
    base.open("wbc-test", 0.5, 1.0)
    twists = [(0.1 * math.sin(i / 7), 0.05 * math.cos(i / 5), 0.8 * math.sin(i / 3)) for i in range(40)]
    twists += [(0.9, 0.0, 2.0)]                                  # beyond the soft limits: clamped the same way
    seen = drive(base, node, twists)
    src = row(node)["cmd_source"]
    t_last = time.monotonic()
    wait_for(lambda: row(node)["motors_enabled"] == 0, 1.0)       # nothing more sent: the command times out
    stopped = time.monotonic() - t_last
    st = base.status()
    base.close(disable=True)
    wait_for(lambda: not node.lease.held)
    return seen, src, stopped, st


def test_datagram_and_http_command_the_same_twists_and_time_out_alike(swerve):
    url, node = swerve
    dg = run_link(url, node, None)
    http = run_link(url, node, "http")
    assert dg[3]["transport"] == "datagram" and dg[3]["transport_reason"] is None
    assert http[3]["transport"] == "http" and "ROBOT_UTILS_SWERVE_TRANSPORT" in http[3]["transport_reason"]
    assert dg[1] == 2 and http[1] == 1                            # cmd_source: fast / slow
    assert np.allclose(dg[0], http[0], rtol=0, atol=1e-12)            # same requested and applied twists, tick by tick
    assert dg[0][-1][3:] == pytest.approx((0.5, 0.0, 1.0))         # the WBC's caps as the soft limits, clamped
    for _, _, stopped, st in (dg, http):
        assert c.COMMAND_TIMEOUT - 0.02 < stopped < c.COMMAND_TIMEOUT + 0.1
        assert st["sent"] == 41 and st["errors"] == 0
    assert any("twist channel: session" in e["msg"] and "closed (bye from the client)" in e["msg"]
               for e in node.events.list())


@pytest.mark.parametrize("transport", [None, "http"])
def test_refusals_count_as_failing_on_both_paths(swerve, transport):
    url, node = swerve
    base = SwerveBase(url, transport=transport)
    base.open("wbc-test", 0.5, 1.0)
    base.send((0.1, 0.0, 0.0))
    wait_for(lambda: base.sent == 1)
    with SwerveClient(url) as other:
        other.estop("test", "pytest")                             # anyone: the swerve refuses commands (409)
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        base.send((0.1, 0.0, 0.0))
        time.sleep(0.01)
    wait_for(lambda: base.failing_for() > 0.25, 1.0)
    assert base.errors > 0 and "e-stop" in base.last_error
    base.close()


def test_a_lease_lost_under_the_link_fails_its_commands(swerve):
    url, node = swerve
    base = SwerveBase(url)
    base.open("wbc-test", 0.5, 1.0)
    base.send((0.1, 0.0, 0.0))
    node.lease._end("released")                                   # as a lapse would (the node's own callback)
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        base.send((0.1, 0.0, 0.0))
        time.sleep(0.01)
    assert base.failing_for() > 0.25 and "the lease released" in base.last_error
    base.close()


@pytest.mark.parametrize("swerve", [False], indirect=True)
def test_an_older_swerve_node_falls_back_to_http(swerve):
    url, node = swerve
    base = SwerveBase(url)
    base.open("wbc-test", 0.5, 1.0)
    st = base.status()
    assert st["transport"] == "http" and st["transport_reason"] == "the swerve node offers no twist channel"
    base.send((0.1, 0.0, 0.0))
    wait_for(lambda: row(node)["req_vx"] == pytest.approx(0.1) and row(node)["cmd_source"] == 1)
    base.close()


def test_mute_sends_nothing_more_on_the_datagram_path(swerve):
    url, node = swerve
    base = SwerveBase(url)
    base.open("wbc-test", 0.5, 1.0)
    base.send((0.1, 0.0, 0.0))
    wait_for(lambda: node.twist_channel.session is not None and node.twist_channel.session.counts["twists"] == 1)
    base.mute()
    base.send((0.2, 0.0, 0.0))
    time.sleep(0.05)
    assert node.twist_channel.session.counts["twists"] == 1 and base.sent == 1
    base.close()
