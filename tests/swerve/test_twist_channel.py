"""The swerve's twist channel (the fast path for POST /command): RUT1 packets, the session (hello / lease / bye),
the same checks and telemetry as the HTTP route, the 0.25 s command timeout. Simulated SPARKs, real uvicorn."""
import math
import os
import shutil
import socket
import tempfile
import threading
import time

import pytest
import uvicorn

from helpers import waiter
from robot_utils.nodes.common import fastpath as F
from robot_utils.nodes.swerve import constants as c
from robot_utils.nodes.swerve.client import SwerveClient
from robot_utils.nodes.swerve.node import FIELDS, SwerveNode
from robot_utils.nodes.swerve.server import create_app
from robot_utils.nodes.swerve.sim import start_sim, stop_sim
from robot_utils.nodes.swerve.twist_client import TwistClient, TwistError

wait_for = waiter(2.0, 0.005)


# -- packets ------------------------------------------------------------------------------------------------

def test_twist_packet_layout_is_the_contract():
    assert F.TWIST.format == "<4sBBHIId3d" and F.TWIST_SIZE == 48
    b = F.pack_twist(7, 42, (0.25, -0.5, 1.5), t_send=3.0)
    assert len(b) == 48 and b[:4] == b"RUT1" and b[4] == 1 and b[5] == F.MODE_TWIST
    assert int.from_bytes(b[8:12], "little") == 7 and int.from_bytes(b[12:16], "little") == 42
    t = F.unpack_twist(b)
    assert t == F.Twist(F.MODE_TWIST, 0, 7, 42, 3.0, 0.25, -0.5, 1.5)        # float64: exact
    assert F.unpack_twist(F.pack_twist(1, 2, (0, 0, 1), F.MODE_STEER)).mode == F.MODE_STEER


@pytest.mark.parametrize("buf,reason", [(b"RUT1" + bytes(40), "size"), (b"XXXX" + bytes(44), "magic"),
                                        (b"RUT1\x02" + bytes(43), "version"),
                                        (F.pack_command(1, 1), "size")])
def test_twist_packet_refusals(buf, reason):
    with pytest.raises(F.PacketError) as e:
        F.unpack_twist(buf)
    assert e.value.reason == reason


def test_nack_ack_messages():
    assert F.decode_control(F.encode_control(F.nack(3, 409, "not enabled"))) == {
        "type": "nack", "seq": 3, "status": 409, "reason": "not enabled"}
    assert F.decode_control(F.encode_control(F.ack(4))) == {"type": "ack", "seq": 4}


# -- the channel on a real node ---------------------------------------------------------------------------

@pytest.fixture
def rig():
    d = tempfile.mkdtemp(prefix="rutw")        # short: macOS limits a Unix socket path to ~104 bytes
    sims, iface = start_sim()
    node = SwerveNode(iface, twist_socket=os.path.join(d, "sw.twist.sock"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(node), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    wait_for(lambda: server.started, 10)
    wait_for(lambda: node.status == "running", 10)
    http = SwerveClient(f"http://127.0.0.1:{port}")
    clients = []

    def client(name="pytest"):
        tc = TwistClient(node.twist_channel.path, client=name)
        clients.append(tc)
        return tc
    yield node, http, client, sims
    for tc in clients:
        tc.close()
    http.close()
    server.should_exit = True
    t.join(10)
    stop_sim(sims, iface)
    shutil.rmtree(d, ignore_errors=True)


def latest(node):
    return dict(zip(FIELDS, node.hub.recent(1, "tick")[0]))


def replies(tc, n=1, timeout=1.0):
    """Wait for ``n`` more nacks / acks / a bye on ``tc``."""
    seen = tc.nacks
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        tc.poll()
        if tc.nacks >= seen + n or tc.closed_reason:
            return
        time.sleep(0.002)


def test_state_names_the_socket_and_hello_needs_the_lease(rig):
    node, http, client, _ = rig
    ch = http.state()["twist_channel"]
    assert ch["socket"] == node.twist_channel.path and ch["open"] and ch["session"] is None
    assert oct(os.stat(ch["socket"]).st_mode & 0o777) == "0o600"
    with pytest.raises(TwistError, match="needs the lease token"):
        client().open("")
    http.acquire("me")
    with pytest.raises(TwistError, match="wrong lease token"):
        client().open("nope")
    # a client that did not bind its socket gets no answer (counted)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    s.sendto(F.encode_control(F.hello(http.token, "x")), node.twist_channel.path)
    s.close()
    wait_for(lambda: node.twist_channel.bad.get("unbound") == 1)
    w = client().open(http.token, "me")
    assert w["lease_id"] == node.lease.info.lease_id and w["command_timeout"] == c.COMMAND_TIMEOUT
    assert w["stale_ms"] == c.COMMAND_TIMEOUT * 1e3 and w["limits"]["hard"]["max_speed"] == 2.0
    assert http.state()["twist_channel"]["session"]["client"] == "me"


def test_commands_drive_like_http_with_the_same_telemetry(rig):
    node, http, client, sims = rig
    http.acquire("me")
    tc = client()
    tc.open(http.token, "me")
    tc.send((0.2, 0.0, 0.0))                                # not enabled yet: refused like HTTP's 409
    replies(tc)
    assert tc.refusing["status"] == 409 and "not enabled" in tc.refusing["reason"]
    http.enable()
    for _ in range(10):
        assert tc.send((0.2, 0.0, 0.1))
        time.sleep(0.02)
    assert tc.refusing is None                              # the ack after the refusal
    wait_for(lambda: all(s.enabled for s in sims.values()))
    row = latest(node)
    assert row["req_vx"] == pytest.approx(0.2) and row["cmd_vx"] == pytest.approx(0.2)
    assert row["req_omega"] == pytest.approx(0.1) and row["cmd_source"] == 2 and row["cmd_seq"] == tc.seq
    assert row["motors_enabled"] == 1 and row["lease_id"] == node.lease.info.lease_id
    assert 0 <= row["cmd_age"] < 0.05
    st = http.state()
    assert st["command"]["source"] == "fast" and st["command"]["seq"] == tc.seq
    sess = st["twist_channel"]["session"]
    assert sess["counts"]["twists"] == 10 and sess["counts"]["nacks"] == 1 and sess["refused"] == {"409": 1}
    # soft limits clamp the same slot the same way
    http.set_limits(max_speed=0.1, max_omega=0.5)
    tc.send((0.6, 0.8, 2.0))
    wait_for(lambda: latest(node)["cmd_vx"] == pytest.approx(0.06))
    assert latest(node)["cmd_vy"] == pytest.approx(0.08) and latest(node)["cmd_omega"] == pytest.approx(0.5)
    assert latest(node)["req_vx"] == pytest.approx(0.6)
    # HTTP keeps working beside it, newest wins
    http.command(0.05, 0.0, 0.0, seq=9)
    wait_for(lambda: latest(node)["cmd_source"] == 1 and latest(node)["cmd_seq"] == 9)
    tc.send((0.07, 0.0, 0.0))
    wait_for(lambda: latest(node)["cmd_source"] == 2 and latest(node)["req_vx"] == pytest.approx(0.07))


def test_the_command_times_out_after_a_quarter_second_and_the_datagrams_keep_the_lease(rig):
    node, http, client, sims = rig
    http.acquire("me")
    http.enable()
    tc = client()
    tc.open(http.token)
    t_end = time.monotonic() + node.lease.heartbeat + 0.5      # longer than the lease heartbeat: no HTTP renew
    while time.monotonic() < t_end:
        tc.send((0.2, 0.0, 0.0))
        time.sleep(0.01)
    assert node.lease.held and latest(node)["motors_enabled"] == 1
    t_last = time.monotonic()
    wait_for(lambda: latest(node)["motors_enabled"] == 0)
    stopped = time.monotonic() - t_last
    assert c.COMMAND_TIMEOUT - 0.02 < stopped < c.COMMAND_TIMEOUT + 0.1
    assert math.isnan(latest(node)["cmd_vx"]) and latest(node)["enabled"] == 1
    wait_for(lambda: not any(s.enabled for s in sims.values()))
    tc.send((0.1, 0.0, 0.0))                                  # the session survives a timeout
    wait_for(lambda: latest(node)["motors_enabled"] == 1)


def test_a_lapsed_lease_closes_the_session(rig):
    node, http, client, _ = rig
    http.acquire("me")
    http.enable()
    tc = client()
    tc.open(http.token)
    tc.send((0.2, 0.0, 0.0))
    time.sleep(node.lease.heartbeat + 0.3)                    # nothing sent: the lease lapses
    replies(tc)
    assert tc.closed_reason == "the lease lapsed" and not tc.is_open and not tc.send((0.2, 0, 0))
    assert http.state()["twist_channel"]["session"] is None and not node.enabled


def test_release_closes_and_estop_disable_refuse(rig):
    node, http, client, _ = rig
    http.acquire("me")
    http.enable()
    tc = client()
    tc.open(http.token)
    http.estop("test")
    tc.send((0.2, 0.0, 0.0))
    replies(tc)
    assert tc.refusing["status"] == 409 and "e-stop" in tc.refusing["reason"] and tc.is_open
    http.clear_estop()
    tc.send((0.2, 0.0, 0.0))
    replies(tc)
    assert "not enabled" in tc.refusing["reason"]             # cleared, still disabled: as HTTP
    http.enable()
    tc.send((0.2, 0.0, 0.0))
    wait_for(lambda: latest(node)["motors_enabled"] == 1)
    http.disable()
    tc.send((0.2, 0.0, 0.0))
    replies(tc)
    assert "not enabled" in tc.refusing["reason"]
    http.release()
    replies(tc)
    assert tc.closed_reason == "the lease released"


def test_steer_bad_values_seq_address_and_session_checks(rig):
    node, http, client, _ = rig
    http.acquire("me")
    http.enable()
    tc = client()
    tc.open(http.token)
    d = (math.cos(0.5), math.sin(0.5), 0.0)
    tc.steer(d)
    wait_for(lambda: latest(node)["steer_vx"] == pytest.approx(d[0]))
    assert math.isnan(latest(node)[f"{c.MODULES[0].name}_drive_sp"])
    for bad, mode in (((math.nan, 0, 0), F.MODE_TWIST), ((0, 0, 0), F.MODE_STEER), ((0.1, 0, 0), 7)):
        tc.send(bad, mode)
        replies(tc)
        assert tc.refusing["status"] == 422
    s = node.twist_channel.session
    seq = tc.seq
    tc.sock.sendto(F.pack_twist(tc.session, seq, (0.3, 0, 0)), tc.path)          # not newer: dropped
    tc.sock.sendto(F.pack_twist(tc.session ^ 1, seq + 5, (0.3, 0, 0)), tc.path)  # another session
    other = client("other")
    other.sock = F.bind_dgram(other.local)
    other.sock.sendto(F.pack_twist(tc.session, seq + 9, (0.3, 0, 0)), tc.path)   # another address
    wait_for(lambda: s.dropped.get("old") == 1 and s.dropped.get("addr") == 1
             and node.twist_channel.bad.get("session") == 1)
    assert s.seq == seq and s.counts["steers"] == 1


def test_a_new_hello_replaces_and_bye_closes(rig):
    node, http, client, _ = rig
    http.acquire("me")
    http.enable()
    a, b = client("a"), client("b")
    a.open(http.token, "a")
    b.open(http.token, "b")
    replies(a)
    assert a.closed_reason == "replaced by a new session"
    assert node.twist_channel.session.client == "b"
    b.close()
    wait_for(lambda: node.twist_channel.session is None)
    assert any("bye from the client" in e["msg"] for e in http.state()["events"])
