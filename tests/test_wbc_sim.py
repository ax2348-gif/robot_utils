"""The WBC on the MuJoCo world, in real time, with the real nodes: the arm node on ``WorldArmBus`` (its HTTP API
and its internal joint channel), the swerve node on world-coupled SPARKs (its full CAN path), the estimator on the
swerve stream, and the WBC with its control loop in its own process (as on the robot). docs/wbc.md, docs/sim.md."""
import json
import math
import os
import socket
import tempfile
import time

import httpx
import numpy as np
import pytest

from helpers import serve, stop, waiter
from sim_helpers import make_world

SIM = "simwbc"
Q0 = (0.0, -0.6, -0.9, 0.0, 0.5, 0.0)
wait_for = waiter(20.0, 0.02)


@pytest.fixture
def world(tmp_path):
    from robot_utils.nodes.sim.node import SimNode
    w = make_world(time={"run": True}, components={"arm": {"start_q": list(Q0)}})
    node = SimNode(w, SIM, str(tmp_path / "scenes"))
    node.start()
    yield node
    node.close()


@pytest.mark.parametrize("arm_control", ["thread", "process"])
def test_whole_body_reach_in_the_sim_world(world, arm_control):
    from robot_utils.nodes.estimator.node import EstimatorNode
    from robot_utils.nodes.estimator.server import create_app as estimator_app
    from robot_utils.nodes.sim.backends.swerve import start_world_sim, stop_world_sim
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as swerve_app
    from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, fetch_urdf
    from robot_utils.nodes.wbc.proc_node import ProcNode
    from robot_utils.nodes.wbc.server import create_app as wbc_app
    sims, iface, coupler = start_world_sim(SIM)
    d = tempfile.mkdtemp(prefix="wbcs")                     # short: macOS limits socket paths to ~104 bytes
    sw = SwerveNode(iface, twist_socket=os.path.join(d, "sw.twist.sock"))   # the WBC drives it over the twist channel
    sw_url, sw_srv, sw_t = serve(swerve_app(sw))
    est = EstimatorNode(sw_url, None)
    est_url, est_srv, est_t = serve(estimator_app(est))
    from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
    from robot_utils.nodes.arm import config as C
    from robot_utils.nodes.arm.node import ArmNode
    from robot_utils.nodes.arm.server import create_app as arm_app
    from robot_utils.nodes.common.locks import LockStore
    from robot_utils.nodes.sim.backends.arm import WorldArmBus
    limits = joint_limits(load_cfg(C.PROFILES["soft"]))
    import functools
    from robot_utils.nodes.arm.proc_node import ProcNode as ArmProcNode
    # the arm node's control loop and bus in its own process (as on the robot) or a thread of its server process
    arm = (ArmProcNode if arm_control == "process" else ArmNode)(
        functools.partial(WorldArmBus, SIM, limits=limits), locks=LockStore(os.path.join(d, "locks")),
        joint_socket=os.path.join(d, "arm.joint.sock"))
    arm_url, arm_srv, arm_t = serve(arm_app(arm))
    urdf, _ = fetch_urdf("local")
    node = ProcNode(WbcModel(urdf, (EESpec(arm_limits=arm_config_limits()),)), arm=arm_url, swerve=sw_url,
                    estimator=est_url, udp_host="127.0.0.1", udp_port=0, unix_socket=d + "/t.sock",
                    arm_socket=d + "/arm.joint.sock",
                    # one process (one GIL) for the 1 kHz world and the other nodes, often beside other test runs:
                    # the arm's state packets arrive less regularly than from its own process on the Pi
                    config={"arm_stale": 0.3})
    url, srv, t = serve(wbc_app(node))
    try:
        wait_for(lambda: arm.state == "uninitialized")
        wait_for(lambda: sw.status == "running" and httpx.get(url + "/state").json()["estimator"]["health"] == "ok")
        tok = httpx.post(url + "/lease", json={"client": "sim"}).json()["token"]
        h = {"X-Lease-Token": tok}
        r = httpx.post(url + "/enable", headers=h, timeout=15)
        assert r.status_code == 200, r.text
        js = arm.state_dict()["joint_channel"]["session"]
        assert js and js["client"] == "wbc", js                  # the real joint channel, opened by the WBC
        s = httpx.post(url + "/session", json={}, headers=h).json()
        latest = lambda: httpx.get(url + "/state").json()["latest"]   # noqa: E731
        wait_for(lambda: latest() and latest()["state"] == 2)
        L = latest()
        p0 = np.array([L[f"arm_cmd_{k}"] for k in "xyz"])
        q0 = [L[f"arm_cmd_q{k}"] for k in "xyzw"]
        b0 = world.world.base_state()
        goal = p0 + [0.40, 0.10, 0.0]
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        seq, errs = 0, []
        t_end = time.monotonic() + 15.0
        while time.monotonic() < t_end:
            seq += 1
            udp.sendto(json.dumps({"type": "target", "session": s["session"], "seq": seq, "t": None,
                                   "armed": True, "arm_seq": s.get("arm_seq", 0) + 1,     # armed (one press) at
                                   "ees": {"arm": {"pos": list(p0 if seq <= 3 else goal),   # the commanded pose,
                                                   "quat": q0}}}).encode(),                 # then the goal
                       ("127.0.0.1", s["udp_port"]))
            time.sleep(0.02)
            if seq % 25 == 0:
                L = latest()
                meas = np.array([L[f"arm_meas_{k}"] for k in "xyz"])
                errs.append(float(np.linalg.norm(meas - goal)))
                if errs[-1] < 0.01 and abs(L["base_vx"]) < 1e-9 and seq > 100:
                    break
        L = latest()
        st = httpx.get(url + "/state").json()
        assert st["fault"] is None, ([e["msg"] for e in st["events"][-6:]], [e["msg"] for e in arm.events.list()[-8:]])
        b1 = world.world.base_state()
        moved = math.hypot(b1["xyz"][0] - b0["xyz"][0], b1["xyz"][1] - b0["xyz"][1])
        assert moved > 0.10, moved                               # the base drove in the world
        assert abs(math.hypot(L["base_x"], L["base_y"]) - moved) < 0.05   # the estimator agrees with the world
        assert errs[-1] < 0.02, (errs[-3:], st["state"], st["hold_reason"], st["limited_by"], {k: L[k] for k in ("arm_err_pos", "base_vx", "deadband", "hold", "status", "input_age")}, st["events"][-4:])                            # the measured EE (world arm at the estimated base)
        assert st["loop_hz"] > 80
        js = arm.state_dict()["joint_channel"]["session"]       # the arm took the WBC's goals: none dropped
        assert js["counts"]["goals"] > 200 and not {k: v for k, v in js["dropped"].items() if v}, js
        assert st["arm"]["resyncs"] == 0 and st["arm"]["limits"]["max_lead"] > 0
        # the base link (the server process's pump) sent its twists over the swerve's twist channel
        assert st["swerve"]["transport"] == "datagram" and st["swerve"]["sent"] > 100 and st["swerve"]["errors"] == 0
        assert sw.twist_channel.session.counts["twists"] > 100 and sw.slot.read().source == "fast"
        # the world's own TCP: the WBC model at the world's base pose and arm joints
        m = node.model
        c, s_ = math.cos(-b0["rpy"][2]), math.sin(-b0["rpy"][2])   # world displacement into the start frame
        dx, dy = b1["xyz"][0] - b0["xyz"][0], b1["xyz"][1] - b0["xyz"][1]
        T = m.fk(m.config((c * dx - s_ * dy, s_ * dx + c * dy, b1["rpy"][2] - b0["rpy"][2]), {"arm": np.array(world.world.arm_op("read", {})["q"])}), "arm")
        assert np.linalg.norm(T.translation - goal) < 0.04, (T.translation, goal)
        assert httpx.post(url + "/disable", headers=h).status_code == 200
        wait_for(lambda: arm.lease.info is None)               # the WBC gave the arm lease back
    finally:
        stop((srv, t), (arm_srv, arm_t), (est_srv, est_t), (sw_srv, sw_t))
        sw.close()
        stop_world_sim(sims, iface, coupler)


@pytest.mark.parametrize("kind", ["qp_wbc", "ik_wbc"])
def test_base_only_enable_drives_the_swerve_alone(world, kind, tmp_path):
    """``POST /enable {"parts": ["base"]}``: the swerve lease alone (the arm node is not even reachable), EE targets
    ignored, a commanded base velocity drives the world's base; a full enable is refused without the arm; ``parts``
    other than every part or the base alone: 422."""
    from robot_utils.nodes.estimator.node import EstimatorNode
    from robot_utils.nodes.estimator.server import create_app as estimator_app
    from robot_utils.nodes.ik_wbc.node import IkProcNode
    from robot_utils.nodes.sim.backends.swerve import start_world_sim, stop_world_sim
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as swerve_app
    from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, fetch_urdf
    from robot_utils.nodes.wbc.proc_node import ProcNode
    from robot_utils.nodes.wbc.server import create_app as wbc_app
    sims, iface, coupler = start_world_sim(SIM)
    d = tempfile.mkdtemp(prefix="wbcb")
    sw = SwerveNode(iface, twist_socket=os.path.join(d, "sw.twist.sock"))
    sw_url, sw_srv, sw_t = serve(swerve_app(sw))
    est = EstimatorNode(sw_url, None)
    est_url, est_srv, est_t = serve(estimator_app(est))
    urdf, _ = fetch_urdf("local")
    kw = dict(arm="http://127.0.0.1:9", swerve=sw_url, estimator=est_url, udp_host="127.0.0.1", udp_port=0,
              unix_socket=d + "/t.sock", arm_socket=d + "/arm.joint.sock")
    model = WbcModel(urdf, (EESpec(arm_limits=arm_config_limits()),))
    node = (IkProcNode(model=model, data_dir=str(tmp_path / "data"), **kw) if kind == "ik_wbc"
            else ProcNode(model, **kw))
    url, srv, t = serve(wbc_app(node))
    try:
        wait_for(lambda: sw.status == "running" and httpx.get(url + "/state").json()["estimator"]["health"] == "ok")
        tok = httpx.post(url + "/lease", json={"client": "remote"}).json()["token"]
        h = {"X-Lease-Token": tok}
        assert httpx.post(url + "/enable", headers=h, json={"parts": ["arm"]}, timeout=15).status_code == 422
        assert httpx.post(url + "/enable", headers=h, timeout=15).status_code != 200      # the arm is not there
        assert not sw.enabled
        r = httpx.post(url + "/enable", headers=h, json={"parts": ["base"]}, timeout=15)
        assert r.status_code == 200, r.text
        assert r.json()["parts"] == ["base"]
        st = httpx.get(url + "/state").json()
        assert st["enabled"] and st["parts"] == ["base"] and sw.enabled
        s = httpx.post(url + "/session", json={}, headers=h).json()
        b0 = world.world.base_state()
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        seq, aseq = 0, s.get("arm_seq", 0) + 1
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            seq += 1
            udp.sendto(json.dumps({"type": "target", "session": s["session"], "seq": seq, "t": None,
                                   "armed": True, "arm_seq": aseq,
                                   "ees": {"arm": {"pos": [0.3, 0, 0.3], "quat": [0, 0, 0, 1]}} if seq == 5 else {},
                                   "base": {"mode": "commanded", "velocity": {"vx": 0.2, "vy": 0.0, "omega": 0.0,
                                                                              "frame": "base", "ttl": 0.3}}}).encode(),
                       ("127.0.0.1", s["udp_port"]))
            time.sleep(0.02)
        st = httpx.get(url + "/state").json()
        assert st["fault"] is None and st["armed"], (st["disarm_reason"], [e["msg"] for e in st["events"][-6:]])
        assert st["latch"]["base_only_ees"] >= 1                 # the EE target was ignored
        b1 = world.world.base_state()
        c, s_ = math.cos(b0["rpy"][2]), math.sin(b0["rpy"][2])
        dx, dy = b1["xyz"][0] - b0["xyz"][0], b1["xyz"][1] - b0["xyz"][1]
        fwd, side = c * dx + s_ * dy, -s_ * dx + c * dy
        assert fwd > 0.15 and abs(side) < 0.05, (fwd, side)       # forward, in the base frame
        # a commanded velocity with a heading: the yaw by angle (the remote's angle mode): turn 0.5 rad, hold it
        yaw_est = httpx.get(url + "/state").json()["latest"]["base_yaw"]
        w1 = world.world.base_state()["rpy"][2]
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            seq += 1
            udp.sendto(json.dumps({"type": "target", "session": s["session"], "seq": seq, "t": None,
                                   "armed": True, "arm_seq": aseq, "ees": {},
                                   "base": {"mode": "commanded",
                                            "velocity": {"vx": 0.0, "vy": 0.0, "omega": 0.0, "frame": "base",
                                                         "ttl": 0.3},
                                            "target": {"heading": {"yaw": yaw_est + 0.5, "frame": "world",
                                                                   "tol": 0.02}}}}).encode(),
                       ("127.0.0.1", s["udp_port"]))
            time.sleep(0.02)
        turned = (world.world.base_state()["rpy"][2] - w1 + math.pi) % (2 * math.pi) - math.pi
        est_turned = httpx.get(url + "/state").json()["latest"]["base_yaw"] - yaw_est
        # to the heading, and held there; measured (4 runs): the estimator's yaw settles 0.044 rad short with the QP,
        # 0.025 with ik_wbc (the heading's tol plus the base's smallest turn), the world 0.01-0.02 rad further
        assert 0.40 < turned < 0.52 and 0.42 < est_turned < 0.52, (turned, est_turned)
        st = httpx.get(url + "/state").json()
        assert st["fault"] is None and st["armed"], st["disarm_reason"]
        assert httpx.post(url + "/disable", headers=h).status_code == 200
        wait_for(lambda: not sw.enabled and sw.lease.info is None)   # disable: the swerve released (it coasts)
    finally:
        stop((srv, t), (est_srv, est_t), (sw_srv, sw_t))
        node.close() if hasattr(node, "close") else None
        sw.close()
        stop_world_sim(sims, iface, coupler)


def test_the_remote_drives_the_base_through_ik_wbc(world, tmp_path):
    """End to end: the remote node (a fake device: a pipe of input events) with auto-drive on; a press with the
    remote still leases and enables ik_wbc for the base alone and arms with a zero command (the base stays); a
    forward tilt drives the world's base forward; the release disables (the swerve released) and frees the lease."""
    import struct
    from robot_utils.nodes.estimator.node import EstimatorNode
    from robot_utils.nodes.estimator.server import create_app as estimator_app
    from robot_utils.nodes.ik_wbc.node import IkProcNode
    from robot_utils.nodes.remote import clutch as cl
    from robot_utils.nodes.remote import drive as dr
    from robot_utils.nodes.remote import node as rn
    from robot_utils.nodes.sim.backends.swerve import start_world_sim, stop_world_sim
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as swerve_app
    from robot_utils.nodes.wbc.model import EESpec, WbcModel, arm_config_limits, fetch_urdf
    from robot_utils.nodes.wbc.server import create_app as wbc_app
    EV = struct.Struct("llHHi")
    syn = EV.pack(1, 0, 0, 0, 0)

    def quat(q):
        return b"".join(EV.pack(1, 0, rn.EV_ABS, c, round(v * 32767)) for c, v in zip(rn.ABS_QUAT, q))

    def interiors():                                     # the remote's LED interiors written, in order
        data = (tmp_path / "hidraw").read_bytes()
        ws = [struct.unpack("<I", data[i + 1:i + 5])[0] for i in range(0, len(data), 5)]
        names = {v: k for k, v in rn.INNER.items()}
        return [names[(w >> 4) & 7] for w in ws if w & rn.STATUS]

    sims, iface, coupler = start_world_sim(SIM)
    d = tempfile.mkdtemp(prefix="wbcr")
    sw = SwerveNode(iface, twist_socket=os.path.join(d, "sw.twist.sock"))
    sw_url, sw_srv, sw_t = serve(swerve_app(sw))
    est = EstimatorNode(sw_url, None)
    est_url, est_srv, est_t = serve(estimator_app(est))
    urdf, _ = fetch_urdf("local")
    ctl = IkProcNode(model=WbcModel(urdf, (EESpec(arm_limits=arm_config_limits()),)), data_dir=str(tmp_path / "data"),
                     arm="http://127.0.0.1:9", swerve=sw_url, estimator=est_url, udp_host="127.0.0.1", udp_port=0,
                     unix_socket=d + "/t.sock", arm_socket=d + "/arm.joint.sock")
    url, srv, t = serve(wbc_app(ctl))
    r, w = os.pipe()
    (tmp_path / "hidraw").write_bytes(b"")
    cfgp = tmp_path / "remote.yaml"
    dr.save_config(cfgp, dr.DriveConfig(auto_drive=True, controller=url, max_speed=0.3))
    remote = rn.RemoteNode(find=lambda name: {"event": f"/dev/fd/{r}", "hidraw": str(tmp_path / "hidraw"),
                                              "address": "x", "firmware": rn.FIRMWARE}, grab=lambda fd: None,
                           read=lambda fd: (None, None), press_grace=0, firmware=lambda a: None)   # a pipe: known once it reports every axis
    remote.drive = dr.Drive(cfgp, events=remote.events)
    remote.start()
    try:
        wait_for(lambda: sw.status == "running" and httpx.get(url + "/state").json()["estimator"]["health"] == "ok")
        wait_for(lambda: remote.state()["link"]["connected"])
        q0 = cl.qmul((math.cos(0.3), 0, 0, math.sin(0.3)), (0.0, 1.0, 0.0, 0.0))     # face down, turned: any pose
        os.write(w, quat(q0) + syn)
        os.write(w, EV.pack(1, 0, rn.EV_KEY, 304, 1) + syn)                           # press, the remote still
        wait_for(lambda: (remote.state()["drive"]["controller"] or {}).get("armed"))
        wait_for(lambda: interiors()[-1] == "driving")                                 # the LEDs: green
        st = httpx.get(url + "/state").json()
        assert st["parts"] == ["base"] and st["holder"] == "remote" and st["lease"]["holder"] == "remote"
        b0 = world.world.base_state()
        time.sleep(0.5)
        b1 = world.world.base_state()
        assert math.hypot(b1["xyz"][0] - b0["xyz"][0], b1["xyz"][1] - b0["xyz"][1]) < 0.005   # engaged still: stays
        f = cl.rotate(q0, cl.FORWARD)
        h = math.atan2(f[1], f[0])
        left = (-math.sin(h), math.cos(h), 0.0)
        a = math.radians(20) / 2                                                       # tip the forward edge down
        os.write(w, quat(cl.qmul((math.cos(a), *(math.sin(a) * v for v in left)), q0)) + syn)
        time.sleep(1.5)                                          # held still at the tilt: no events, still driving
        b2 = world.world.base_state()
        c, s_ = math.cos(b1["rpy"][2]), math.sin(b1["rpy"][2])
        dx, dy = b2["xyz"][0] - b1["xyz"][0], b2["xyz"][1] - b1["xyz"][1]
        fwd, side = c * dx + s_ * dy, -s_ * dx + c * dy
        assert fwd > 0.15 and abs(side) < 0.05, (fwd, side, remote.state()["drive"])
        dyaw = (b2["rpy"][2] - b1["rpy"][2] + math.pi) % (2 * math.pi) - math.pi
        assert abs(dyaw) < 0.03, dyaw                            # angle mode: the heading held while driving
        a30 = math.radians(30) / 2                               # level again, turned 30 deg counter-clockwise
        os.write(w, quat(cl.qmul((math.cos(a30), 0.0, 0.0, math.sin(a30)), q0)) + syn)
        time.sleep(3.0)                                          # held still: the robot follows to 30 deg, stops
        b3 = world.world.base_state()
        dyaw = (b3["rpy"][2] - b2["rpy"][2] + math.pi) % (2 * math.pi) - math.pi
        assert abs(dyaw - math.radians(30)) < math.radians(4), (math.degrees(dyaw), remote.state()["drive"]["sent"])
        assert math.hypot(b3["xyz"][0] - b2["xyz"][0], b3["xyz"][1] - b2["xyz"][1]) < 0.1   # level: little drift
        os.write(w, EV.pack(1, 0, rn.EV_KEY, 304, 0) + syn)                           # release: disable, coast
        wait_for(lambda: remote.state()["drive"]["status"] == "idle")
        assert interiors()[-1] == "off" and "refused" not in interiors()
        wait_for(lambda: not sw.enabled and sw.lease.info is None)
        st = httpx.get(url + "/state").json()
        assert not st["enabled"] and not st["lease"]["held"]
    finally:
        remote.close()
        os.close(w)
        stop((srv, t), (est_srv, est_t), (sw_srv, sw_t))
        sw.close()
        stop_world_sim(sims, iface, coupler)
