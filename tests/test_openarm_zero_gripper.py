"""robots/openarm/zero_gripper.py: rebot_ctl's rebot_zero_gripper on an OpenArm arm's generated hardware config, refused
while the arm's node runs. No hardware: the tool itself is replaced."""
import socket

import pytest

from robot_utils.robots.openarm import zero_gripper as Z


@pytest.mark.parametrize("side,channel", [("left", "can_arm_l"), ("right", "can_arm_r")])
def test_argv_is_the_generated_config_rebot_ctl_can_load(side, channel):
    from reBotArm_control_py.actuator import RebotArm
    argv = Z.tool_argv(side, zero=False, duration=None)
    assert argv[1:] == ["--channel", channel]
    r = RebotArm(argv[0])                                          # the raw hw file fails on its robot_utils: URDF path
    assert r.has_gripper and r.gripper.joint_names == ["gripper"] and r.channel == channel
    assert Z.tool_argv(side, zero=True, duration=0.8)[3:] == ["--duration", "0.8", "--zero"]


def test_refused_while_the_arm_node_runs(monkeypatch):
    monkeypatch.setattr(Z, "node_running", lambda name: True)
    import reBotArm_control_py.cli.zero_gripper as tool
    monkeypatch.setattr(tool, "main", lambda argv=None: pytest.fail("the tool ran while the node was up"))
    assert Z.main(["--arm", "left", "--zero"]) == 2


def test_runs_the_tool_with_zero_when_the_node_is_stopped(monkeypatch):
    seen = {}
    monkeypatch.setattr(Z, "node_running", lambda name: False)
    import reBotArm_control_py.cli.zero_gripper as tool
    monkeypatch.setattr(tool, "main", lambda argv=None: seen.setdefault("argv", argv) and 0)
    assert Z.main(["--arm", "right", "--zero"]) == 0
    assert seen["argv"][1:] == ["--channel", "can_arm_r", "--zero"]


def test_node_running_checks_the_socket(monkeypatch):
    import shutil
    import tempfile
    from pathlib import Path

    import robot_utils.nodes.common.serve as serve
    d = Path(tempfile.mkdtemp(prefix="zg", dir="/tmp"))           # short: AF_UNIX paths are limited (~104 bytes)
    path = d / "arm_left.sock"
    monkeypatch.setattr(serve, "socket_path", lambda name: path)
    assert not Z.node_running("arm_left")                          # no socket file
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(1)
    try:
        assert Z.node_running("arm_left")                          # answers
    finally:
        srv.close()
    assert not Z.node_running("arm_left")                          # a stale socket file: nothing answers
    shutil.rmtree(d)
