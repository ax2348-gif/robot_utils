"""Zero one OpenArm gripper: rebot_ctl's ``rebot_zero_gripper`` run on the arm's own hardware config.

Not the whole arm (that is ``rebot_zero``, every joint at its current pose). The gripper only: it is driven closed
against its stop (an MIT velocity loop, kp 0, the drive the arm node's first enable also runs to check the zero), its
reading is shown, and with ``--zero`` that closed position is written as the gripper motor's zero (closed = 0, open
negative). The arm motors stay disabled throughout; the tool ends by disabling every motor of that arm.

Why a wrapper: rebot_ctl resolves the OpenArm hardware file's ``robot_utils:`` URDF path against its own folder and
fails; the generated config (robots/arm_types.py ``hw_config``: the path made absolute) is what it can read. The
Damiao gripper encoder is single-turn and the open position (-2.78 rad) sits near -pi, so a reading can come up 2 pi
off after a power cycle; the first enable then fails its gripper check.

Run on the robot, one arm at a time, with THAT ARM'S NODE STOPPED (the tool needs the bus to itself; refused while the
node's socket answers; the arm sinks in damping meanwhile):

  python -m robot_utils.robots.openarm.zero_gripper --arm left           # close and show the reading only
  python -m robot_utils.robots.openarm.zero_gripper --arm left --zero    # then write that as the zero

Then restart the arm node (its first enable re-checks the gripper) and put the arm back as the work needs.
"""
from __future__ import annotations

import argparse
import socket
import sys


def node_running(name: str) -> bool:
    """The arm node's unix socket accepts a connection (nodes/common/serve.py ``socket_path``)."""
    from ...nodes.common.serve import socket_path
    p = socket_path(name)
    if not p.exists():
        return False
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect(str(p))
        return True
    except OSError:
        return False
    finally:
        s.close()


def tool_argv(side: str, zero: bool, duration: float | None) -> list[str]:
    """rebot_zero_gripper's arguments for this arm: the generated hardware config and its channel."""
    import yaml

    from .. import load
    from ..arm_types import hw_config
    path = hw_config(load("openarm_bimanual").arm(f"arm_{side}").hw, "safe")   # gains do not matter: the drive has its own
    channel = str(yaml.safe_load(open(path).read())["channel"])
    argv = [path, "--channel", channel]
    if duration is not None:
        argv += ["--duration", str(duration)]
    if zero:
        argv.append("--zero")
    return argv


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("left", "right"), required=True)
    p.add_argument("--zero", action="store_true", help="after closing, write that position as the gripper's zero")
    p.add_argument("--duration", type=float, default=None, help="s to drive closed (rebot_ctl's default 0.5)")
    a = p.parse_args(argv)
    name = f"arm_{a.arm}"
    if node_running(name):
        print(f"{name}'s node is running (its socket answers): stop it first (the landing page, or "
              f"POST /api/nodes/{name}/stop); the tool needs the bus to itself.")
        return 2
    args = tool_argv(a.arm, a.zero, a.duration)
    print(f"{name}: rebot_zero_gripper {' '.join(args)}")
    from reBotArm_control_py.cli.zero_gripper import main as zero_gripper
    return zero_gripper(args)


if __name__ == "__main__":
    sys.exit(main())
