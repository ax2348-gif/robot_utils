"""python -m robot_utils.robots.openarm.watch_joints [--arm left|right] [--channel can_arm_l] [--hz 10]

READ ONLY: prints each OpenArm joint's position live, with the motors left as they are (disabled), so you can move
each joint by hand and compare its sign with the URDF (robots/openarm/README.md "Running the real arm": the
pre-enable checklist). It sends one kind of frame only: the Damiao status refresh (CAN id 0x7FF, command 0xCC), and
reads the feedback frames the motors answer with. It never sends enable, disable, mode, register write, store,
zero, set-id or MIT frames: the motor handles are wrapped so that only the refresh and the state reads are callable
(``ReadOnlyMotor``), and the bus is closed without the controller's disable-all (``close_bus``, not ``shutdown``).
Run it with nothing else on the bus (stop the arm node first).

Per joint: the reading (deg), how far it moved since the tool started (the sign to compare), the URDF's limits and
which way the URDF's positive rotation turns the hanging arm at q = 0 (``DIRECTIONS``: what + should look like).
The gripper: rad and mm of gap (robots/grippers.py anvil law; 0 closed, negative opens).
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import yaml

ALLOWED_MOTOR = ("request_feedback", "get_state", "close")
ALLOWED_CTRL = ("poll_feedback_once", "add_damiao_motor", "close_bus", "close")

# Which way + moves each joint with the arm hanging straight down (q = 0), from the URDFs by FK (the fingertips' motion
# for a small + step; base_link: x forward, y left, z up). Seen from above, clockwise = a + step about -z.
_SAME = {"joint3": "upper arm turns clockwise seen from above", "joint4": "elbow bends, the hand comes forward",
         "joint5": "forearm turns clockwise seen from above", "joint7": "fingertips swing to the robot's left"}
DIRECTIONS = {
    "left": {"joint1": "arm swings backward", "joint2": "arm swings in, toward the body's centre",
             "joint6": "fingertips tilt forward", **_SAME},
    "right": {"joint1": "arm swings forward", "joint2": "arm swings out, away from the body",
              "joint6": "fingertips tilt backward", **_SAME},
}


class ReadOnlyMotor:
    """A motorbridge Motor with only the refresh and the state read callable."""

    def __init__(self, motor):
        self._m = motor

    def __getattr__(self, name):
        if name not in ALLOWED_MOTOR:
            raise PermissionError(f"watch_joints is read only: Motor.{name} is not allowed")
        return getattr(self._m, name)


class ReadOnlyController:
    def __init__(self, ctrl):
        self._c = ctrl

    def __getattr__(self, name):
        if name not in ALLOWED_CTRL:
            raise PermissionError(f"watch_joints is read only: Controller.{name} is not allowed")
        return getattr(self._c, name)

    def add_damiao_motor(self, motor_id: int, feedback_id: int, model: str) -> ReadOnlyMotor:
        return ReadOnlyMotor(self._c.add_damiao_motor(motor_id, feedback_id, model))


def load(side: str) -> tuple[dict, dict]:
    """(the arm's hardware file, the URDF's {joint: (lower, upper)})."""
    from .. import load as load_robot
    from ..arm_types import hw_config, joint_limits
    arm = load_robot("openarm_bimanual").arm(f"arm_{side}")
    cfg = yaml.safe_load(open(hw_config(arm.hw)).read())
    return cfg, joint_limits(arm.urdf_path(), arm.joints)


def open_bus(channel: str) -> ReadOnlyController:
    from motorbridge import Controller
    c = Controller.from_dm_serial(channel, 921600) if channel.startswith("/dev/") else Controller(channel)
    return ReadOnlyController(c)


def sample(ctrl, motors: dict, wait_s: float = 0.02) -> dict:
    """One refresh of every motor and its answer: {name: state or None}."""
    for m in motors.values():
        m.request_feedback()
    t_end = time.monotonic() + wait_s
    while time.monotonic() < t_end:
        ctrl.poll_feedback_once()
        time.sleep(0.002)
    ctrl.poll_feedback_once()
    return {n: m.get_state() for n, m in motors.items()}


def line(side: str, states: dict, start: dict, limits: dict, gap_per_rad: float) -> str:
    out = []
    for n, st in states.items():
        if st is None:
            out.append(f"{n:8s} no reply")
            continue
        if n == "gripper":
            out.append(f"{n:8s} {st.pos:+7.3f} rad  gap {-st.pos * gap_per_rad * 1000:5.1f} mm  status {st.status_code}")
            continue
        q = math.degrees(st.pos)
        d = q - math.degrees(start.get(n, st.pos))
        lo, hi = (math.degrees(v) for v in limits[n])
        flag = "" if lo <= q <= hi else "  OUTSIDE LIMITS"
        out.append(f"{n:8s} {q:+8.2f} deg  moved {d:+7.2f}  limits {lo:+7.1f}..{hi:+6.1f}  "
                   f"+ = {DIRECTIONS[side][n]}  status {st.status_code}{flag}")
    return "\n".join(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("left", "right"), default="left")
    p.add_argument("--channel", default=None, help="SocketCAN interface or serial bridge (default: the hw file's)")
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--once", action="store_true", help="print one reading and exit")
    a = p.parse_args(argv)
    from ..grippers import ANVIL
    cfg, limits = load(a.arm)
    ctrl = open_bus(a.channel or str(cfg["channel"]))
    motors = {}
    try:
        for j in cfg["joints"]:
            motors[j["name"]] = ctrl.add_damiao_motor(int(j["motor_id"]), int(j["feedback_id"]), str(j["model"]))
        start = {}
        period = 1.0 / max(a.hz, 0.5)
        while True:
            t0 = time.monotonic()
            states = sample(ctrl, motors)
            if not start and all(s is not None for s in states.values()):
                start = {n: s.pos for n, s in states.items()}
            text = line(a.arm, states, start, limits, ANVIL.gap_per_rad)
            if a.once:
                print(text)
                return
            sys.stdout.write("\x1b[2J\x1b[H" + f"OpenArm {a.arm} (read only, motors untouched; Ctrl-C quits)\n" + text + "\n")
            sys.stdout.flush()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        for m in motors.values():
            try:
                m.close()
            except Exception:  # noqa: BLE001
                pass
        for step in (ctrl.close_bus, ctrl.close):   # no shutdown(): it would disable the motors (a write)
            try:
                step()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
