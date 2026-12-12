"""The guarded servo (stop_on_contact_mm): the move ends `contact` and holds where the arm is once the measured TCP
falls behind the command along the move by the limit more than at its start; a free move with a standing offset
(backlash) doesn't trip it."""
import threading
from types import SimpleNamespace

import numpy as np
import pinocchio as pin

from robot_utils.nodes.arm.kin import ArmKinematics
from robot_utils.nodes.arm.motion import Trajectory
from robot_utils.nodes.arm.node import ArmNode, Motion


def rig(offset_q=None):
    kin = ArmKinematics({})
    q0 = np.array([0.0, -0.4, -0.8, 0.0, 0.6, 0.0])
    T0 = kin.fk(q0)
    goal = pin.SE3(T0.rotation, T0.translation + np.array([0.05, 0.0, 0.0]))
    ended = {}
    node = SimpleNamespace(kin=kin, q_cmd=q0.copy(), _lock=threading.Lock(), ended=ended)
    node._command_from_reading = lambda r, qd: setattr(node, "q_cmd", r.q.copy())
    node._end_motion = lambda phase, reason=None: ended.update(phase=phase, reason=reason)
    traj = Trajectory("servo", np.array([0.0, 1.0]), np.array([q0, q0]), np.zeros((2, 6)), goal=goal,
                      info={"stop_on_contact_mm": 2.0})
    return node, Motion(traj), q0, kin


def step_towards(kin, q, dx):
    """q moved so the TCP goes dx m along x (a small IK step)."""
    J = kin.jacobian(q)[:3]
    return q + np.linalg.pinv(J) @ np.array([dx, 0.0, 0.0])


def test_contact_stops_and_holds_where_the_arm_is():
    node, m, q, kin = rig()
    meas = q.copy()
    check = lambda: ArmNode._contact_check(node, 0.0, SimpleNamespace(q=meas), m)
    assert not check()                                    # baseline
    for _ in range(3):                                    # free: measured follows the command
        node.q_cmd = step_towards(kin, node.q_cmd, 0.002)
        meas = node.q_cmd.copy()
        assert not check()
    wall = meas.copy()
    hit = False
    for _ in range(6):                                    # the wall: the command goes on, the arm stays
        node.q_cmd = step_towards(kin, node.q_cmd, 0.001)
        meas = wall
        hit = check()
        if hit:
            break
    assert hit and node.ended["phase"] == "contact"
    assert np.allclose(node.q_cmd, wall)                  # holds where the arm is: stops pushing
    assert m.traj.info["contact"]["lag_mm"] > 2.0


def test_a_standing_offset_does_not_trip_it():
    node, m, q, kin = rig()
    off = np.array([0.0, 0.0, 0.0, 0.0, 0.03, 0.0])     # ~1.7 deg of backlash on one joint, from the start
    for i in range(8):
        meas = node.q_cmd + off
        assert not ArmNode._contact_check(node, 0.0, SimpleNamespace(q=meas), m)
        node.q_cmd = step_towards(kin, node.q_cmd, 0.003)
    assert "phase" not in node.ended
