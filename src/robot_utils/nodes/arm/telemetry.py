"""The arm node's telemetry: the tick row's schema (FIELDS, UNITS, COL, FIELD_DOC; the jacobian channel's
JAC_FIELDS) and the pure functions that build a row and read one back.

The row schema is append-only: recordings and pages read columns by name, but old recordings were
written in this order, so a new column goes at the end (``_JAM``, ``_MEAS``, then ``_STREAM``, were appended for that reason); likewise
a new SOURCES / STATES / PHASES name (the row holds its index).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pinocchio as pin

from . import config as C
from .config import N
from .kin import pose_error

STATES = ["connecting", "uninitialized", "initializing", "off", "disabled", "floating", "servoing", "fault"]
SOURCES = ["none", "hold", "track", "servo", "pose", "home", "stow", "chunk", "stream", "trajectory"]   # append only: an index
PHASES = ["none", "executing", "settling", "reached", "not_reached", "done", "aborted", "preempted", "jammed", "contact"]
JOINT_COLS = [("q", "rad"), ("q_mot", "rad"), ("qd", "rad/s"), ("tau", "Nm"), ("q_cmd", "rad"),
              ("qd_ff", "rad/s"), ("tau_g", "Nm"), ("e_mot", "rad"), ("tau_est", "Nm"), ("acc_lim", "bool"),
              ("t_mos", "C"), ("status", "enum"), ("q_out", "rad")]
_BASE = [("t_tick", "s"), ("tick", "count"), ("state", "enum"), ("enabled", "bool"), ("motors_on", "bool"),
         ("servo", "bool"), ("g_servo", "bool"), ("estop", "bool"), ("lease_id", "id"), ("source", "enum"),
         ("seq", "count"), ("overruns", "count"), ("tick_dt", "s"), ("limited", "bool"), ("twist_age", "s"),
         ("read_age", "s"), ("read_misses", "count")]
_TCP = [("x", "m"), ("y", "m"), ("z", "m"), ("qx", ""), ("qy", ""), ("qz", ""), ("qw", ""),
        ("cmd_x", "m"), ("cmd_y", "m"), ("cmd_z", "m"),
        ("err_pos", "m"), ("err_rot", "rad"), ("goal_err_pos", "m"), ("goal_err_rot", "rad"),
        ("w", ""), ("w_lin", ""), ("sigma_min", "")]
_GRIP = [("g_gap", "m"), ("g_gap_cmd", "m"), ("g_gap_goal", "m"), ("g_qd", "rad/s"), ("g_tau", "Nm"),
         ("g_tau_est", "Nm"), ("g_force", "N"), ("g_force_demand", "N"), ("g_tau_ff", "Nm"), ("g_force_max", "N"), ("g_limiting", "bool"),
         ("g_status", "enum")]
_MOTION = [("motion_id", "id"), ("phase", "enum"), ("progress", "")]
_JAM = [("jam", "bool")]   # appended: existing columns keep their positions
_MEAS = [("t_meas", "s"), ("t_meas_mot", "s")]   # appended
_STREAM = [("stream_seq", "count"), ("stream_age", "s"), ("stream_lat", "s")]   # appended
_STIC = [(f"j{i}_tau_s", "Nm") for i in range(1, N + 1)]                         # appended
_RIP = [(f"j{i}_tau_r", "Nm") for i in range(1, N + 1)]                          # appended
_OFFSET = [(f"tcp_offset_{axis}", "m") for axis in "xyz"]
_ALL = (_BASE + [(f"j{i}_{n}", u) for i in range(1, N + 1) for n, u in JOINT_COLS] + _TCP + _GRIP + _MOTION + _JAM
        + _MEAS + _STREAM + _STIC + _RIP + _OFFSET)
FIELDS = [n for n, _ in _ALL]
UNITS = [u for _, u in _ALL]
COL = {n: i for i, n in enumerate(FIELDS)}
JAC_FIELDS = ["t_tick"] + [f"J{r}{c}" for r in range(6) for c in range(1, N + 1)]
JAC_UNITS = ["s"] + [""] * 36
FIELD_DOC = {
    "tcp_offset_x/y/z": "TCP position in end_link at this tick (m)",
    "state": "index into " + ", ".join(STATES),
    "servo / g_servo": "arm / gripper closed loop engaged",
    "source": "arm motion source in force: index into " + ", ".join(SOURCES) + " (none = not servoing)",
    "phase": "of the planned motion (servo / pose / home / stow / chunk): index into " + ", ".join(PHASES),
    "jam": "1 while a jam is in force: the arm static but still pushing (residual over its band; GET /jam)",
    "j<i>_q": "the arm's measured joint angle: the output encoder's frame at the motor encoder's resolution (the motor "
              "angle + the low-passed output - motor difference); the raw output encoder: j<i>_q_out",
    "j<i>_q_mot / qd / tau": "motor-side feedback frame",
    "j<i>_q_cmd / qd_ff": "position command and the MIT velocity reference (track: the twist's joint velocity while fresh; planned motions: the trajectory's) (NaN when not servoing)",
    "j<i>_acc_lim": "1 if the acceleration limit held back an increase of this joint's commanded speed this tick",
    "j<i>_q_out": "the raw output encoder (12-bit on the OpenArm); j<i>_q is the fused estimate: q_mot + the low-passed "
                  "output - motor difference",
    "j<i>_e_mot": "q_cmd - offset - q_mot: the error the motor's MIT loop sees (q_cmd is in the output encoders' frame, "
                  "sent in the motor's: minus the low-passed output - motor offset)",
    "j<i>_tau_est": "kp*e_mot + kd*(qd_ff - qd) + tau_g + tau_s + tau_r: torque the MIT law applies",
    "j<i>_tau_g": "gravity feedforward (whenever the motors are on)",
    "j<i>_tau_s": "the stiction boost added to the feedforward this tick (stiction.py; 0 without one or not servoing)",
    "j<i>_tau_r": "the angle-locked ripple compensation added to the feedforward this tick (ripple.py; 0 without one or not servoing)",
    "j<i>_status": "Damiao status code (1 enabled, 0 disabled, >= 8 fault)",
    "x..qw": "TCP pose from the output encoders, arm frame (quaternion x, y, z, w)",
    "cmd_x..z": "TCP position of q_cmd",
    "err_pos / err_rot": "measured TCP vs commanded TCP (output side)",
    "goal_err_pos / rot": "commanded TCP vs the goal of the source",
    "w / w_lin / sigma_min": "manipulability sqrt(det(J J^T)) of the 6x6 TCP Jacobian, of its translational rows, and its smallest singular value, at the measured pose",
    "limited": "the joint speed limit held q_cmd back this tick (the step limit)",
    "read_age": "time since the reading this tick used was collected: 0 when this tick's read completed (its data is still older than t_tick: see t_meas, t_meas_mot); > 0 when replies were late (still awaited, one tick) or missed and the latest complete reading, from an earlier tick, was kept (fault beyond 50 ms with the motors on)",
    "t_meas": "when the requests whose replies gave this row's output encoders (q, g_gap) were sent, on t_tick's clock: the bus is pipelined, so about one tick before t_tick (two when replies were late and an earlier reading was kept); a lower bound of when q was measured. Simulated bus: the sample time (no pipeline delay; in real time it trails t_tick by the read's own duration). NaN: unknown",
    "t_meas_mot": "arrival of the motor feedback frames behind q_mot / qd / tau (answers to the previous tick's MIT frames, or a refresh), on t_tick's clock: the oldest across joints 1-6, so every joint's feedback is at least this new; usually newer than t_meas. Simulated bus: the sample time. NaN: unknown (a motorbridge without the feedback's age)",
    "stream_seq": "internal joint channel (docs/arm.md): `seq` of the stream goal this tick applied (NaN: the stream did not drive it; a goal arriving during a tick counts from the next)",
    "stream_age": "s since the stream goal this tick applied arrived (past the channel's stale_ms the command ramps to a hold)",
    "stream_lat": "t_tick minus the goal's t_basis (the t_tick of the state packet the client computed it from): the client's loop latency in ticks x 10 ms (NaN: none, or no t_basis). Inherits t_tick's bias (see t_meas)",
    "read_misses": "ticks with missed replies (none within two ticks) since the node started (per motor in /state)",
    "twist_age": "s since the track twist feedforward was written (NaN if none)",
    "g_gap / g_gap_cmd / g_gap_goal": "jaw gap measured / sent this tick (after the force limit) / goal (m)",
    "g_force": "squeeze force applied, estimated: the gripper's MIT law plus the force-limit feedforward, over the pinion (N)",
    "g_force_demand": "squeeze force the MIT law alone asks for, before the force limit (N); above g_force_max while limiting",
    "g_tau_ff": "force-limit feedforward (opposes closing; |g_tau_ff| <= g_tau_est)",
    "J<r><c>": "jacobian channel: TCP Jacobian at the measured pose, arm-frame axes (LOCAL_WORLD_ALIGNED), row r of [vx vy vz wx wy wz], column = joint",
}


def tick_row(now: float, base: list, r, kin, profile, q_cmd: Optional[np.ndarray], v_cmd: np.ndarray,
             acc_lim: np.ndarray, tau_g, goal: Optional[pin.SE3], gripper, g_est: dict, g_live: bool,
             motion, jam: bool, stream: tuple = (math.nan, math.nan, math.nan),
             tau_s: Optional[np.ndarray] = None, tau_r: Optional[np.ndarray] = None,
             enc_off: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """One tick's telemetry row (FIELDS) and the TCP Jacobian at the measured pose (for the jacobian channel).

    ``base``: the _BASE columns' values, in order. ``r``: the reading. ``q_cmd``: the command while servoing
    (None otherwise), with ``v_cmd`` its MIT velocity reference and ``acc_lim`` the acceleration-limit flags.
    ``tau_g``: the gravity feedforward (None with the motors off). ``goal``: the source's goal pose.
    ``gripper``: the Gripper, ``g_est`` the force-limit estimates (``tau_est``, ``force``, ``demand``, ``ff``,
    ``limiting``), ``g_live``: the gripper holding with the motors on. ``motion``: the motion in force or
    the last one (or None). ``jam``: a jam in force. ``stream``: (stream_seq, stream_age, stream_lat).
    ``tau_s``: the stiction boost sent (None with the motors off). ``tau_r``: the ripple compensation sent (likewise).
    ``enc_off``: the output - motor encoder offset the command is sent with (q_cmd is in the output frame; the motor
    gets q_cmd - enc_off, so e_mot is the error its MIT loop sees)."""
    nan = math.nan
    row = np.full(len(FIELDS), nan)
    row[:len(_BASE)] = base
    p = profile
    for i in range(N):
        b = len(_BASE) + i * len(JOINT_COLS)
        tg = tau_g[i] if tau_g is not None else nan
        if q_cmd is not None:
            qc, vc = q_cmd[i], v_cmd[i]
            e = qc - (enc_off[i] if enc_off is not None else 0.0) - r.q_mot[i]
            te = (p.kp[i] * e + p.kd[i] * (vc - r.qd[i]) + tg + (tau_s[i] if tau_s is not None else 0.0)
                  + (tau_r[i] if tau_r is not None else 0.0))
            al = float(acc_lim[i])
        else:
            qc = vc = e = al = nan
            te = tg
        row[b:b + len(JOINT_COLS)] = [r.q[i], r.q_mot[i], r.qd[i], r.tau[i], qc, vc, tg, e, te, al,
                                      r.t_mos[i], r.status[i], (r.q_out if r.q_out is not None else r.q)[i]]
    T = kin.fk(r.q)
    J = kin.jacobian(r.q, "arm")
    mn = kin.manipulability_values(J)
    quat = pin.Quaternion(T.rotation)
    b = COL["x"]
    row[b:b + 7] = [*T.translation, quat.x, quat.y, quat.z, quat.w]
    if q_cmd is not None:
        Tc = kin.fk(q_cmd)
        row[COL["cmd_x"]:COL["cmd_x"] + 3] = Tc.translation
        row[COL["err_pos"]], row[COL["err_rot"]] = pose_error(T, Tc)
        if goal is not None:
            row[COL["goal_err_pos"]], row[COL["goal_err_rot"]] = pose_error(Tc, goal)
    row[COL["w"]], row[COL["w_lin"]], row[COL["sigma_min"]] = mn
    g, gd, gl = gripper, g_est, g_live
    row[COL["g_gap"]:COL["g_gap"] + len(_GRIP)] = [
        C.rad_to_gap(r.g_q), g.sent if (gl and g.sent is not None) else nan,
        g.goal if (gl and g.goal is not None) else nan, r.g_qd, r.g_tau,
        gd["tau_est"] if gl else nan, gd["force"] if gl else nan, gd["demand"] if gl else nan,
        gd["ff"] if gl else nan, g.max_force,
        float(gd["limiting"] and gl), r.status[N]]
    if motion is not None:
        mp = motion.public(now)
        row[COL["motion_id"]], row[COL["phase"]], row[COL["progress"]] = motion.traj.id, PHASES.index(motion.phase), mp["progress"]
    else:
        row[COL["phase"]] = 0
    row[COL["jam"]] = float(jam)
    row[COL["t_meas"]], row[COL["t_meas_mot"]] = r.t_meas, r.t_meas_mot
    row[COL["stream_seq"]:COL["stream_seq"] + 3] = stream
    if tau_s is not None:
        row[COL["j1_tau_s"]:COL["j1_tau_s"] + N] = tau_s
    if tau_r is not None:
        row[COL["j1_tau_r"]:COL["j1_tau_r"] + N] = tau_r
    row[COL["tcp_offset_x"]:] = kin.tcp_offset
    return row, J


def row_dict(row) -> dict:
    """A tick row by field name, non-finite values as None (``latest`` in /state)."""
    return {k: (v if math.isfinite(v) else None) for k, v in zip(FIELDS, row.tolist())}


def tracking(row) -> dict:
    """The tracking errors of a tick row (GET /tracking)."""
    g = lambda n: None if not math.isfinite(row[COL[n]]) else float(row[COL[n]])   # noqa: E731
    return {"servo": bool(row[COL["servo"]] == 1.0),
            "e_mot": [g(f"j{i}_e_mot") for i in range(1, N + 1)],
            "tau_est": [g(f"j{i}_tau_est") for i in range(1, N + 1)],
            "tau_g": [g(f"j{i}_tau_g") for i in range(1, N + 1)],
            "err_pos_m": g("err_pos"), "err_rot_rad": g("err_rot"),
            "goal_err_pos_m": g("goal_err_pos"), "goal_err_rot_rad": g("goal_err_rot"),
            "limited": bool(row[COL["limited"]] == 1.0), "t": float(row[0])}
