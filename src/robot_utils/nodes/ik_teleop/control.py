"""The split IK teleop controller (docs/plans/split_ik_teleop_v1.md): the operator's base reference drives the base
alone; each arm tracks its world target by IK on top of the base pose (which the arm cannot move). Pure: no I/O.

**Base.** ``commanded`` (a velocity, or a pose) and ``hint`` (pose / heading with their velocity feedforward) give a
reference ``v = v_ref + k (pose_ref - pose)`` (no error inside the tolerances), tracked within the speed octagon, the
yaw rate, the wheel speeds and the twist-rate limits; ``locked``, ``free``, a hold, no base: brake to zero. The EE
targets never move the base.

**Arms**, each tick per arm with a target:

1. ``solve_ik``: Anvil's solver (anvil-robotics 2.1.0 ``anvil.kinematics.solve_ik``), as measured black-box on the
   owner's Anvil OpenArm (2026-12-03; 1466 of 1500 random single steps to < 1e-9, the rest near a straight elbow), from
   the previous solution (the measured joints on a reseed), the base pose fixed, so the world target is reached
   wherever the base is (the arm absorbs base motion within its workspace). Each step: ``e = [p_t - p; w log3(R_t Rᵀ)]``
   (world axes; ``w`` = ``rot_weight``, m per rad, the explicit position/rotation cost: default the fingertip length
   |tcp|, Anvil's 1), the whole e scaled by ``10 / max|ep_i|`` beyond 10 m; ``dq = J_wᵀ(J_w J_wᵀ + λ²I)⁻¹ e``
   (``J_w``: J's rotation rows times w), ``λ² = damping_lambda_sq + |e|²``; a joint past its limit (the worst one a
   pass) held on it and the others re-solved
   for ``e - J_held dq_held``; the lean ``g (rest - q - dq)`` projected by the exact ``I - J⁺J`` (a joint on its limit
   that it pushes out fixed, the lean re-projected), shortened to stay inside the limits; the total scaled to
   ≤ π/4 per joint, clipped. Converged when ``|[Δp; w Δθ]| ≤ residual_m`` (``residual_rad`` set: Anvil's two tests,
   ``|Δp| ≤ residual_m`` and ``|Δθ| ≤ residual_rad``; no step if already); ended short with a joint on its limit:
   solved again from ``rest_q``, kept if that converges (iterations add). The anvil preset (w 1, residual_rad 0.01)
   is Anvil's solve bit for bit.
   The controller's per-tick solve has no lean (Anvil's EePoseController solves with ``rest_gain`` 0: measured).
2. One posture step a tick on the solution: ``elbow_mode`` ``anvil``: ``g (I - J⁺J)(rest - q)``, none below 1e-6 rad
   per 2 ms (theirs),
   scaled so every joint origin moves ≤ ``floor`` dt; ``humanlike``: the WBC's human-like attractors
   (``wbc/humanlike.py``: the swivel model + the operator's elbow hint), in the damped null space.
3. The command follows. ``walk`` ``step`` (the default; docs/ik_teleop.md "The step limiter"): the pose gap
   ``e = target ⊖ FK(q_cmd)`` in the same metric, ``λ = clip(⟨v_hand, e⟩/⟨e,e⟩ dt + c + min(1, floor dt/‖e‖), ±1)``
   (c: the gap halves every ``gap_half_life``); the hand's step is ``solve_step``: the IK solve to the stepped pose
   ``FK(q_cmd) ⊕ λe`` seeded at the command (no restart, no lean, ≤ ``step_ik_iters`` steps, a joint on its limit
   held), so it is straight when feasible and the closest the arm gets when not; ``Δq = q_step - q_cmd``, the elbow's
   pull ``N c (q_sol - q_cmd)`` (exact null space at the command) in the headroom left, one uniform scale (speed caps,
   speed-ups, range). ``walk`` ``anvil`` (Anvil's): the command moves along the joint-space line to the solution,
   scaled so every joint origin's chord is ≤ (hand speed + ``floor``) dt (the hand's speed relative to the base; floor
   0.09 m/s), then one uniform scale for the joint speed caps and the TCP speed (``tcp_max_mps`` 1.5).
4. The lead bound (the WBC's window around the measured joints) clamps the step.

Where ours differs (``IkSettings.public`` notes): 100 Hz, not 500 (``rest_gain_match`` keeps their posture time
constant; the floor caps scale with dt), the hand speed's source, the joint speed caps (the arm's own), a stale target
(the node's hold).

The numerics run compiled (nbcore.py, numba) when numba imports and the construction finds them bit for bit the pure
path's here (``IkController._check_core``; docs/ik_teleop.md "The compiled core").
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pinocchio as pin

from ..wbc.controller import EEState, Output, QPController, Snapshot, shrink, wrap
from ..wbc.spec import effective_limits
from ..wbc.targets import Target

ANVIL_LOOP_HZ = 500.0      # Anvil's control loop: their per-step rest_gain is per 2 ms tick
MAX_STEP = math.pi / 4     # rad: no joint moves more than this in one solve step (Anvil)
LIMIT_GAIN = 0.5           # limit_mode smooth: a step covers at most this share of the room to a range
FAR = 10.0                 # m: beyond this largest world-axis position error the whole error is scaled to it (Anvil)
LEAN_TOL = 1e-12           # rad: the lean-vs-limit tolerance (fitted, not an Anvil constant)
PINV_RCOND = 1e-6          # the elbow pull's exact null space drops directions this singular (relative to the largest)
STEP_RTOL = 1e-3           # the stepped solve has converged within this share of the step (weighted metric)
LIMIT_HOLD = 1e-3          # rad: a joint this close to its range is held when the elbow pull pushes it further
POSTURE_EVERY = 4          # ticks: the human-like attractor's refresh (25 Hz at 100 Hz)
POSTURE_DEADBAND = 1e-6    # rad: no posture step below this (Anvil, measured)
# Anvil's OpenArm v2 rest posture (their shipped OpenArm v2 bimanual workcell, ik rest_pose_deg; read 2026-12-03)
ANVIL_REST = {"left": np.radians([0, -10, 0, 90, 0, 0, 0]), "right": np.radians([0, 10, 0, 90, 0, 0, 0])}


@dataclass
class IkSettings:
    """The IK teleop's own settings (page / API). Anvil's ``IkParams`` defaults where they exist."""
    elbow_mode: str = "anvil"              # anvil (the default since 2026-12-04, the owner: it works better) | humanlike
    max_iterations: int = 5                # 1..200 (Anvil's 50, the anvil preset's). Under walk step the full solve moves no
                                           # hand: it gives the elbow's null-space reference, the next seed and the reach /
                                           # joint-limit flags, seeded from last tick's solution so it converges over ticks.
                                           # 5 (2026-12-10, the owner): with 2 (2026-12-07) the elbow reference trailed on
                                           # compound moves near a limit and the hand arrived late (a 20 cm reach with -60 deg
                                           # pitch, replayed on a lagging arm: 0.72 s with 2, 0.46 with 5, 0.38 with 10; 17 of
                                           # 19 near-limit moves identical); out of reach ~10 iterations a tick (both arms;
                                           # 4 with 2, 20 with 10). Was 10 (2026-12-05), 2 (2026-12-07)
                                           # (the full solve runs every tick; out of reach it is the tick's cost)
    residual_m: float = 0.001              # converged: |[dp; rot_weight dtheta]| within this (the weighted metric)
    residual_rad: Optional[float] = None   # set: Anvil's two tests instead (|dp| <= residual_m, |dtheta| <= this)
    # the explicit position/rotation cost (m per rad: how much position error 1 rad of rotation error is worth), in
    # the IK's error, damping and convergence, the stepped solve, and the step limiter's gap; None: the fingertip
    # length |tcp| (0.2026 m on the OpenArm: rotation counted by how far it moves the tips). Anvil's: 1
    rot_weight: Optional[float] = None
    damping_lambda_sq: float = 4e-4        # Anvil: >= 1e-6
    rest_gain: float = 0.02                # Anvil: share of the way to rest per solve step, 0..1
    rest_gain_match: bool = True           # the per-tick posture step keeps Anvil's 500 Hz time constant at our rate
    rest_q: dict = field(default_factory=dict)    # per arm (rad); missing: Anvil's OpenArm v2 rest (ANVIL_REST)
    floor: float = 0.09                    # m/s: the walk's floor above the hand speed (Anvil: 0.09, measured)
    tcp_max_mps: float = 1.5               # m/s: the TCP speed cap of the walk (Anvil's OpenArm v2: 1.5)
    vel_ff: float = 1.0                    # share of the hand's twist (through J) sent as the velocity reference
    # the feedforward faded in with the fingertips' speed (the owner, 2026-12-04: fine manipulation wants none, fast
    # moves want all): scale = logistic((speed - ff_mid) / ff_width), renormalized to 0 at rest and 1 when fast; speed =
    # |v| + |w| |tcp| of the hand twist relative to the base: a sphere of fingertip radius (robots/grippers.py: end_link's
    # origin, |tcp| from the wrist-centre TCP), so a turn about any axis counts by how fast it could move the tips
    # (the owner, 2026-12-05; was the tip point's own speed). ff_mid 0: always full
    ff_mid: float = 0.10                   # m/s: half the feedforward here
    ff_width: float = 0.03                 # m/s: the transition (27 % to 73 % across ff_mid +- ff_width)
    k_base: float = 2.0                    # 1/s: base pose / heading error gain
    # the base's position dead zone (m): replaces the hint's own `tol` (quest_teleop sends 0.10 m, the WBC's); and
    # the hint's linear velocity feedforward is zero below base_ff_min (m/s): head sway while clutched no longer
    # makes the swerve re-steer back and forth (the owner, 2026-12-04: "the swerve chatters when clutched")
    base_deadzone_m: float = 0.05          # the owner's setting since 2026-12-04 (0.02 at first)
    base_ff_min: float = 0.05
    # rad/s: the hint's yaw-rate feedforward is zero below this (head yaw jitter: the base yawed back and forth on 43 %
    # of armed ticks, ~0.05 rad/s, 2 direction changes a second, and the world-frame arms followed it; 2026-12-04)
    base_ff_min_omega: float = 0.05
    # how the command follows the IK solution: "step" (the step limiter: the hand's motion + the gap halving every
    # gap_half_life, never crossing the solution, speed-ups within walk_acc_scale x the arm's acceleration caps) or
    # "anvil" (Anvil's walk: hand speed + floor; 2026-12-04, the walk's floor made a lagging command crawl back)
    walk: str = "step"
    step_ik_iters: int = 5                 # the step limiter's stepped solve: at most this many solve steps a tick
    # the stepped solve's trust region (m, the weighted metric: rotation through rot_weight, roll included): its pose
    # stays within this of the segment from the command to the stepped pose (a tube), and between the two ends; a
    # step the arm cannot take straight becomes the best move inside the tube instead of a far local minimum
    step_tube: float = 0.001
    # joint limits inside the solves (the owner, 2026-12-05: near a limit the binary hold flipped joints in and out and
    # the solution jumped): "smooth": a joint moving toward its range within limit_margin gets a growing cost
    # (limit_damping x ((margin - distance) / margin)^2 on its step), so the others take over gradually and it slows
    # into the limit; "hold": Anvil's rule (held on its limit, the rest make up) and its restart from rest
    limit_mode: str = "smooth"
    limit_margin: float = 0.15             # rad: the cost starts this far from a limit
    limit_damping: float = 2.0             # the cost at the limit (weighted-Jacobian units: J^T J is ~0.01-0.3)
    gap_half_life: float = 0.1             # s: the step limiter's gap halves this fast (independent of the loop rate)
    walk_acc_free: tuple = (1, 2, 3, 4, 5, 6, 7)   # joints (1-based) exempt from the speed-up limit: all (the owner,
                                           # 2026-12-04/05: the wrist first, then every joint; only their speed caps and the
                                           # lead bound; the arm node keeps its own limits). EXPERIMENTAL with the
                                           # TEMPORARY 10000 rad/s^2 arm acceleration caps (arm_type.yaml)
    walk_acc_scale: float = 1.0            # the step limiter's speed-ups, a share of the arm's own acceleration caps
                                           # (it enforces those: an unlimited command outran its limiter and was
                                           # re-synced to the measured joints, 2026-12-04); 0 = none

    def check(self) -> "IkSettings":
        if self.elbow_mode not in ("humanlike", "anvil"):
            raise ValueError(f"elbow_mode: humanlike | anvil, not {self.elbow_mode!r}")
        if not 1 <= int(self.max_iterations) <= 200:
            raise ValueError("max_iterations: 1..200")
        for k in ("residual_m", "tcp_max_mps"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{k}: finite and > 0")
        if not (math.isfinite(self.floor) and self.floor >= 0):      # 0: no floor boost (step) / hand speed only
            raise ValueError("floor: finite and >= 0")
        for k in ("residual_rad", "rot_weight"):
            v = getattr(self, k)
            if v is not None and (isinstance(v, bool) or not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0)):
                raise ValueError(f"{k}: null or finite and > 0")
        if self.limit_mode not in ("smooth", "hold"):
            raise ValueError(f"limit_mode: smooth | hold, not {self.limit_mode!r}")
        for k in ("limit_margin", "limit_damping"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{k}: finite and > 0")
        if not (math.isfinite(self.step_tube) and self.step_tube > 0):
            raise ValueError("step_tube: finite and > 0")
        if not 1 <= int(self.step_ik_iters) <= 50:
            raise ValueError("step_ik_iters: 1..50")
        if not (math.isfinite(self.damping_lambda_sq) and self.damping_lambda_sq >= 1e-6):
            raise ValueError("damping_lambda_sq: finite, >= 1e-6")
        if not 0.0 <= self.rest_gain <= 1.0:
            raise ValueError("rest_gain: 0..1")
        if not 0.0 <= self.vel_ff <= 1.0:
            raise ValueError("vel_ff: 0..1")
        if any(not 1 <= int(j) <= 7 for j in self.walk_acc_free):
            raise ValueError("walk_acc_free: joint numbers 1..7")
        if self.walk not in ("step", "anvil"):
            raise ValueError(f"walk: step | anvil, not {self.walk!r}")
        if not (math.isfinite(self.gap_half_life) and self.gap_half_life > 0):
            raise ValueError("gap_half_life: finite and > 0")
        if not (math.isfinite(self.ff_width) and self.ff_width > 0):
            raise ValueError("ff_width: finite and > 0")
        for k in ("k_base", "base_deadzone_m", "base_ff_min", "base_ff_min_omega", "walk_acc_scale", "ff_mid"):
            v = getattr(self, k)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{k}: finite, >= 0")
        for k, v in self.rest_q.items():
            if not np.all(np.isfinite(np.asarray(v, float))):
                raise ValueError(f"rest_q {k}: finite numbers")
        return self

    def updated(self, d: dict) -> "IkSettings":
        """These settings changed by ``d`` (any subset). ``d["preset"]`` (``PRESETS``) is applied first, then the
        other keys over it."""
        d = dict(d)
        preset = d.pop("preset", None)
        if preset is not None and preset not in PRESETS:
            raise ValueError(f"preset: one of {sorted(PRESETS)}, not {preset!r}")
        unknown = set(d) - set(asdict(self))
        if unknown:
            raise ValueError(f"unknown IK settings: {sorted(unknown)}")
        base = {**asdict(self), **PRESETS[preset]} if preset else asdict(self)
        s = IkSettings(**{**base, **d})
        s.max_iterations = int(s.max_iterations)
        s.step_ik_iters = int(s.step_ik_iters)
        for k in ("residual_rad", "rot_weight"):          # the page sends "" / null for the default
            v = getattr(s, k)
            if v == "" or v is None:
                setattr(s, k, None)
            elif not isinstance(v, bool):
                try:
                    setattr(s, k, float(v))
                except (TypeError, ValueError):
                    raise ValueError(f"{k}: null or a number") from None
        s.walk_acc_free = tuple(int(j) for j in s.walk_acc_free)
        s.rest_q = {k: [float(x) for x in v] for k, v in s.rest_q.items()}
        return s.check()

    def public(self) -> dict:
        d = asdict(self)
        d["notes"] = {
            "source": "Anvil's anvil-robotics 2.1.0 SDK, measured black-box (the owner's OpenArm is an Anvil robot): "
                      "solve_ik reproduced to machine precision on 1466 of 1500 random steps; the controller's walk, "
                      "posture step and speed caps by ticking its EePoseController (2026-12-03)",
            "ours": ["100 Hz, not their 500 Hz: rest_gain_match keeps their posture time constant; the floor caps "
                     "scale with dt",
                     "near a straight elbow with a joint on its limit their lean can differ (16 of 1111 measured steps)",
                     "the hand speed: the target's feedforward relative to the base (their QuestTeleop's estimate is "
                     "not measured)",
                     "joint speed caps: the arm's own (theirs: the URDF's top speeds)",
                     "a stale target: the WBC node's hold (theirs: hold after 100 ms)"]}
        return d


# Presets (``POST /ik/settings {"preset": ...}``): whole sets over the current settings (the base's keys are kept)
_BASE_KEYS = ("k_base", "base_deadzone_m", "base_ff_min", "base_ff_min_omega")
_IK_DEFAULT = {k: v for k, v in asdict(IkSettings()).items() if k not in _BASE_KEYS}
PRESETS = {
    "defaults": _IK_DEFAULT,
    # Anvil's teleop arm layer as their SDK runs it (measured 2026-12-03): their elbow rule and rest pose (rest_q
    # empty: ANVIL_REST), the IK defaults with their metric (m and rad 1:1, residuals 1 mm and 0.01 rad apart), the
    # walk floor and TCP cap, and no velocity feedforward to the motors
    # (their QuestTeleop's velocity_ff off: kd damps the measured velocity). Not here: their joint speed caps (the
    # URDF's top speeds; ours are the arm node's own), their MIT gains and gravity scales (the arm node's profile)
    "anvil": {**_IK_DEFAULT, "elbow_mode": "anvil", "vel_ff": 0.0, "walk": "anvil", "rot_weight": 1.0, "limit_mode": "hold",
              "residual_rad": 0.01, "max_iterations": 50},
}


@dataclass
class IkResult:
    q: np.ndarray
    converged: bool
    iterations: int
    residual_m: float
    residual_rad: float
    at_limit: bool
    restarted: bool = False


# Bit-identical, cheaper stand-ins for numpy calls made thousands of times a tick (the IK is mostly small-array call
# overhead: ~2.8k calls a tick; on the Pi the controller took 6-9 ms of the 10 ms tick, 2026-12-07). Each computes
# exactly what the numpy call does (tests/test_ik_teleop_control.py replays the controller against them).
def _clip(x, lo, hi):
    """np.clip(x, lo, hi): numpy's own definition, minimum(maximum(x, lo), hi), without its dispatch."""
    return _minimum(_maximum(x, lo), hi)


def _norm(v) -> float:
    """float(np.linalg.norm(v)) of a real vector: numpy's sqrt(x.dot(x)) (math.sqrt and np.sqrt both round
    correctly)."""
    v = np.asarray(v, dtype=float).ravel()
    return math.sqrt(v.dot(v))


def _allclose(a, b, atol: float) -> bool:
    """np.allclose(a, b, atol=atol) (rtol 1e-5): |a - b| <= atol + rtol |b|; non-finite values go to numpy's own."""
    if not (_isfinite(a).all() and _isfinite(b).all()):
        return bool(np.allclose(a, b, atol=atol))
    return bool((_abs(a - b) <= atol + 1e-5 * _abs(b)).all())


_minimum, _maximum, _abs, _isfinite = np.minimum, np.maximum, np.abs, np.isfinite


def _pose_error(T: pin.SE3, p, R) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(p, float) - T.translation, pin.log3(np.asarray(R, float) @ T.rotation.T)


def ff_scale(speed: float, mid: float, width: float) -> float:
    """The feedforward share for a hand speed: a logistic about ``mid`` of width ``width``, renormalized so a still hand
    gets exactly 0 and a fast one 1; ``mid`` <= 0: 1."""
    if mid <= 0:
        return 1.0
    s0 = 1.0 / (1.0 + math.exp(mid / width))
    s = 1.0 / (1.0 + math.exp(-(speed - mid) / width))
    return max(0.0, (s - s0) / (1.0 - s0))


def _fk(m, q: np.ndarray, *ees: str) -> None:
    """Forward kinematics at q with only these EEs' TCP frames placed (``m.update`` places every frame of the full
    robot model: most of a tick's cost on the Pi, 2026-12-04)."""
    pin.forwardKinematics(m.model, m.data, q)
    for e in ees:
        pin.updateFramePlacement(m.model, m.data, m.tcp[e])


def _damped_pinv(J: np.ndarray, lam2: float) -> np.ndarray:
    return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))


def rot_weight(s: "IkSettings", m, ee: str) -> float:
    """The position/rotation cost's weight (m per rad) for arm ``ee``: ``s.rot_weight``, or the fingertip length |tcp|."""
    if s.rot_weight is not None:
        return float(s.rot_weight)
    return _norm(m.ees[ee].tcp)


def _limit_cost(qa, dq, lo, hi, margin, peak):
    """The smooth joint-limit cost per joint: 0 farther than ``margin`` from the limit the step moves toward, rising
    as ((margin - distance) / margin)^2 to ``peak`` at it; a step away from a limit costs nothing."""
    dist = np.where(dq > 0, hi - qa, np.where(dq < 0, qa - lo, np.inf))
    x = _clip((margin - dist) / margin, 0.0, 1.0)
    return peak * x * x


def _null_pull(J, pull, qa, lo, hi, margin):
    """limit_mode smooth: the elbow's pull in the exact null space of J (the hand unmoved to first order), closest to
    ``pull`` in a metric that grows near each joint's range in the pull's direction: weight 1/(1 - x)^2 over the last
    ``margin`` (x from 0 to 1, as ``_limit_cost``), so the pull eases off a joint approaching its range and the others
    take it over; min (d - pull)^T W (d - pull) subject to J d = 0."""
    dist = np.where(pull > 0, hi - qa, np.where(pull < 0, qa - lo, np.inf))
    x = _clip((margin - dist) / margin, 0.0, 1.0)
    wi = _clip(1.0 - x, 1e-3, 1.0) ** 2                          # W^-1
    JW = J * wi
    lam = np.linalg.lstsq(JW @ J.T, JW @ pull, rcond=PINV_RCOND)[0]
    return pull - wi * (J.T @ lam)


def _smooth_dls(J, lam2, target, qa, lo, hi, margin, peak, passes=2):
    """Damped least squares with the smooth joint-limit cost: ``(J^T J + lam2 I + M)^-1 J^T target``, M = diag of
    the cost for the step's own direction (re-evaluated ``passes`` times: the direction decides which limit counts)."""
    n = J.shape[1]
    A0 = J.T @ J + lam2 * np.eye(n)
    b = J.T @ target
    dq = np.linalg.solve(A0, b)
    for _ in range(passes):
        mu = _limit_cost(qa, dq, lo, hi, margin, peak)
        if not mu.any():
            break
        dq = np.linalg.solve(A0 + np.diag(mu), b)
    return dq


def _step(m, base, arms, ee, p, R, d, g, rest, lo, hi, w=1.0, smooth=None):
    """One solve step, Anvil's as measured (module docstring, "Anvil's solver"), in the weighted metric (rotation
    times ``w``; Anvil's is ``w`` 1)."""
    iq, iv = m.arm_q[ee], m.arm_v[ee]
    qa = arms[ee]
    n = len(qa)
    q = m.config(base, arms)
    _fk(m, q, ee)
    ep, er = _pose_error(m.data.oMf[m.tcp[ee]], p, R)
    e = np.concatenate([ep, w * er])
    big = float(np.max(np.abs(ep)))
    if big > FAR:                                      # the whole 6-vector, by the largest world-axis position error
        e = e * (FAR / big)
    J = m.jacobian(q, ee)[:, iv]
    J[3:] *= w
    lam2 = d + float(e @ e)
    free = np.ones(n, bool)
    dq = np.zeros(n)
    if smooth is not None:                             # the smooth limit cost (limit_mode smooth): no holds
        dq = _smooth_dls(J, lam2, e, qa, lo, hi, *smooth)
        free[:] = True
    for _ in range(n + 1) if smooth is None else ():   # hold one joint a pass: the one furthest past its limit
        task = e - J[:, ~free] @ dq[~free]
        dq[free] = _damped_pinv(J[:, free], lam2) @ task
        x = qa + dq
        viol = np.where(free, np.maximum(x - hi, lo - x), -np.inf)
        if not (viol > 0).any():
            break
        k = int(np.argmax(viol))
        dq[k] = float(_clip(x[k], lo[k], hi[k])) - qa[k]
        free[k] = False
        if not free.any():
            break
    if g > 0:                                          # the lean toward rest: exact null space of J(q)
        r = g * (rest - qa - dq)
        x = qa + dq
        fixed = np.zeros(n, bool)
        ln = np.zeros(n)
        for _ in range(n + 1):
            fr = ~fixed
            ln = np.zeros(n)
            if fr.any():
                Jf = J[:, fr]
                ln[fr] = (np.eye(int(fr.sum())) - np.linalg.pinv(Jf) @ Jf) @ r[fr]
            push = fr & (((x >= hi) & (ln > LEAN_TOL)) | ((x <= lo) & (ln < -LEAN_TOL)))
            if not push.any():
                break
            fixed |= push
        beta = 1.0
        for i in range(n):
            if ln[i] > 0 and x[i] + ln[i] > hi[i] + LEAN_TOL:
                beta = min(beta, (hi[i] - x[i]) / ln[i])
            if ln[i] < 0 and x[i] + ln[i] < lo[i] - LEAN_TOL:
                beta = min(beta, (lo[i] - x[i]) / ln[i])
        dq = dq + max(beta, 0.0) * ln
    b = float(np.max(np.abs(dq)))
    if b > MAX_STEP:
        dq = dq * (MAX_STEP / b)
    return _clip(qa + dq, lo, hi)


class Core:
    """The compiled core (``load_core``): ``k`` the nbcore module (None: the pure path), ``info`` what /state shows
    (``controller_info``). A kernel failing at run time (a type it was not compiled for, a non-finite input numba's
    linalg refuses) counts in ``info["fallbacks"]`` and that solve runs the pure path, so the result is the same."""

    def __init__(self, k, info: dict):
        self.k, self.info = k, info

    def failed(self, e: Exception) -> None:
        self.info["fallbacks"] = self.info.get("fallbacks", 0) + 1
        self.info["last_fallback"] = f"{type(e).__name__}: {e}"[:300]


def _on(core) -> bool:
    return core is not None and core.k is not None


def _descend_c(k, m, base, others, ee, p, R, seed, d, lo, hi, w, n_it, done, smooth):
    """``_descend`` (limit_mode smooth, no lean) on the compiled core: one computeJointJacobians an iterate gives the
    pose (the convergence test) and the next step's Jacobian (the pure path places the joints twice, then the
    Jacobian); the numerics in ``k.ik_step``. Bit-identical to ``_descend``."""
    model, data, fid, iv, iq = m.model, m.data, m.tcp[ee], m.arm_v[ee], m.arm_q[ee]
    P, Rg = np.asarray(p, float), np.asarray(R, float)
    qt = m.config(base, others)
    margin, peak = smooth

    def errors(qa):
        q = qt.copy()
        q[iq] = qa
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacement(model, data, fid)
        T = data.oMf[fid]
        er = pin.log3(Rg @ T.rotation.T)
        ep, em, ea = k.pose_errors(P, T.translation, er)
        return ep, er, em, ea

    qa = k.clip(np.asarray(seed, float), lo, hi)
    it = 0
    ep, er, em, ea = errors(qa)
    while it < n_it and not done(em, ea):
        J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, iv]
        J[3:] *= w
        qa = k.ik_step(ep, er, J, J.T @ J, w, d, qa, lo, hi, margin, peak)
        it += 1
        ep, er, em, ea = errors(qa)
    return qa, it, done(em, ea), em, ea


def _descend(m, base, others, ee, p, R, seed, d, g, rest, lo, hi, w, n_it, done, smooth=None):
    """Solve steps (``_step``) from ``seed`` until ``done(em, ea)`` (the position and rotation residual norms) or
    ``n_it`` steps: (q, iterations, converged, em, ea)."""
    def errors(qa):
        _fk(m, m.config(base, {**others, ee: qa}), ee)
        ep, er = _pose_error(m.data.oMf[m.tcp[ee]], p, R)
        return _norm(ep), _norm(er)

    qa = _clip(np.asarray(seed, float), lo, hi)
    it = 0
    em, ea = errors(qa)
    while it < n_it and not done(em, ea):
        qa = _step(m, base, {**others, ee: qa}, ee, p, R, d, g, rest, lo, hi, w, smooth)
        it += 1
        em, ea = errors(qa)
    return qa, it, done(em, ea), em, ea


def solve_ik(m, base, arms: dict, ee: str, p, R, s: IkSettings, rest: np.ndarray, lean: bool = True,
             max_iterations: Optional[int] = None, core: Optional[Core] = None) -> IkResult:
    """Anvil's solve, as measured (module docstring), for arm ``ee`` with the base and the other arms fixed. ``arms``:
    every arm's joints (the seed for ``ee``). ``lean``: the rest lean in each step (``elbow_mode`` anvil). In the
    weighted metric (``rot_weight``); converged within ``residual_m`` there (``residual_rad`` set: Anvil's two
    separate tests). The anvil preset (``rot_weight`` 1, ``residual_rad`` 0.01) is Anvil's solve exactly. ``core``
    (``load_core``): limit_mode smooth without the lean runs on the compiled core (the same result)."""
    lo, hi = m.arm_limits(ee)
    rest = np.asarray(rest, float)
    n_it = int(max_iterations or s.max_iterations)
    g = s.rest_gain if lean else 0.0
    w = rot_weight(s, m, ee)
    others = {k: v for k, v in arms.items() if k != ee}
    smooth = (s.limit_margin, s.limit_damping) if s.limit_mode == "smooth" else None
    if s.residual_rad is None:
        def done(em, ea):
            return math.hypot(em, w * ea) <= s.residual_m
    else:
        def done(em, ea):
            return em <= s.residual_m and ea <= s.residual_rad

    def run(seed):
        if _on(core) and smooth is not None and g == 0:
            try:
                return _descend_c(core.k, m, base, others, ee, p, R, seed, float(s.damping_lambda_sq), lo, hi, w,
                                  n_it, done, (float(smooth[0]), float(smooth[1])))
            except Exception as e:  # noqa: BLE001 - the pure path instead (Core)
                core.failed(e)
        return _descend(m, base, others, ee, p, R, seed, s.damping_lambda_sq, g, rest, lo, hi, w, n_it, done, smooth)

    qa, it, ok, em, ea = run(arms[ee])
    at_lim = bool(np.any((qa <= lo) | (qa >= hi)))
    if not ok and at_lim and smooth is None:           # the bend may not reach: start over from rest
        q2, it2, ok2, em2, ea2 = run(_clip(rest, lo, hi))
        if ok2:
            return IkResult(q2, True, it + it2, em2, ea2, bool(np.any((q2 <= lo) | (q2 >= hi))), True)
        it += it2
    return IkResult(qa, ok, it, em, ea, at_lim)


def _solve_step_c(k, m, base, arms, ee, p, R, s, step_norm, p0, R0) -> IkResult:
    """``solve_step`` (limit_mode smooth, ``p0``/``R0`` given) on the compiled core: one computeJointJacobians an
    iterate (the pose and the Jacobian), the numerics in ``k.step_state`` / ``k.stepped``. Bit-identical."""
    lo, hi = m.arm_limits(ee)
    w = rot_weight(s, m, ee)
    wv = np.array([1.0, 1.0, 1.0, w, w, w])
    model, data, fid, iv, iq = m.model, m.data, m.tcp[ee], m.arm_v[ee], m.arm_q[ee]
    qt = m.config(base, {kk: v for kk, v in arms.items() if kk != ee})
    qa = k.clip(np.asarray(arms[ee], float), lo, hi)
    q0 = qa.copy()
    P, R, p0 = np.asarray(p, float), np.asarray(R, float), np.asarray(p0, float)
    R0T = R0.T
    seg = wv * np.concatenate([P - p0, pin.log3(R @ R0T)])
    L = _norm(seg)
    u = seg / L if L > 1e-15 else np.zeros(6)
    rad = float(s.step_tube)
    tol = STEP_RTOL * step_norm
    d, margin, peak = float(s.damping_lambda_sq), float(s.limit_margin), float(s.limit_damping)

    def state(qv):
        q = qt.copy()
        q[iq] = qv
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacement(model, data, fid)
        T = data.oMf[fid]
        Rc = T.rotation
        return k.step_state(T.translation, p0, P, pin.log3(Rc @ R0T), pin.log3(R @ Rc.T), wv)

    it, n_it = 0, int(s.step_ik_iters)
    dev, err, ne = state(qa)
    while it < n_it and ne > tol:
        Jw = wv[:, None] * pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, iv]
        qa = k.stepped(dev, err, Jw, Jw.T @ Jw, d, u, L, rad, qa, lo, hi, margin, peak)
        it += 1
        dev, err, ne = state(qa)
    for _ in range(6):                                  # as solve_step
        perp = dev - (dev @ u) * u
        if _norm(perp) <= 1.5 * rad and -rad <= float(dev @ u) <= L + rad:
            break
        qa = q0 + 0.5 * (qa - q0)
        dev, err, ne = state(qa)
    return IkResult(qa, ne <= tol, it, _norm(err[:3]), _norm(err[3:]) / w, bool(np.any((qa <= lo) | (qa >= hi))))


def solve_step(m, base, arms: dict, ee: str, p, R, s: IkSettings, step_norm: float, p0=None, R0=None,
               core: Optional[Core] = None) -> IkResult:
    """The step limiter's stepped solve: damped least-squares steps toward the stepped pose (p, R), seeded at the
    command (``arms[ee]``, whose pose is (p0, R0)), in the weighted metric (``rot_weight``, every rotation axis alike),
    local (no restart, no lean: the elbow is the null-space pull's), at most ``step_ik_iters`` steps, the same damping;
    inside a **trust region**: the pose stays within ``step_tube`` of the segment from the command's pose to (p, R)
    and between its ends. Each step's predicted pose change is clamped into the tube (along the segment to [0, L],
    across it to the radius) and the joints re-solved for the clamped change, so directions leading out are walled
    off. Joint ranges (``limit_mode``): smooth, a damping cost on each joint growing quadratically over the last
    ``limit_margin`` before the range in the step's direction (``limit_damping`` at the range; the range clip a
    backstop), so motion toward a range eases off and the others make up continuously; hold, a joint on its range
    that a step pushes further is held (the others make up). Converged when the weighted
    residual is within ``STEP_RTOL`` of the step's size; else the best move the tube allows. ``core``
    (``load_core``): limit_mode smooth with (p0, R0) given runs on the compiled core (the same result)."""
    if _on(core) and s.limit_mode == "smooth" and p0 is not None and R0 is not None:
        try:
            return _solve_step_c(core.k, m, base, arms, ee, p, R, s, step_norm, p0, R0)
        except Exception as e:  # noqa: BLE001 - the pure path instead (Core)
            core.failed(e)
    lo, hi = m.arm_limits(ee)
    w = rot_weight(s, m, ee)
    wv = np.array([1.0, 1.0, 1.0, w, w, w])
    others = {k: v for k, v in arms.items() if k != ee}
    iv = m.arm_v[ee]
    qa = _clip(np.asarray(arms[ee], float), lo, hi)
    q0 = qa.copy()
    if p0 is None or R0 is None:
        _fk(m, m.config(base, {**others, ee: qa}), ee)
        T0 = m.data.oMf[m.tcp[ee]]
        p0, R0 = np.array(T0.translation), np.array(T0.rotation)
    P, R = np.asarray(p, float), np.asarray(R, float)
    seg = wv * np.concatenate([P - p0, pin.log3(R @ R0.T)])          # the segment (weighted), from the command
    L = _norm(seg)
    u = seg / L if L > 1e-15 else np.zeros(6)
    rad = float(s.step_tube)
    tol = STEP_RTOL * step_norm
    smooth = s.limit_mode == "smooth"

    def state(q):
        _fk(m, m.config(base, {**others, ee: q}), ee)
        T = m.data.oMf[m.tcp[ee]]
        pc, Rc = np.array(T.translation), np.array(T.rotation)
        dev = wv * np.concatenate([pc - p0, pin.log3(Rc @ R0.T)])     # where it is, from the command (weighted)
        err = wv * np.concatenate([P - pc, pin.log3(R @ Rc.T)])       # what is left to the stepped pose
        return dev, err

    def clamp(dev):
        a = float(_clip(dev @ u, 0.0, L))
        perp = dev - (dev @ u) * u
        n = _norm(perp)
        if n > rad:
            perp = perp * (rad / n)
        return a * u + perp

    it = 0
    dev, err = state(qa)
    while it < int(s.step_ik_iters) and _norm(err) > tol:
        q = m.config(base, {**others, ee: qa})
        Jw = wv[:, None] * m.jacobian(q, ee)[:, iv]
        lam2 = s.damping_lambda_sq + float(err @ err)
        free = np.ones(len(qa), bool)
        dq = np.zeros(len(qa))
        target = clamp(dev + err) - dev                                  # this step's change, walled into the tube
        if smooth:                                                       # the range as a cost that grows near it
            dq = _smooth_dls(Jw, lam2, target, qa, lo, hi, s.limit_margin, s.limit_damping)
            d = Jw @ dq
            dq_t = clamp(dev + d) - dev
            if not _allclose(dq_t, d, 1e-12):
                dq = _smooth_dls(Jw, lam2, dq_t, qa, lo, hi, s.limit_margin, s.limit_damping)
        for _ in (range(len(qa)) if not smooth else ()):
            dq = np.zeros(len(qa))
            Jf = Jw[:, free]
            dq[free] = _damped_pinv(Jf, lam2) @ target
            d = Jw @ dq
            dq_t = clamp(dev + d) - dev                                   # its predicted change, walled again
            if not _allclose(dq_t, d, 1e-12):
                dq[free] = _damped_pinv(Jf, lam2) @ dq_t
            out = free & (((qa + dq) > hi) | ((qa + dq) < lo))
            if not out.any():
                break
            free &= ~out                                                 # held on its range: the others make up
            if not free.any():
                dq = np.zeros(len(qa))
                break
        big = float(np.max(np.abs(dq)))
        if big > MAX_STEP:
            dq *= MAX_STEP / big
        qa = _clip(qa + dq, lo, hi)
        it += 1
        dev, err = state(qa)
    # the linearisation's leftover: back off along the joint step until the pose is inside the tube (rarely needed)
    for _ in range(6):
        perp = dev - (dev @ u) * u
        if _norm(perp) <= 1.5 * rad and -rad <= float(dev @ u) <= L + rad:
            break
        qa = q0 + 0.5 * (qa - q0)
        dev, err = state(qa)
    em = _norm(err[:3])
    ea = _norm(err[3:]) / w
    return IkResult(qa, _norm(err) <= tol, it, em, ea, bool(np.any((qa <= lo) | (qa >= hi))))


def load_core() -> Core:
    """The compiled core (nbcore), or without numba the pure path's (``k`` None, ``info["why"]``). numba is imported
    only here (it is optional, and slow to import: never in the server process); ``IkController`` checks the core
    before it uses it (``_check_core``)."""
    try:
        import numba

        from . import nbcore
    except Exception as e:  # noqa: BLE001 - numba missing or broken: the pure path
        return Core(None, {"core": "numpy", "why": f"no numba ({type(e).__name__}: {e})"[:300]})
    return Core(nbcore, {"core": "numba", "numba": numba.__version__, "fallbacks": 0})


class IkController(QPController):
    """The split controller (module docstring). A ``QPController`` for its plumbing only (the arms' caps, kp and
    lead bound as the node sets them, the base helpers, the human-like posture terms); never solves the QP."""

    name = "ik"

    def __init__(self, model, cfg, wheels, settings: Optional[IkSettings] = None):
        super().__init__(model, cfg, wheels)
        self.ik = (settings or IkSettings()).check()
        self.sol: dict = {}            # per arm: the last IK solution (the next solve's seed)
        self._jids: dict = {}          # per arm: its joints' ids in the model (_origins)
        self._vp: dict = {}            # per arm: [ticks left, the human-like attractor, its diag] (POSTURE_EVERY)
        self._acc_free: dict = {}       # (walk_acc_free, n): the speed-up limit's exempt joints (_step_tail_c)
        # the compiled core (or the pure path), compiled / loaded from numba's cache and checked here, never in a tick
        t0 = time.perf_counter()
        self.core = load_core()
        if self.core.k is not None:
            try:
                bad = self._check_core()
            except Exception as e:  # noqa: BLE001 - whatever it is: the pure path
                bad = f"{type(e).__name__}: {e}"
            if bad is not None:
                self.core = Core(None, {"core": "numpy", "why": f"compiled core off: {bad}"[:300]})
            else:
                ks = self.core.k.KERNELS
                hits = sum(sum(k.stats.cache_hits.values()) for k in ks)
                misses = sum(sum(k.stats.cache_misses.values()) for k in ks)
                for k in ks:            # a type a tick has not been compiled for: a TypeError (the pure path), no JIT;
                    if k.signatures:    # one the check never ran this model has no use for (posture_null: 6 joints)
                        k.disable_compile()
                self.core.info["cache"] = f"{hits} loaded, {misses} compiled (this process)"
        self.core.info["warmup_s"] = round(time.perf_counter() - t0, 3)

    @property
    def info(self) -> dict:
        """/state's ``controller_info``: which numeric path runs (``Core.info``)."""
        return dict(self.core.info)

    def _check_core(self) -> Optional[str]:
        """The compiled core against the pure path on this machine (its BLAS / LAPACK, its numba), and the warm-up
        (every kernel runs with the ticks' own types): three ticks from deterministic joints to targets in reach, a
        longer move and out of reach, every arm, each path, with the default settings (every kernel the model uses
        runs); None when every dq and qd is the same bit for bit, else the difference."""
        from ..wbc.spec import parse_hints
        m, cfg = self.m, self.cfg
        nj = {e: len(m.arm_q[e]) for e in m.ees}
        hints = parse_hints({"base": {"mode": "locked"}}, cfg, list(m.ees), {}, nj)
        rng = np.random.default_rng(20261210)
        base = (0.3, -0.2, 0.4)
        core, pure, ik = self.core, Core(None, {}), self.ik
        self.ik = IkSettings()
        try:
            for reach in (0.02, 0.15, 0.6):
                q = {}
                for e in m.ees:
                    lo, hi = m.arm_limits(e)
                    q[e] = lo + (0.15 + 0.7 * rng.random(nj[e])) * (hi - lo)
                tgs = {}
                for e in m.ees:
                    _fk(m, m.config(base, q), e)
                    T = m.data.oMf[m.tcp[e]]
                    d = rng.normal(size=3)
                    tgs[e] = Target(np.array(T.translation) + d * (reach / _norm(d)),
                                    pin.exp3(rng.normal(size=3) * 0.3) @ T.rotation,
                                    np.concatenate([0.2 * rng.normal(size=3), 0.5 * rng.normal(size=3)]), 1.0, None,
                                    0.0, "reactive", 1)
                outs = []
                for c in (pure, core):
                    self.core = c
                    self.reset()
                    qc = {e: v.copy() for e, v in q.items()}
                    rows = []
                    for i in range(3):
                        ees = {e: EEState(qc[e].copy(), np.zeros(nj[e]), tgs[e], hints.ee(e, cfg), np.zeros(nj[e]),
                                          q_meas=qc[e].copy(), qd_meas=np.zeros(nj[e]), meas_age=0.0) for e in m.ees}
                        out = self.step(Snapshot(0.01 * i, base, np.zeros(3), ees, hints, velocity_age=0.0))
                        if out.status != "ok":
                            return f"a tick failed: {out.reason}"
                        for e in m.ees:
                            qc[e] = qc[e] + out.dq[e]
                        rows.append(np.concatenate([np.concatenate([out.dq[e], out.qd[e]]) for e in m.ees]))
                    outs.append(np.array(rows))
                if not np.array_equal(outs[0], outs[1]):
                    return f"not bit-identical here (reach {reach} m: max diff {np.max(np.abs(outs[0] - outs[1])):.1e})"
        finally:
            self.core, self.ik = core, ik
            self.reset()
        if core.info.get("fallbacks"):
            return f"a kernel failed: {core.info.get('last_fallback')}"
        return None

    def reset(self) -> None:
        super().reset()
        self.sol.clear()
        self._vp.clear()


    def configure(self, changes: dict) -> dict:
        """New IK settings over the current ones (``IkSettings.updated``: ValueError for unknown keys or bad values;
        the node's generic controller-settings hook); the next solve reseeds."""
        self.ik = self.ik.updated(changes)
        self.sol.clear()
        return self.ik.public()

    def rest(self, ee: str) -> np.ndarray:
        n = len(self.m.arm_q[ee])
        r = self.ik.rest_q.get(ee)
        if r is not None:
            return np.asarray(r, float)[:n]
        side = "left" if "left" in ee else "right" if "right" in ee else None
        if n == 7 and side and (self.m.ees[ee].arm_type or "").startswith("openarm"):
            return ANVIL_REST[side].copy()
        return np.zeros(n)

    def posture_gain(self) -> float:
        g = self.ik.rest_gain
        if not self.ik.rest_gain_match:
            return g
        return 1.0 - (1.0 - g) ** (ANVIL_LOOP_HZ * self.cfg.dt)

    # -- the base ------------------------------------------------------------------------------------

    def base_step(self, snap: Snapshot, dt: float) -> tuple[np.ndarray, Optional[str]]:
        fixed, why = self._fixed_twist(snap, dt)
        if fixed is not None:
            return fixed, why
        speed, omega, accel = effective_limits(snap.hints, self.cfg)
        x, y, yaw = snap.base
        p_ref, yaw_ref, v_ref, tol_p, tol_y = self._base_refs(snap)
        if v_ref is None and p_ref is None and yaw_ref is None:          # free: no reference, brake
            return self._step_toward(snap.base_prev, np.zeros(3), accel, dt), "no reference"
        v = np.zeros(3) if v_ref is None else np.asarray(v_ref, float).copy()
        if math.hypot(v[0], v[1]) < self.ik.base_ff_min:          # head sway: no linear feedforward
            v[:2] = 0.0
        if abs(v[2]) < self.ik.base_ff_min_omega:                 # head yaw jitter: no yaw-rate feedforward
            v[2] = 0.0
        k = self.ik.k_base
        if p_ref is not None:
            v[:2] += k * shrink(np.asarray(p_ref) - [x, y], self.ik.base_deadzone_m)
        if yaw_ref is not None:
            v[2] += k * shrink(wrap(yaw_ref - yaw), tol_y)
        c, s_ = math.cos(yaw), math.sin(yaw)
        body = np.array([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1], v[2]])
        body = self._limit_twist(body, speed, omega)
        return self._step_toward(snap.base_prev, body, accel, dt), None

    # -- the arms ------------------------------------------------------------------------------------

    def _origins(self, base, arms: dict, ee: str) -> np.ndarray:
        """The world positions of the arm's joint origins (j1..jn) at that configuration."""
        m = self.m
        jids = self._jids.get(ee)
        if jids is None:
            iv = set(int(v) for v in m.arm_v[ee])
            jids = self._jids[ee] = [j for j in range(1, m.model.njoints) if m.model.joints[j].idx_v in iv]
        pin.forwardKinematics(m.model, m.data, m.config(base, arms))    # joint origins only: no frames
        oMi = m.data.oMi
        return np.array([oMi[j].translation for j in jids])

    def _chord_scale(self, base, arms, ee, q0, dq, lim) -> float:
        """The uniform scale of dq so every joint origin's chord (FK, not the linearised travel) is within lim
        (Anvil's walk and posture caps); two refinements of the linear estimate."""
        o0 = self._origins(base, {**arms, ee: q0}, ee)
        k = 1.0
        for _ in range(3):
            c = float(np.max(np.linalg.norm(self._origins(base, {**arms, ee: q0 + k * dq}, ee) - o0, axis=1)))
            if c <= lim * (1 + 1e-9) or c <= 0:
                break
            k *= lim / c
        return min(k, 1.0)

    @staticmethod
    def _extrapolated(tg):
        """The target carried along its own twist since it was received (``age``; the twist already fades with the
        node's ff_scale past ff_timeout): datagrams come at 50-72 Hz into a 100 Hz loop, and a held pose made the
        position IK's command move in bursts every other tick, its velocity feedforward jumping 0.5-1 rad/s a tick
        (a 50 Hz tremble through kd; 2026-12-04 on the robot). The QP rode through it on its own feedforward."""
        a = float(tg.age) if math.isfinite(tg.age) else 0.0
        if a <= 0 or not np.any(tg.v):
            return tg
        a = min(a, 0.1)                                   # never further than ff_timeout's worth
        R = pin.exp3(np.asarray(tg.v[3:], float) * a) @ tg.R
        return Target(tg.p + np.asarray(tg.v[:3], float) * a, R, tg.v, tg.ff_scale, tg.gripper, tg.age, tg.kind,
                      tg.id)

    def _hand_twist(self, snap: Snapshot, e: EEState, p_cmd: np.ndarray) -> np.ndarray:
        """The hand's twist relative to the base (world axes, [v; w]): the target's feedforward (quest_teleop's
        60 ms least-squares slope of the hand) minus the base's rigid-body motion at the hand."""
        v = np.asarray(e.target.v, float).copy()
        x, y, yaw = snap.base
        bp = np.asarray(snap.base_prev, float)
        c, s_ = math.cos(yaw), math.sin(yaw)
        rx, ry = p_cmd[0] - x, p_cmd[1] - y
        v[0] -= c * bp[0] - s_ * bp[1] - bp[2] * ry          # base linear + w x r, w about z
        v[1] -= s_ * bp[0] + c * bp[1] + bp[2] * rx
        v[5] -= bp[2]
        return v

    def _lead_window(self, name: str, e: EEState, dt: float):
        """(lo, hi): the step's per-joint displacement bounds from the lead bound on the latest reading: the next
        command within lead = lead_torque / kp (at most the arm's max_lead) of the measured joints, so the servo's
        push kp (q_cmd - q) stays within lead_torque. Nothing extrapolated: the readings are one tick old at most.
        (Was the WBC's window, which adds the measured joints carried along their velocity over age + lead_delay:
        ~0.4 rad past a 5 rad/s wrist, beyond the node's resync, a 15 Hz sawtooth on 2026-12-05; then that window
        capped at 0.8 of the resync distance.) Outside it (a sudden blockage): back toward it no faster than the
        joint speed cap. None without a reading."""
        if e.q_meas is None or not np.all(np.isfinite(e.q_meas)):
            return None
        vm = self.caps[name][0]
        lead = self.lead(name)
        q_cmd = np.asarray(e.q_cmd, float)
        qm = np.asarray(e.q_meas, float)
        hi = np.maximum(qm + lead - q_cmd, -vm * dt)
        lo = np.minimum(np.minimum(qm - lead - q_cmd, vm * dt), hi)
        return lo, hi, {"lead": lead, "dev": q_cmd - qm}

    def _step_limits(self, name: str, e: EEState, q_cmd: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """(up, down): every joint's largest step up and down (>= 0) within its speed cap, speed-up limit
        (walk_acc_scale x the arm's acceleration cap, from its measured velocity: at most (|qd| + a dt) dt in the
        direction it already moves, a dt^2 against it; slowing down never limited), the lead bound on the latest
        reading (``_lead_window``) and range (``limit_mode`` hold; smooth leaves the range to the solve's cost and the
        per-joint damper, so a joint near its range never freezes the whole step)."""
        n = len(q_cmd)
        vm, acc = self.caps[name]
        up, down = np.full(n, vm * dt), np.full(n, vm * dt)
        if self.ik.walk_acc_scale > 0:
            qd_m = np.zeros(n) if e.qd_meas is None else np.nan_to_num(np.asarray(e.qd_meas, float))
            a = acc * self.ik.walk_acc_scale
            free = np.zeros(n, bool)
            free[[j - 1 for j in self.ik.walk_acc_free if j <= n]] = True
            up = np.where(free, up, np.minimum(up, (np.maximum(qd_m, 0.0) + a * dt) * dt))
            down = np.where(free, down, np.minimum(down, (np.maximum(-qd_m, 0.0) + a * dt) * dt))
        lw = self._lead_window(name, e, dt)
        if lw is not None:
            up = np.minimum(up, np.maximum(lw[1], 0.0))
            down = np.minimum(down, np.maximum(-lw[0], 0.0))
        if self.ik.limit_mode != "smooth":                               # smooth: the solve's cost and the damper
            lo, hi = self.m.arm_limits(name)
            up = np.minimum(up, np.maximum(hi - q_cmd, 0.0))
            down = np.minimum(down, np.maximum(q_cmd - lo, 0.0))
        return up, down

    def _uniform_scale(self, name: str, e: EEState, q_cmd: np.ndarray, dq: np.ndarray, dt: float,
                       lims=None) -> float:
        """The largest s in [0, 1] keeping s dq within every joint's ``_step_limits`` in its direction (a joint
        stepping <= 1e-15 unconstrained)."""
        mag = np.abs(dq)
        nz = mag > 1e-15
        if not nz.any():
            return 1.0
        up, down = lims if lims is not None else self._step_limits(name, e, q_cmd, dt)
        lim = np.where(dq > 0, up, down)
        return max(0.0, min(1.0, float(np.min(lim[nz] / mag[nz]))))

    @staticmethod
    def _headroom(dq: np.ndarray, dqn: np.ndarray, lims) -> float:
        """The largest k in [0, 1] keeping dq + k dqn within ``lims`` = (up, down) (``_uniform_scale`` >= 1),
        exact: per joint the step must stay in [-down, up] (or within 1e-15 of zero: unconstrained; aimed at half
        that, clear of rounding), an interval in k around 0 (dq fits), so k is the least upper end. (Was a 12-step bisection on ``_uniform_scale``: 13 calls
        an arm a tick, 13 % of the Pi's control thread on 2026-12-10, and up to 2^-12 short.)"""
        up, down = lims
        pos, neg = dqn > 0, dqn < 0
        k = 1.0
        if pos.any():
            k = min(k, float(np.min((np.maximum(up[pos], 5e-16) - dq[pos]) / dqn[pos])))
        if neg.any():
            k = min(k, float(np.min((np.maximum(down[neg], 5e-16) + dq[neg]) / -dqn[neg])))
        return max(0.0, k)

    def _k(self, kernel: str, *args):
        """The compiled core's ``kernel`` on args, or None (no core, or it failed: ``Core.failed``): the pure path."""
        k = self.core.k
        if k is None:
            return None
        try:
            return getattr(k, kernel)(*args)
        except Exception as ex:  # noqa: BLE001 - the pure path instead (Core)
            self.core.failed(ex)
            return None

    def _step_tail_c(self, name: str, e: EEState, q_cmd, dqh, dqn, dt: float):
        """The step walk from the hand's step and the pull to the clipped command step on the compiled core
        (``nbcore.step_tail``: ``_step_limits``, ``_uniform_scale``, ``_headroom``, the lead backstop, the damper, the
        range): (dq, scale, the backstop bound, the lead diag or None), or None (the pure path)."""
        s = self.ik
        n = len(q_cmd)
        vm, acc = self.caps[name]
        qd_m = np.zeros(n) if e.qd_meas is None else np.nan_to_num(np.asarray(e.qd_meas, float))
        key = (tuple(s.walk_acc_free), n)
        free = self._acc_free.get(key)
        if free is None:
            free = self._acc_free[key] = np.zeros(n, bool)
            free[[j - 1 for j in s.walk_acc_free if j <= n]] = True
        use_qm = e.q_meas is not None and bool(np.all(np.isfinite(e.q_meas)))
        qm = np.asarray(e.q_meas, float) if use_qm else q_cmd
        lead = self.lead(name)
        lo, hi = self.m.arm_limits(name)
        out = self._k("step_tail", q_cmd, dqh, dqn, vm, acc, float(s.walk_acc_scale), free, qd_m, qm, use_qm, lead,
                      lo, hi, float(dt), s.limit_mode == "smooth")
        if out is None:
            return None
        ld = {"lead": [float(v) for v in lead], "dev": [float(v) for v in q_cmd - qm]} if use_qm else None
        return (*out, ld)

    def _posture_step(self, snap, name, e, q_full, qa, diag, dt) -> np.ndarray:
        """One posture step on the solution, in the tip's null space (module docstring, 2)."""
        m, s = self.m, self.ik
        iv = m.arm_v[name]
        lo, hi = m.arm_limits(name)
        J = m.jacobian(q_full, name)[:, iv]                  # (computeJointJacobians runs the kinematics)
        if s.elbow_mode == "anvil" or name not in self.human.arms:
            # Anvil's: g (I - J+ J)(rest - q), exact pseudo-inverse; nothing below the deadband; every joint origin
            # within floor dt
            res = self._k("posture_null", J, float(self.posture_gain()), self.rest(name), qa)
            if res is not None:
                ln, big = res
            else:
                ln = self.posture_gain() * (np.eye(len(qa)) - np.linalg.pinv(J) @ J) @ (self.rest(name) - qa)
                big = float(np.max(np.abs(ln)))
            if big < POSTURE_DEADBAND * ANVIL_LOOP_HZ * dt:   # theirs per 2 ms tick
                return qa
            arms = {k: e_.q_cmd for k, e_ in snap.ees.items()}
            ln = ln * self._chord_scale(snap.base, arms, name, qa, ln, s.floor * dt)
            return _clip(qa + ln, lo, hi)
        else:
            # the human-like attractor (a joint velocity, slow: <= null_posture_speed) is refreshed every
            # POSTURE_EVERY ticks and applied every tick (its kinematics and gravity derivatives were half a tick)
            cache = self._vp.get(name)
            if cache is None or cache[0] <= 0:
                human, cfg = self.human, self.cfg
                human.cfg = cfg
                human.prepare(q_full)
                _, sv, Vt = np.linalg.svd(J)
                basis = Vt[int(np.sum(sv > 1e-6 * max(sv[0], 1e-12))):].T
                terms = human.terms(name, snap.base, np.asarray(e.target.v[:3], float), dt * POSTURE_EVERY, diag,
                                    basis, e.target, snap.t, e.swivel_hint)
                wn = float(sum(w for w, _ in terms))
                vp = sum((w * v for w, v in terms), np.zeros(len(qa))) / wn if wn > 0 else np.zeros(len(qa))
                cap = cfg.null_posture_speed
                hs = ((diag.get("swivel") or {}).get(name) or {}).get("hint")
                if hs and hs["weight"] > 0:
                    cap += hs["weight"] * max(cfg.swivel_hint_speed - cap, 0.0)
                nv_ = _norm(vp)
                if nv_ > cap:
                    vp *= cap / nv_
                cache = [POSTURE_EVERY, vp, ((diag.get("swivel") or {}).get(name)), self.human.psi_acc.get(name)]
                self._vp[name] = cache
            else:                                             # the stream's swivel columns between refreshes
                if cache[2] is not None:
                    diag.setdefault("swivel", {})[name] = cache[2]
            if cache[3] is not None:
                diag.setdefault("swivel_cont", {})[name] = cache[3]
            cache[0] -= 1
            vp = cache[1]
            N = np.eye(len(qa)) - _damped_pinv(J, s.damping_lambda_sq) @ J
            return _clip(qa + N @ (vp * dt), lo, hi)

    def _arm(self, snap: Snapshot, name: str, e: EEState, arms: dict, diag: dict, dt: float) -> tuple:
        """(dq, qd, limited) for one arm this tick."""
        m, s = self.m, self.ik
        n = len(e.q_cmd)
        q_cmd = np.asarray(e.q_cmd, float)
        tg = self._extrapolated(e.target)
        reseed = name not in self.sol
        if reseed:      # tracking (re)starts (arming, after a hold, a reset): from the measured joints (Anvil's
            # reseed_ik on a clutch); the target id changes with every datagram, so it is not a reseed signal
            seed = np.asarray(e.q_meas, float) if e.q_meas is not None and np.all(np.isfinite(e.q_meas)) else q_cmd
        else:
            seed = self.sol[name]
        anvil = s.elbow_mode == "anvil" or name not in self.human.arms
        rest = self.rest(name) if anvil else np.asarray(e.posture, float)[:n]
        # the tick's solve leans nowhere (Anvil's EePoseController solves with rest_gain 0, measured): the posture
        # step below does all the leaning; rest stays the restart point
        r = solve_ik(m, snap.base, {**arms, name: seed}, name, tg.p, tg.R, s, rest, lean=False,
                     core=self.core)
        qa = r.q
        if n > 6:                                                    # one posture step a tick
            qa = self._posture_step(snap, name, e, m.config(snap.base, {**arms, name: qa}), qa, diag, dt)
        self.sol[name] = qa.copy()
        q_full = m.config(snap.base, arms)
        nb = self.core.k is not None
        if nb:                          # one computeJointJacobians: the command's pose and its Jacobian (the same)
            pin.computeJointJacobians(m.model, m.data, q_full)
            pin.updateFramePlacement(m.model, m.data, m.tcp[name])
        else:
            _fk(m, q_full, name)
        p_cmd = np.array(m.data.oMf[m.tcp[name]].translation)
        R_cmd = np.array(m.data.oMf[m.tcp[name]].rotation)
        vm = self.caps[name][0]
        tw = self._hand_twist(snap, e, p_cmd)                          # the relative hand twist (world)
        J = (pin.getFrameJacobian(m.model, m.data, m.tcp[name], pin.LOCAL_WORLD_ALIGNED) if nb
             else m.jacobian(q_full, name))[:, m.arm_v[name]]
        qd_hand = self._k("damped_pinv_mv", J, J @ J.T, float(s.damping_lambda_sq), tw) if nb else None
        if qd_hand is None:
            qd_hand = _damped_pinv(J, s.damping_lambda_sq) @ tw       # the hand's motion in joint space
        e0 = qa - q_cmd                                                # the gap to the solution, per joint
        scale, v_lim = 1.0, math.nan
        tail = None
        if s.walk == "anvil":
            # Anvil's walk: along the line to the solution, every joint origin's chord within (hand speed + floor) dt,
            # then one uniform scale for the joint speed caps and the TCP speed
            v_lim = _norm(tw[:3]) + s.floor
            scale = self._chord_scale(snap.base, arms, name, q_cmd, e0, v_lim * dt) if np.any(e0) else 1.0
            big = float(np.max(np.abs(scale * e0) / (vm * dt)))
            if big > 1.0:
                scale /= big
            tcp = _norm(J[:3] @ (scale * e0))
            if tcp > s.tcp_max_mps * dt:
                scale *= s.tcp_max_mps * dt / tcp
            dq = e0 * scale
        else:
            # the step limiter (the owner's, 2026-12-04/05), in Cartesian space: the pose gap e (6D, the weighted
            # metric: rotation times rot_weight), every term along it (the hand's twist projected onto it, the decay,
            # Anvil's floor walk): one scalar lambda, clipped to [-1, 1] (never crosses the target, never more than
            # the gap away); the hand's step is the IK solve to the stepped pose FK(q_cmd) + lambda e, seeded at the
            # command (local; a joint on its range held inside it): straight when feasible, else as close as the
            # arm gets (the linear straight-or-stop froze the hand at reach and orientation limits, 2026-12-05); the
            # null space pulls the elbow toward the IK solution's; then ONE scale for every joint's limits (speed
            # caps, speed-ups from the measured velocity, range), so a limit slows the hand along its path
            c = 1.0 - 0.5 ** (dt / s.gap_half_life)
            w = rot_weight(s, m, name)
            wv = np.array([1.0, 1.0, 1.0, w, w, w])                          # the weighted metric
            ex = np.concatenate([tg.p - p_cmd, pin.log3(np.asarray(tg.R, float) @ R_cmd.T)])
            ew = wv * ex
            n2 = float(ew @ ew)
            lam = 0.0
            if n2 > 1e-18:
                lam = float(_clip(float((wv * tw) @ ew) / n2 * dt + c + min(1.0, s.floor * dt / math.sqrt(n2)),
                                 -1.0, 1.0))
            lo, hi = m.arm_limits(name)
            dqh = np.zeros(n)
            st = None
            step_norm = abs(lam) * math.sqrt(max(n2, 0.0))
            if step_norm > 1e-12:
                p_s = p_cmd + lam * ex[:3]
                R_s = pin.exp3(lam * ex[3:]) @ R_cmd
                st = solve_step(m, snap.base, arms, name, p_s, R_s, s, step_norm, p_cmd, R_cmd, core=self.core)
                dqh = st.q - q_cmd
            # the elbow's pull: exact null space of J at the command (the hand unmoved to first order), a joint on its
            # range that it pushes further fixed (the null space re-taken without it)
            dqn = np.zeros(n)
            free = np.ones(n, bool)
            pull = c * e0
            if s.limit_mode == "smooth" and np.any(pull):
                dqn = self._k("null_pull", J, pull, q_cmd, lo, hi, float(s.limit_margin), PINV_RCOND) if nb else None
                if dqn is None:
                    dqn = _null_pull(J, pull, q_cmd, lo, hi, s.limit_margin)
                free[:] = False                                        # the hold loop below is hold mode's
            for _ in range(n if free.any() else 0):
                if not free.any() or not np.any(pull[free]):
                    break
                Jf = J[:, free]
                dqn = np.zeros(n)
                dqn[free] = (np.eye(int(free.sum())) - np.linalg.pinv(Jf, rcond=PINV_RCOND) @ Jf) @ pull[free]
                push = free & (((q_cmd >= hi - LIMIT_HOLD) & (dqn > 1e-15)) | ((q_cmd <= lo + LIMIT_HOLD) & (dqn < -1e-15)))
                if not push.any():
                    break
                free &= ~push
                dqn = np.zeros(n)
            diag.setdefault("step", {})[name] = {
                "lambda": lam, "gap": math.sqrt(max(n2, 0.0)),
                "iterations": st.iterations if st else 0, "converged": st.converged if st else True,
                "residual": math.hypot(st.residual_m, w * st.residual_rad) if st else 0.0,
                "dq": float(np.max(np.abs(dqh)))}
            # the hand first (its own uniform scale), the elbow's pull only in the headroom left (never slows the hand)
            tail = self._step_tail_c(name, e, q_cmd, dqh, dqn, dt) if nb else None   # all of it to the range clip
            if tail is None:
                lims = self._step_limits(name, e, q_cmd, dt)
                scale = self._uniform_scale(name, e, q_cmd, dqh, dt, lims)
                dq = scale * dqh
                if np.any(dqn):
                    dq = dq + self._headroom(dq, dqn, lims) * dqn
        limited = "none"
        if tail is not None:
            dq, scale, bound, ld = tail
            if bound:
                limited = "lead"
                diag["lead_binding"] = True
            if ld is not None:
                diag.setdefault("lead", {})[name] = ld
        else:
            lw = self._lead_window(name, e, dt)                        # the backstop (the scale already keeps
            if lw is not None:                                         # the hand's step and the pull inside it)
                lo_d, hi_d, ld = lw
                dq_c = _clip(dq, lo_d, hi_d)
                if np.any(np.abs(dq_c - dq) > 1e-9 * dt):
                    limited = "lead"
                    diag["lead_binding"] = True
                dq = dq_c
                diag.setdefault("lead", {})[name] = {k: [float(v) for v in vv] for k, vv in ld.items()}
            lo, hi = m.arm_limits(name)
            if s.limit_mode == "smooth":                                 # the damper: a step covers at most LIMIT_GAIN
                dq = _clip(dq, -LIMIT_GAIN * np.maximum(q_cmd - lo, 0.0),  # of the room left (continuous in q; the
                          LIMIT_GAIN * np.maximum(hi - q_cmd, 0.0))      # cost has already eased it off)
            dq = _clip(q_cmd + dq, lo, hi) - q_cmd
        if r.at_limit and limited == "none":
            limited = "joint_limit"
        if not r.converged:
            limited = "reach"
        diag.setdefault("ik", {})[name] = {"converged": r.converged, "iterations": r.iterations,
                                           "residual_m": r.residual_m, "residual_rad": r.residual_rad,
                                           "restarted": r.restarted, "reseed": reseed, "walk": s.walk,
                                           "walk_scale": scale, "v_lim": v_lim}
        diag["solves"] = diag.get("solves", 0) + r.iterations
        # the velocity reference: the operator's intended motion (the hand twist through J), faded in with the
        # fingertips' speed; never a velocity derived from position steps (solution noise x 1/dt: the 2026-12-04
        # shake). Within the joint speed caps
        qd = np.zeros(n)
        if s.vel_ff > 0:
            # a sphere of fingertip radius around the wrist centre (the TCP): |v| + |w| |tcp|, every rotation axis
            # alike (the tip point itself, |v + w x r|, counted a roll about the gripper's axis as still)
            speed = _norm(tw[:3]) + _norm(tw[3:]) * _norm(m.ees[name].tcp)
            k = s.vel_ff * ff_scale(speed, s.ff_mid, s.ff_width)
            diag.setdefault("ff_scale", {})[name] = k
            if k > 0:
                qd = k * qd_hand
                big = float(np.max(np.abs(qd) / vm))
                if big > 1.0:
                    qd /= big
        return dq, qd, limited

    # -- the tick ------------------------------------------------------------------------------------

    def step(self, snap: Snapshot) -> Output:
        t0 = time.perf_counter()
        try:
            out = self._ik_step(snap)
        except Exception as e:  # noqa: BLE001 - a failure is a fault, never an exception in the loop
            out = self._zero(snap, "error", f"{type(e).__name__}: {e}")
        out.solve_ms = (time.perf_counter() - t0) * 1e3
        return out

    def _ik_step(self, snap: Snapshot) -> Output:
        dt = snap.dt or self.cfg.dt
        m = self.m
        diag: dict = {"err_pos": {}, "err_rot": {}, "manip": {}, "reach": {}, "limited_ees": {}}
        twist, why = self.base_step(snap, dt)
        arms = {k: np.asarray(e.q_cmd, float) for k, e in snap.ees.items()}
        dq, qd = {}, {}
        limited = "none"
        hold = snap.hold
        for name, e in snap.ees.items():
            n = len(e.q_cmd)
            if hold or e.target is None:
                dq[name], qd[name] = np.zeros(n), np.zeros(n)
                self.sol.pop(name, None)
                self._vp.pop(name, None)

                continue
            tg = e.target
            if not (np.all(np.isfinite(tg.p)) and np.all(np.isfinite(tg.R)) and np.all(np.isfinite(tg.v))):
                raise ValueError(f"{name}: non-finite target")
            dq[name], qd[name], lim = self._arm(snap, name, e, arms, diag, dt)
            if lim != "none":
                diag["limited_ees"][name] = lim
                order = ["reach", "joint_limit", "lead"]
                if limited == "none" or order.index(lim) < order.index(limited):
                    limited = lim
        # the commanded EE after this tick's step vs the target (the stream's err columns)
        q_next = m.config(snap.base, {k: arms[k] + dq[k] for k in arms})
        _fk(m, q_next, *[k for k, e in snap.ees.items() if e.target is not None])
        for name, e in snap.ees.items():
            if e.target is None:
                continue
            ep, er = _pose_error(m.data.oMf[m.tcp[name]], e.target.p, e.target.R)
            diag["err_pos"][name], diag["err_rot"][name] = _norm(ep), _norm(er)
        diag["wheel_max"] = self._wheel_max(twist)
        return Output("ok", np.asarray(twist, float), dq, qd, base_fixed=why, limited_by=limited, diag=diag)
