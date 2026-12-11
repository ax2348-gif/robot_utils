"""The IK controller's compiled numeric core (docs/ik_teleop.md "The compiled core"): numba versions of control.py's
per-tick numerics, each the numpy code's operations in its order (and numpy's array layouts before each BLAS call), so
the results are the pure path's bit for bit. BLAS / LAPACK calls (np.dot, @, solve, svd, lstsq) go to the same
routines through scipy's bindings; J^T J and J J^T, which numpy computes by syrk (numba has only gemm: other
roundings), come in from numpy. No fastmath. Kinematics stay pinocchio's (WbcModel), in Python.

Imported only by ``control.load_core`` (numba is optional, and slow to import); ``IkController`` compiles these (or
loads them from the ``cache=True`` files) and checks them against the pure path at construction."""
from __future__ import annotations

import math

import numba
import numpy as np

FASTMATH = False            # off: no gain, not bit-identical (docs/ik_teleop.md "The compiled core")
MAX_STEP = math.pi / 4      # control.MAX_STEP
FAR = 10.0                  # control.FAR
LIMIT_GAIN = 0.5            # control.LIMIT_GAIN

_jit = numba.njit(cache=True, fastmath=FASTMATH)


@_jit
def _mx(a, b):
    """np.maximum of two floats (a NaN propagates; a tie keeps a)."""
    return a if (a >= b or a != a) else b


@_jit
def _mn(a, b):
    """np.minimum of two floats."""
    return a if (a <= b or a != a) else b


@_jit
def clip(x, lo, hi):
    """control._clip: minimum(maximum(x, lo), hi) elementwise."""
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        out[i] = _mn(_mx(x[i], lo[i]), hi[i])
    return out


@_jit
def _amax_abs(x):
    """float(np.max(np.abs(x))): NaN if any is."""
    r = -np.inf
    for i in range(x.shape[0]):
        a = abs(x[i])
        if a != a:
            return a
        if a > r:
            r = a
    return r


@_jit
def _limit_cost(qa, dq, lo, hi, margin, peak):
    """control._limit_cost."""
    n = qa.shape[0]
    mu = np.empty(n)
    for i in range(n):
        if dq[i] > 0:
            dist = hi[i] - qa[i]
        elif dq[i] < 0:
            dist = qa[i] - lo[i]
        else:
            dist = np.inf
        x = _mn(_mx((margin - dist) / margin, 0.0), 1.0)
        mu[i] = peak * x * x
    return mu


@_jit
def _smooth_dls(J, G, lam2, target, qa, lo, hi, margin, peak):
    """control._smooth_dls (passes 2) with G = J^T J from numpy."""
    n = G.shape[0]
    A0 = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            A0[i, j] = G[i, j] + lam2 * (1.0 if i == j else 0.0)        # J^T J + lam2 * eye
    b = J.T @ target
    dq = np.linalg.solve(A0, b)
    for _ in range(2):
        mu = _limit_cost(qa, dq, lo, hi, margin, peak)
        if not mu.any():
            break
        A = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                A[i, j] = A0[i, j] + (mu[i] if i == j else 0.0)          # A0 + np.diag(mu)
        dq = np.linalg.solve(A, b)
    return dq


@_jit
def pose_errors(P, t, er):
    """(P - t, |P - t|, |er|): _pose_error's position part and both norms (control._norm)."""
    ep = P - t
    return ep, math.sqrt(np.dot(ep, ep)), math.sqrt(np.dot(er, er))


@_jit
def ik_step(ep, er, J, G, w, d, qa, lo, hi, margin, peak):
    """control._step, limit_mode smooth, no lean: the next joints. J: the arm's columns, rotation rows times w; G its
    J^T J."""
    e = np.empty(6)
    for i in range(3):
        e[i] = ep[i]
        e[3 + i] = w * er[i]
    big = _amax_abs(ep)
    if big > FAR:
        e = e * (FAR / big)
    lam2 = d + np.dot(e, e)
    dq = _smooth_dls(J, G, lam2, e, qa, lo, hi, margin, peak)
    b = _amax_abs(dq)
    if b > MAX_STEP:
        dq = dq * (MAX_STEP / b)
    return clip(qa + dq, lo, hi)


@_jit
def step_state(pc, p0, P, ld, le, wv):
    """solve_step's state(): (dev, err, |err|) from the pose pc and the two log3s (from the command, to the stepped
    pose)."""
    dev, err = np.empty(6), np.empty(6)
    for i in range(3):
        dev[i] = wv[i] * (pc[i] - p0[i])
        dev[3 + i] = wv[3 + i] * ld[i]
        err[i] = wv[i] * (P[i] - pc[i])
        err[3 + i] = wv[3 + i] * le[i]
    return dev, err, math.sqrt(np.dot(err, err))


@_jit
def _clamp(dev, u, L, rad):
    """solve_step's clamp(): into the tube."""
    du = np.dot(dev, u)
    a = _mn(_mx(du, 0.0), L)
    perp = dev - np.dot(dev, u) * u
    n = math.sqrt(np.dot(perp, perp))
    if n > rad:
        perp = perp * (rad / n)
    return a * u + perp


@_jit
def _allclose(a, b, atol):
    """control._allclose: np.allclose(a, b, atol=atol), rtol 1e-5 (numpy's isclose on non-finite values too)."""
    for i in range(a.shape[0]):
        x, y = a[i], b[i]
        if not ((abs(x - y) <= atol + 1e-5 * abs(y) and np.isfinite(y)) or x == y):
            return False
    return True


@_jit
def stepped(dev, err, Jw, G, d, u, L, rad, qa, lo, hi, margin, peak):
    """One iterate of solve_step's loop, limit_mode smooth: the next joints. Jw: the arm's weighted columns, G its
    J^T J."""
    lam2 = d + np.dot(err, err)
    target = _clamp(dev + err, u, L, rad) - dev
    dq = _smooth_dls(Jw, G, lam2, target, qa, lo, hi, margin, peak)
    dd = Jw @ dq
    dq_t = _clamp(dev + dd, u, L, rad) - dev
    if not _allclose(dq_t, dd, 1e-12):
        dq = _smooth_dls(Jw, G, lam2, dq_t, qa, lo, hi, margin, peak)
    big = _amax_abs(dq)
    if big > MAX_STEP:
        dq = dq * (MAX_STEP / big)
    return clip(qa + dq, lo, hi)


@_jit
def null_pull(J, pull, qa, lo, hi, margin, rcond):
    """control._null_pull. J: the arm's columns (F order, as numpy has them: the products' layouts are numpy's)."""
    n = J.shape[1]
    wi = np.empty(n)
    for i in range(n):
        if pull[i] > 0:
            dist = hi[i] - qa[i]
        elif pull[i] < 0:
            dist = qa[i] - lo[i]
        else:
            dist = np.inf
        x = _mn(_mx((margin - dist) / margin, 0.0), 1.0)
        c = _mn(_mx(1.0 - x, 1e-3), 1.0)
        wi[i] = c * c                                                    # ** 2: numpy squares
    JW = np.empty((n, J.shape[0])).T                                     # J * wi: F order, as numpy's
    for r in range(J.shape[0]):
        for i in range(n):
            JW[r, i] = J[r, i] * wi[i]
    lam = np.linalg.lstsq(JW @ J.T, JW @ pull, rcond)[0]
    return pull - wi * (J.T @ lam)


@_jit
def posture_null(J, g, rest, qa):
    """_posture_step's anvil rule before its caps: (g (I - pinv(J) J) (rest - qa), max |.|); pinv as numpy's (SVD,
    rcond 1e-15, numpy's layouts)."""
    m, n = J.shape
    u, s, vt = np.linalg.svd(J, full_matrices=False)
    k = s.shape[0]
    cutoff = 1e-15 * np.max(s)
    for i in range(k):
        s[i] = 1.0 / s[i] if s[i] > cutoff else 0.0
    uc, vtc = np.ascontiguousarray(u), np.ascontiguousarray(vt)       # numpy's svd returns C order
    X = np.empty((m, k)).T                                               # s[:, None] * u.T: F order, as numpy's
    for i in range(k):
        for j in range(m):
            X[i, j] = s[i] * uc[j, i]
    P = vtc.T @ X
    N = np.eye(n) - P @ J
    ln = (g * N) @ (rest - qa)
    return ln, _amax_abs(ln)


@_jit
def damped_pinv_mv(J, JJt, lam2, v):
    """control._damped_pinv(J, lam2) @ v, J J^T from numpy (syrk); numpy's inv is gesv on the identity."""
    m = JJt.shape[0]
    A = np.empty((m, m))
    for i in range(m):
        for j in range(m):
            A[i, j] = JJt[i, j] + lam2 * (1.0 if i == j else 0.0)
    Ai = np.ascontiguousarray(np.linalg.solve(A, np.eye(m)))
    return (J.T @ Ai) @ v


@_jit
def _nanmin(r, v):
    """np.min's running minimum: a NaN sticks; a tie keeps the first."""
    if r != r:
        return r
    if v != v:
        return v
    return v if v < r else r


@_jit
def step_tail(q_cmd, dqh, dqn, vm, acc, acc_scale, free, qd_m, qm, use_qm, lead, lo, hi, dt, smooth):
    """The step walk's end in IkController._arm, as numpy computes it: ``_step_limits`` (lead window from qm when
    use_qm), ``_uniform_scale`` of the hand's step, the pull in the ``_headroom``, the lead backstop, the damper
    (smooth) and the range clip. (dq, the scale, the backstop bound)."""
    n = q_cmd.shape[0]
    up, down = np.empty(n), np.empty(n)
    w_lo, w_hi = np.empty(n), np.empty(n)
    for i in range(n):
        up[i] = vm[i] * dt
        down[i] = vm[i] * dt
        if acc_scale > 0 and not free[i]:
            a = acc[i] * acc_scale
            up[i] = _mn(up[i], (_mx(qd_m[i], 0.0) + a * dt) * dt)
            down[i] = _mn(down[i], (_mx(-qd_m[i], 0.0) + a * dt) * dt)
        if use_qm:
            w_hi[i] = _mx(qm[i] + lead[i] - q_cmd[i], -vm[i] * dt)
            w_lo[i] = _mn(_mn(qm[i] - lead[i] - q_cmd[i], vm[i] * dt), w_hi[i])
            up[i] = _mn(up[i], _mx(w_hi[i], 0.0))
            down[i] = _mn(down[i], _mx(-w_lo[i], 0.0))
        if not smooth:
            up[i] = _mn(up[i], _mx(hi[i] - q_cmd[i], 0.0))
            down[i] = _mn(down[i], _mx(q_cmd[i] - lo[i], 0.0))
    scale, r, nz = 1.0, np.inf, False
    for i in range(n):
        mag = abs(dqh[i])
        if mag > 1e-15:
            nz = True
            r = _nanmin(r, (up[i] if dqh[i] > 0 else down[i]) / mag)
    if nz:
        r = r if r < 1.0 else 1.0                                        # max(0.0, min(1.0, r)), Python's
        scale = r if r > 0.0 else 0.0
    dq = scale * dqh
    pull = False
    for i in range(n):
        if dqn[i] != 0:
            pull = True
    if pull:
        k = 1.0
        rp, rn, anyp, anyn = np.inf, np.inf, False, False
        for i in range(n):
            if dqn[i] > 0:
                anyp = True
                rp = _nanmin(rp, (_mx(up[i], 5e-16) - dq[i]) / dqn[i])
            elif dqn[i] < 0:
                anyn = True
                rn = _nanmin(rn, (_mx(down[i], 5e-16) + dq[i]) / -dqn[i])
        if anyp:
            k = rp if rp < k else k
        if anyn:
            k = rn if rn < k else k
        dq = dq + (k if k > 0.0 else 0.0) * dqn
    bound = False
    if use_qm:
        dq_c = clip(dq, w_lo, w_hi)
        for i in range(n):
            if abs(dq_c[i] - dq[i]) > 1e-9 * dt:
                bound = True
        dq = dq_c
    if smooth:
        dlo, dhi = np.empty(n), np.empty(n)
        for i in range(n):
            dlo[i] = -LIMIT_GAIN * _mx(q_cmd[i] - lo[i], 0.0)
            dhi[i] = LIMIT_GAIN * _mx(hi[i] - q_cmd[i], 0.0)
        dq = clip(dq, dlo, dhi)
    return clip(q_cmd + dq, lo, hi) - q_cmd, scale, bound


KERNELS = (clip, pose_errors, ik_step, step_state, stepped, null_pull, posture_null, damped_pinv_mv, step_tail)
