"""Planar, height-banded scan correlation and normal ICP used in the lab atlas replay."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def rot(a):
    c, s = (np.cos(a), np.sin(a))
    return np.array([[c, s], [-s, c]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rel(a, b):
    d = b - a
    c, s = (np.cos(a[..., 2]), np.sin(a[..., 2]))
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], wrap(d[..., 2])], axis=-1)


def plus(a, d):
    c, s = (np.cos(a[..., 2]), np.sin(a[..., 2]))
    return a + np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)


def tf(p, q):
    out = p.copy()
    R = rot(q[2])
    out[:, :2] = np.einsum("ij,jk->ik", p[:, :2], R) + q[:2]
    if p.shape[1] >= 5:
        out[:, 3:5] = np.einsum("ij,jk->ik", p[:, 3:5], R)
    return out


def voxel(p, scale=(0.045, 0.045, 0.1)):
    ix = np.floor(p[:, :3] / scale).astype("i8") @ np.array([10000000, 1000, 1])
    _, k = np.unique(ix, return_index=True)
    return p[k]


def scan(z, cal):
    r, t = cal
    pts = r * z.reshape(-1, 1) + t
    u = pts.reshape(90, 160, 3)
    a, b = (np.roll(u, 1, 0) - np.roll(u, -1, 0), np.roll(u, 1, 1) - np.roll(u, -1, 1))
    nn = np.cross(a, b).reshape(-1, 3)
    mag = np.linalg.norm(nn, axis=1)
    nn /= np.maximum(mag[:, None], 1e-08)
    ok = (np.linalg.norm(a, axis=2) < 0.2) & (np.linalg.norm(b, axis=2) < 0.2)
    ok[[0, -1]] = False
    ok[:, [0, -1]] = False
    x, y, h = pts.T
    keep = (z.ravel() > 0.36) & (z.ravel() < 3.6) & (np.hypot(x, y) > 0.65) & (h > -0.12) & (h < 1.62)
    good = keep & ok.ravel() & (mag > 2e-05) & (h > 0.14) & (abs(nn[:, 2]) < 0.72)
    return (voxel(np.c_[pts[good], nn[good]]), pts[keep])


def match(tree, A, B, d0, loop=False):
    d = d0.copy()
    if min(len(A), len(B)) < 20:
        return None
    if len(B) > 520:
        B = B[:: (len(B) + 519) // 520]
    for rad in [0.32] * 4 + [0.21] * 4 + [0.13] * 4 + [0.09] * 4 if loop else [0.12, 0.1, 0.085, 0.08, 0.075]:
        p = tf(B, d)
        dist, ix = tree.query(p[:, :3], distance_upper_bound=rad)
        m = np.isfinite(dist)
        if m.sum() < 18:
            return None
        b = p[m]
        a = A[ix[m]]
        dd = dist[m]
        x, y = (b[:, 0] - d[0], b[:, 1] - d[1])
        nx, ny, nz = a[:, 3:].T
        dot = abs(np.einsum("ij,ij->i", a[:, 3:], b[:, 3:]))
        r = np.einsum("ij,ij->i", a[:, 3:], b[:, :3] - a[:, :3])
        J = np.stack([nx, ny, ny * x - nx * y], 1)
        w = (dot > 0.83) * np.exp(-1.5 * (dd / rad) ** 2) / (1 + (r / (0.29 * rad)) ** 2)
        H = J.T * w @ J
        G = J.T @ (w * r)
        prior = np.array([0.08, 0.08, 0.25]) if loop else np.array([4.0, 4.0, 5.0])
        dv = np.linalg.solve(H + np.diag(prior), G + prior * (d - d0))
        d -= dv
    score = w.sum() / len(B)
    cond = np.linalg.eigvalsh(H)[0]
    if w.sum() < 9 or score < (0.105 if loop else 0.045):
        return None
    if loop and (cond < 1.3 or np.linalg.norm(d - d0) > 0.55):
        return None
    return (d, H, score, w.sum(), cond)


class Search:
    """Height-banded correlative pose proposal followed by normal ICP."""

    def __init__(self, A):
        self.A = A
        self.tree = cKDTree(A[:, :3])

    def locate(self, B, prior, radius=1.7, arc=0.35, res=0.07):
        if len(B) < 35 or len(self.A) < 40:
            return []
        m = int(np.ceil(radius / res))
        k = int(np.ceil(np.max(np.linalg.norm(B[:, :2], axis=1)) / res)) + 2
        n = k + m

        def pix(p, o):
            x, y = np.rint(p[:, :2] / res).astype(int).T + o
            z = np.clip(np.floor((p[:, 2] - 0.13) / 0.29).astype(int), 0, 4)
            return (x, y, z)

        x, y, z = pix(self.A - [*prior[:2], 0, 0, 0, 0], n)
        good = (x >= 0) & (x <= 2 * n) & (y >= 0) & (y <= 2 * n)
        atlas = np.zeros((5, 2 * n + 1, 2 * n + 1), "f")
        atlas[z[good], y[good], x[good]] = 1
        for im in atlas:
            im[:] = cv2.dilate(im, np.ones((3, 3), "uint8")) * 0.32 + im * 0.68
        maps = []
        angles = prior[2] + np.linspace(-arc, arc, 2 * int(np.ceil(arc / 0.041)) + 1)
        for a in angles:
            b = np.zeros((5, 2 * k + 1, 2 * k + 1), "f")
            x, y, z = pix(tf(B, [0, 0, a]), k)
            b[z, y, x] = 1
            cc = sum((cv2.matchTemplate(e, f, cv2.TM_CCORR) for e, f in zip(atlas, b) if f.any())) / b.sum()
            maps.append(cc)
        maps = np.array(maps)
        peaks = []
        for rep in range(3):
            l, v, u = np.unravel_index(maps.argmax(), maps.shape)
            score = maps[l, v, u]
            if score < 0.14:
                break
            d = np.r_[prior[:2] + np.array([u - m, v - m]) * res, angles[l]]
            peaks.append((float(score), d))
            cut = int(np.ceil(0.25 / res))
            maps[max(0, l - 3) : l + 4, max(0, v - cut) : v + cut + 1, max(0, u - cut) : u + cut + 1] = 0
        return peaks

    def refine(self, B, d):
        m = match(self.tree, self.A, B, d, True)
        if m is None:
            return None
        p = tf(B, m[0])
        dist, ix = self.tree.query(p[:, :3])
        ok = (dist < 0.09) & (abs(np.einsum("ij,ij->i", p[:, 3:], self.A[ix, 3:])) > 0.8)
        spread = np.linalg.eigvalsh(np.cov(p[ok, :2].T))[0] if ok.sum() > 5 else 0
        return (m, ok.mean(), np.sqrt(max(spread, 0)))


def localize(search, b, prior, radius=2.6, arc=0.53):
    peaks = search.locate(b, prior, radius, arc, 0.08)
    p1 = peaks[0][0] if peaks else 0.0
    margin = p1 - (peaks[1][0] if len(peaks) > 1 else 0.0)
    out = search.refine(b, peaks[0][1]) if peaks else None
    if not out:
        return [0, p1, margin, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]
    (d, h, _, _, k), f, s = out
    good = p1 > 0.44 and margin > 0.085 and (s > 0.15) and (k > 4) and (f > 0.57)
    return [int(good), p1, margin, f, s, k, *d]
