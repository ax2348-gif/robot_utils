#!/usr/bin/env python3
"""Depth codecs per 848x480 Y16 frame: zlib level 1 (the camera node's compress=zlib) vs RVL (compress=rvl, numba)
vs RVL's numpy fallback. Encode / decode ms (median of N) and compression ratio, on synthetic depth scenes, or on
the raw depth frames of a recording (a camera node /stream capture or a collect ``*.bin`` of depth records):

  python3 tools/profiling/rvl_bench.py [N] [RECORDING]

Scenes (a pinhole camera 1 m up, pitched 20 deg down, ~90 deg horizontal field of view, depth in mm):
  sim        floor, wall, boxes, a cylinder: exact depth, holes only past 6 m (the sim camera's kind)
  realistic  the same with z^2 noise (spatially correlated, ~1.5 mm at 1 m), occlusion shadows, clustered dropouts;
             noise tuned so zlib-1 gives ~1.8x, as the head camera's depth did on the robot (2026-12-10)
  noisy      twice the noise, more dropouts
Every codec is checked to round-trip exactly. Runs anywhere robot_utils imports (Mac, the Pi).
"""
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from robot_utils.nodes.orbbec import rvl  # noqa: E402

W, H = 848, 480


def scene(kind: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = W / 2 / np.tan(np.radians(45))
    u, v = np.meshgrid((np.arange(W) - W / 2) / f, (np.arange(H) - H / 2) / f)
    pitch = np.radians(20)
    # ray directions in the world (x right, y forward, z up); camera optical axis pitched down
    d = np.stack([u, np.cos(pitch) - v * np.sin(pitch), -np.sin(pitch) - v * np.cos(pitch)], -1)
    o = np.array([0.0, 0.0, 1.0])
    t = np.full((H, W), np.inf)

    def hit(tt):
        np.minimum(t, np.where((tt > 0.05) & np.isfinite(tt), tt, np.inf), out=t)

    with np.errstate(divide="ignore", invalid="ignore"):
        hit(-o[2] / d[..., 2])                                  # floor z = 0
        hit((4.0 - o[1]) / d[..., 1])                           # wall y = 4
        for (x0, x1, y0, y1, h) in ((-0.6, 0.2, 1.2, 1.8, 0.75), (0.5, 0.9, 0.9, 1.3, 0.3), (-1.5, -1.0, 2.5, 3.2, 1.2)):
            for ax, lo, hi in ((0, x0, x1), (1, y0, y1), (2, 0.0, h)):   # box: slab test
                ta, tb = (lo - o[ax]) / d[..., ax], (hi - o[ax]) / d[..., ax]
                tn = np.minimum(ta, tb) if ax == 0 else np.maximum(tn, np.minimum(ta, tb))
                tf = np.maximum(ta, tb) if ax == 0 else np.minimum(tf, np.maximum(ta, tb))
            hit(np.where(tn <= tf, tn, np.inf))
        cx, cy, r = 0.9, 2.2, 0.15                              # cylinder (a post)
        a = d[..., 0] ** 2 + d[..., 1] ** 2
        b = 2 * (d[..., 0] * (o[0] - cx) + d[..., 1] * (o[1] - cy))
        c = (o[0] - cx) ** 2 + (o[1] - cy) ** 2 - r * r
        tc = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
        hit(np.where(o[2] + tc * d[..., 2] < 1.6, tc, np.inf))
    z = t * (np.cos(pitch) * d[..., 1] - np.sin(pitch) * d[..., 2])       # along the optical axis
    valid = np.isfinite(z) & (z < 6.0)
    if kind != "sim":
        k = {"realistic": 1.0, "noisy": 2.0}[kind]
        blur = rng.standard_normal((H // 4 + 1, W // 4 + 1))   # correlated noise, 4 px cells, bilinear-ish
        blur = np.kron(blur, np.ones((4, 4)))[:H, :W]
        n = (0.8 * blur + 0.6 * rng.standard_normal((H, W))) * k * 1.5e-3 * np.where(valid, z, 0) ** 2
        z = np.where(valid, z + n, 0)
        edges = np.abs(np.diff(np.where(valid, z, 6.0), axis=1, prepend=0)) > 0.15   # occlusion shadows: left of edges
        shadow = np.zeros_like(edges)
        for s in range(1, 7):
            shadow[:, :-s] |= edges[:, s:]
        holes = rng.random((H // 8 + 1, W // 8 + 1)) < 0.03 * k    # clustered dropouts
        holes = np.kron(holes, np.ones((8, 8), bool))[:H, :W] & (rng.random((H, W)) < 0.7)
        speck = rng.random((H, W)) < 0.01 * k
        valid &= ~(shadow | holes | speck)
        valid[:, :12] = False                                   # the stereo pair's left band
    return np.where(valid, np.round(z * 1000), 0).astype(np.uint16)


def recorded(path: str, limit: int) -> list:
    from robot_utils.nodes.common.protocol import iter_records
    from robot_utils.nodes.orbbec.protocol import decode_payload
    out = []
    with open(path, "rb") as f:
        for h, p in iter_records(f):
            if h.get("type") == "frame" and h.get("encoding") == "raw" and h.get("format") == "Y16":
                out.append(np.ascontiguousarray(decode_payload(h, p)))
                if len(out) >= limit:
                    break
    return out


def ms(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts)), r


def bench(name: str, frames: list, n: int):
    a = frames[0]
    raw = a.tobytes()
    rows = []
    e_ms, z = ms(lambda: zlib.compress(raw, 1), n)
    d_ms, back = ms(lambda: zlib.decompress(z), n)
    assert back == raw
    rows.append(("zlib-1", e_ms, d_ms, len(raw) / len(z)))
    os.environ.pop("ROBOT_UTILS_RVL_NUMBA", None)
    for label, force in (("rvl numba", None), ("rvl numpy", "0")):
        rvl._impl = None
        if force:
            os.environ["ROBOT_UTILS_RVL_NUMBA"] = force
        if label == "rvl numba" and rvl.backend() != "numba":
            print("  (no numba: skipping the numba row)")
            continue
        rvl.warm_up()
        nn = n if label == "rvl numba" else max(3, n // 10)
        e_ms, r = ms(lambda: rvl.encode(a), nn)
        d_ms, back = ms(lambda: rvl.decode(r, a.size), nn)
        assert np.array_equal(back.reshape(a.shape), a)
        for fr in frames[1:]:
            assert np.array_equal(rvl.decode(rvl.encode(fr), fr.size).reshape(fr.shape), fr)
        rows.append((label, e_ms, d_ms, len(raw) / len(r)))
    os.environ.pop("ROBOT_UTILS_RVL_NUMBA", None)
    rvl._impl = None
    valid = float((a > 0).mean())
    print(f"\n{name}: {a.shape[1]}x{a.shape[0]}, {100 * valid:.0f}% valid, {len(frames)} frame(s)")
    print(f"  {'codec':10s} {'encode ms':>10s} {'decode ms':>10s} {'ratio':>6s} {'kB/frame':>9s}")
    for label, e, d, ratio in rows:
        print(f"  {label:10s} {e:10.2f} {d:10.2f} {ratio:6.2f} {len(raw) / ratio / 1e3:9.0f}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    if len(sys.argv) > 2:
        frames = recorded(sys.argv[2], 100)
        if not frames:
            sys.exit(f"no raw Y16 frames in {sys.argv[2]}")
        bench(os.path.basename(sys.argv[2]), frames, n)
        return
    for kind in ("sim", "realistic", "noisy"):
        bench(kind, [scene(kind, s) for s in range(3)], n)


if __name__ == "__main__":
    main()
