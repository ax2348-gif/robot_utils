"""Stationary office mat benchmark. Read-only. No control or safety output."""

import argparse
import time
import warnings
from pathlib import Path

import httpx
import numpy as np

from robot_utils.nodes.common.protocol import RecordReader
from robot_utils.nodes.lidar.codec import cloud


def capture(path, proxy, frames):
    a = []
    meta = []
    with httpx.Client(base_url=proxy.rstrip("/") + "/nodes/", trust_env=False, timeout=6) as c:
        with c.stream("GET", "lidar/stream?streams=packets&every=true") as r:
            r.raise_for_status()
            decoder = RecordReader()
            for chunk in r.iter_raw():
                for h, b in decoder.feed(chunk):
                    if h["type"] == "ping":
                        continue
                    if not h["complete"]:
                        raise ValueError("Incomplete sweep")
                    if meta and h["seq"] != meta[-1][0] + 1:
                        raise ValueError("Skipped sweep")
                    now = time.monotonic()
                    p = cloud(b)
                    a.append(np.c_[p, np.full(len(p), len(a), dtype="f")])
                    meta.append([h["seq"], h["t_capture"], now, time.monotonic(), h["t_first"]])
                if len(a) >= frames:
                    break
    with path.open("xb") as out:
        np.savez(out, p=np.vstack(a), m=meta)


# Distances in metres, height differences in mm
def detect(points):
    if not len(points):
        return np.full((41, 12), np.nan)
    x, y, z = points[:, :3].T
    keep = (x >= 0.30) & (x < 1.50) & (abs(y) < 0.60) & (abs(z) < 0.12)
    # 25 mm x 100 mm cells, compare 100 mm strips
    ix = np.clip(((x[keep] - 0.30) * 40).astype(int), 0, 47)
    iy = np.clip(((y[keep] + 0.6) * 10).astype(int), 0, 11)
    vals = z[keep] * 1000
    ids = ix * 12 + iy
    order = ids.argsort()
    counts = np.bincount(ids, minlength=48 * 12)
    n = counts.max(initial=1)
    arr = np.full((48 * 12, n), np.nan)
    arr[ids[order], np.arange(len(vals)) - np.repeat(counts.cumsum() - counts, counts)] = vals[order]
    w = np.lib.stride_tricks.sliding_window_view(arr.reshape(48, 12, n), 4, axis=0).reshape(45, 12, -1)
    enough = np.isfinite(w).sum(axis=2) >= 7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(w, axis=2)
    median[~enough] = np.nan
    return median[4:] - median[:-4]


def pairs(d, threshold):
    good = d >= threshold
    return (good[:, :, 1:] & good[:, :, :-1]).any(axis=(1, 2))


def tilt_test(p, m):
    # Same visible returns, synthetic orientation error about LiDAR origin.
    from math import cos, radians, sin

    from robot_utils.nodes.lidar.codec import ORIGIN

    for degrees in (-1, -0.5, 0, 0.5, 1):
        angle = radians(degrees)
        c, s = cos(angle), sin(angle)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        q = (np.einsum("ij,kj->ki", rot, p[:, :3] - ORIGIN) + ORIGIN).astype("f")
        sweeps = np.split(q, np.searchsorted(p[:, 4], np.arange(1, len(m))))
        windows = np.stack([detect(np.vstack(sweeps[j : j + 8])) for j in range(0, len(m) - 7, 4)])
        print("pitch", degrees, "deg /", len(windows), "windows")
        for threshold in (6, 8, 12):
            print(
                threshold,
                "mm front, bare, synthetic",
                pairs(windows[:, 8:18, 3:9], threshold).sum(),
                pairs(windows[:, 2:6, 2:10], threshold).sum(),
                pairs(windows[:, 4:5, 5:7] + 10, threshold).sum(),
            )


def run(path):
    with np.load(path) as data:
        p, m = data["p"], data["m"]
    a = np.split(p, np.searchsorted(p[:, 4], np.arange(1, len(m))))
    tilt_test(p, m)
    for n in (1, 2, 3, 4, 8, 12, 16):
        start = time.monotonic()
        r = np.stack([detect(np.vstack(a[j : j + n])) for j in range(len(a) - n + 1)])
        print(n, "sweeps, processing ms", round(1000 * (time.monotonic() - start) / len(r), 2))
        print(
            "first packet receipt to decoded window p50/p95 ms",
            np.percentile((m[n - 1 :, 3] - m[: len(r), 4]) * 1000, [50, 95]),
        )
        for t in [6, 8, 10, 12, 15]:
            # Neighbouring 10 cm lanes, with at least one intersecting the 17 inch chassis.
            front = pairs(r[:, 8:18, 3:9], t)
            right = pairs(r[:, 9:14, :3], t)
            clear = pairs(r[:, 2:6, 2:10], t)
            # Shift measured bare-floor heights by 10 mm across x=0.5 m.
            # This sensitivity check cannot simulate mixed returns or occlusion.
            simulated = pairs(r[:, 4:5, 5:7] + 10, t)
            print(
                t,
                "mm /",
                len(r),
                "windows: front, right, bare, synthetic 10 mm",
                front.sum(),
                right.sum(),
                clear.sum(),
                simulated.sum(),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--capture", action="store_true", help="Only while parked. Store new cloud data locally.")
    parser.add_argument("--proxy", default="http://127.0.0.1:8189")
    parser.add_argument("--frames", type=int, default=220)
    args = parser.parse_args()
    if args.capture:
        capture(args.path, args.proxy, args.frames)
    run(args.path)
