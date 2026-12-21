"""Colour optimized SLAM keyframes from the recorded chest RGB stream."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .inputs import records


def samples(path):
    for h, b in records(path, "camera.color"):
        if h.get("type") == "frame" and h.get("t_sensor") is not None:
            yield float(h["t_sensor"]), b


def images(path, times):
    stream = iter(samples(path))
    a = b = next(stream)
    for t in times:
        while b[0] < t:
            new = next(stream, None)
            if new is None:
                break
            a, b = b, new
        s, raw = min([a, b], key=lambda v: abs(v[0] - t))
        if abs(s - t) > 0.025:
            yield None
        else:
            yield s, cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_COLOR)


def project(xyz, K, dist, w, h):
    # XYZ already in camera coordinates. Discard behind-camera points first.
    ids = np.flatnonzero(xyz[:, 2] > 0.18)
    uv = cv2.projectPoints(xyz[ids], np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    keep = np.flatnonzero((uv[:, 0] >= 2) & (uv[:, 1] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] < h - 2))
    ids = ids[keep]
    u, v = np.rint(uv[keep]).astype(int).T
    z = xyz[ids, 2]
    # Sparse depth buffer plus one-cell foreground dilation to reduce colour bleed.
    buf = np.full(((h + 7) // 8, (w + 7) // 8), np.inf, dtype="f4")
    np.minimum.at(buf, (v // 8, u // 8), z)
    front = cv2.erode(buf, np.ones((3, 3), "u1"))[v // 8, u // 8]
    visible = z <= front + 0.10 + 0.02 * z
    return ids[visible], v[visible], u[visible]


def paint(session, atlas):
    config = json.loads((session / "description.json").read_text())
    C = np.asarray(config["frames_in_base"]["camera/color_optical"])
    k = config["cameras"]["camera"]["intrinsics"]["color"]
    K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
    dist = np.array([k["distortion"][a] for a in ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]])
    meta = json.loads(atlas.with_suffix(".json").read_text())
    if meta["options"]["session"] != session.name or meta["options"]["mode"] != "new":
        raise ValueError("Expected a fresh map of this session")
    track = np.asarray(meta["track"])
    with np.load(atlas, allow_pickle=False) as data:
        poses = data["poses"]
        scans = np.split(data["points"], data["ends"][:-1])
    # Match corrected keyframe poses to their exact corrected trajectory samples.
    yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
    tree = cKDTree(np.c_[track[:, 1:4], np.cos(track[:, 4]), np.sin(track[:, 4])])
    diff, indices = tree.query(np.c_[poses[:, :3, 3], np.cos(yaw), np.sin(yaw)])
    if diff.max() > 1e-5 or np.min(np.diff(indices), initial=1) <= 0:
        raise ValueError("Need the corrected track with unique keyframe anchors")
    world = [np.einsum("ij,nj->ni", t[:3, :3], p) + t[:3, 3] for p, t in zip(scans, poses)]
    sums = [np.zeros_like(a) for a in world]
    counts = [np.zeros(len(a)) for a in world]
    offsets = []
    angles = np.unwrap(track[:, 4])
    for i, (row, im) in enumerate(zip(indices, images(session, track[indices, 0]))):
        if im is None:
            continue
        ts, bgr = im
        if bgr is None or bgr.shape[:2] != (k["height"], k["width"]):
            raise ValueError("RGB profile mismatch")
        offsets.append(ts - track[row, 0])
        # Rigidly move the camera through the short residual time offset.
        t = poses[i].copy()
        dyaw = np.interp(ts, track[:, 0], angles) - angles[row]
        co, si = np.cos(dyaw), np.sin(dyaw)
        t[:3, :3] = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.0]]) @ t[:3, :3]
        t[:3, 3] = [np.interp(ts, track[:, 0], track[:, j]) for j in (1, 2, 3)]
        camera = t @ C
        first = max(0, i - 2)
        parts = world[first : i + 3]
        xyz = np.einsum("ij,ni->nj", camera[:3, :3], np.vstack(parts) - camera[:3, 3])
        ids, v, u = project(xyz, K, dist, k["width"], k["height"])
        start = 0
        for j, part in enumerate(parts, first):
            sel = (ids >= start) & (ids < start + len(part))
            local = ids[sel] - start
            weight = 1 / (1 + abs(i - j))
            sums[j][local] += weight * bgr[v[sel], u[sel], ::-1]
            counts[j][local] += weight
            start += len(part)
    n = np.concatenate(counts)
    print(
        "Matched frames",
        len(offsets),
        "of",
        len(poses),
        "median/p99 absolute ms",
        np.percentile(np.abs(offsets), [50, 99]) * 1000,
    )
    print("Painted", int((n > 0).sum()), "of", len(n))
    return np.vstack(world)[n > 0], np.rint(np.vstack(sums)[n > 0] / n[n > 0, None]).astype("u1")


def save(out, xyz, rgb):
    rows = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    rows["xyz"] = xyz
    rows["rgb"] = rgb
    with out.open("xb") as f:
        f.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        rows.tofile(f)


def preview(path, p, c):
    keep = (p[:, 2] > -0.12) & (p[:, 2] < 2.25)
    p, c = p[keep], c[keep]
    a, b = 0.25, 0.62
    x = p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a)
    y = p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
    z = p[:, 2]
    uv = np.c_[x, -y * np.cos(b) - z * np.sin(b)]
    lo, hi = np.percentile(uv, [0.2, 99.8], axis=0)
    w, h = 1800, 1230
    uv = np.rint((uv - (lo + hi) / 2) * min((w - 80, h - 80) / (hi - lo)) + [w / 2, h / 2]).astype(int)
    order = np.argsort(-y * np.sin(b) + z * np.cos(b))
    u, v = uv[order].T
    valid = (u >= 3) & (v >= 3) & (u < w - 3) & (v < h - 3)
    u, v, col = u[valid], v[valid], c[order[valid], ::-1]
    image = np.full((h, w, 3), [33, 23, 15], dtype="u1")
    for dx, dy in [
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
        (0, -1),
        (0, 1),
        (1, 0),
        (-1, 0),
        (0, 0),
    ]:
        image[v + dy, u + dx] = col
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("atlas", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    xyz, rgb = paint(args.session, args.atlas)
    save(args.out, xyz, rgb)
    preview(args.out.with_suffix(".png"), xyz, rgb)


if __name__ == "__main__":
    main()
