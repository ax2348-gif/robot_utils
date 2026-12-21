"""Replay a local office segment with injected tilt and cumulative wheel error. No actuation."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from robot_utils.nodes.lidar_slam.engine import Mapper
from robot_utils.nodes.lidar_slam.inputs import planar, replay
from robot_utils.nodes.lidar_slam.tilt import BASE, BIAS, Tilt, level


def perturb(s, step, tilt, slip, hold, sensor):
    # Rotate the view about a wheel contact line. Apply accumulated slip in odom coordinates.
    a = np.radians(tilt) * max(0, min(1, (step + 1) / 2, (hold - step) / 2))
    if a:
        c, d = np.cos(a), np.sin(a)
        rot = np.array([[c, 0, d], [0, 1, 0], [-d, 0, c]])
        pivot = np.array([0.1656, 0, 0])
        points = np.einsum("ji,kj->ki", rot, s.points - pivot) + pivot
    else:
        points = s.points
    angles = None
    if sensor:
        prev = np.radians(tilt) * max(0, min(1, step / 2, (hold - step + 1) / 2))
        for j in range(5):
            stamp = (step + 22) * 5 + j
            pitch = prev + (a - prev) * (j + 1) / 5
            accel = BASE.T @ np.array([-np.sin(pitch), 0, np.cos(pitch)]) * 9.68
            gyro = BIAS + BASE.T @ np.array([0.0, (a - prev) / 0.05, 0.0])
            sensor.add(stamp / 100, stamp, accel, gyro)
        angles = sensor.rows[-1][1:]
        points = level(points, *angles)
    return replace(
        s,
        points=points,
        tilt_rad=angles,
        odom=planar(0.001 * slip * np.clip((step + 1) / (hold if not tilt and hold else 4), 0, 1), 0, 0) @ s.odom,
    )


def run(core, samples, tilt, slip, hold, mode):
    sensor = Tilt() if mode != "raw" else None
    m = Mapper(core, fixed=True, seed=np.eye(4))
    m.check_slip = mode == "adaptive"
    xy = []
    for i, s in enumerate(samples):
        perturbed = perturb(s, i - 22, tilt, slip, hold, sensor)
        if mode == "level":
            perturbed = replace(perturbed, tilt_rad=None)
        try:
            ok = m.step(perturbed)
        except ValueError as exc:
            print(i, str(exc))
            break
        xy.append(m.pose[:2, 3] if ok else [np.nan] * 2)
    return np.array(xy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("core", type=Path)
    args = parser.parse_args()
    from itertools import islice

    samples = list(islice(replay(args.session, Counter(), require_tilt=False), 78))
    ref = run(args.core, samples, 0, 0, 0, "raw")
    for case in [(0, 40, 0), (2, 30, 8), (3, 40, 8), (4, 50, 14), (5, 80, 16), (0, 120, 0), (0, 120, 30)]:
        for mode in ("raw", "level", "adaptive"):
            a = run(args.core, samples, *case, mode)
            err = np.linalg.norm(a - ref[: len(a)], axis=1) * 1000
            print(
                case,
                mode,
                "poses",
                len(a),
                "miss",
                np.isnan(a[:, 0]).sum(),
                "peak",
                round(np.nanmax(err), 1),
                "1s",
                round(err[42], 1) if len(a) > 42 else None,
                "end",
                round(err[-1], 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
