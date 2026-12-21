"""Offline ablation. Run each variant in its own process."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import small_gicp as sg

from robot_utils.nodes.lidar_slam import engine
from robot_utils.nodes.lidar_slam.inputs import replay


def main():
    weight = int(sys.argv[1])
    path = Path(sys.argv[2])
    output = Path(sys.argv[3])
    original = engine.match

    def weighted(target, source, guess, radius=0.24):
        if weight != 1:
            points = source.points()
            above = points[:, 2] > 2.2
            source = sg.PointCloud(np.vstack([points[~above], np.repeat(points[above], weight, axis=0)]))
            sg.estimate_covariances(source, num_threads=1)
        return original(target, source, guess, radius)

    engine.match = weighted
    stats = Counter()
    m = engine.Mapper()
    start = time.monotonic()
    track = []
    for s in replay(path, stats):
        if not m.step(s):
            stats["rejected"] += 1
            continue
        track.append((s.t, len(m.poses) - 1, engine.delta(m.poses[-1], m.pose)))
    corrected = np.stack([m.poses[i] @ d for _, i, d in track])
    times = np.array([t for t, _, _ in track])
    np.savez(output, t=times, poses=corrected)
    print(
        json.dumps(
            dict(weight=weight, accepted=len(times), loops=m.loops, hz=len(times) / (time.monotonic() - start), **stats)
        )
    )


if __name__ == "__main__":
    main()
