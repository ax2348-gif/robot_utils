import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from robot_utils.nodes.lidar_slam import engine as e
from robot_utils.nodes.lidar_slam.inputs import replay

runs = [np.load(Path(sys.argv[2]) / f"run{k}.npz") for k in range(3)]
times = [dict(zip(m["t"], m["poses"])) for m in runs]
common = set.intersection(*map(set, times))
start = min(common)
views = [{} for _ in times]
for i, s in enumerate(replay(Path(sys.argv[1]), Counter())):
    if s.t not in common or i % 10:
        continue
    pts = s.points[(s.points[:, 2] > 0.25) & (s.points[:, 2] < 2.2)]
    for v, r in zip(views, times):
        v[s.t] = e.warp(r[s.t], pts)
for v in views:

    def window(a, b):
        return np.vstack([p for t, p in v.items() if a <= t - start < b])

    a, b = window(0, 5), window(394, 400)
    t, q = e.match(e.cloud(a), e.cloud(b)[0], np.eye(4), 0.3)
    if t is not None:
        print("start/end", np.linalg.norm(t[:3, 3]), np.degrees(e.angle(t)), q)
    # Last 100s against the earlier visit. Unmatched regions count as misses.
    a, b = window(0, 265), window(300, 400)
    d = cKDTree(a).query(b, distance_upper_bound=0.5)[0]
    print("revisit <10cm", np.mean(d < 0.1), "median", np.median(d))
