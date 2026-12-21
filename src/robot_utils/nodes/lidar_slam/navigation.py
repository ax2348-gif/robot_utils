"""Static near-field floor and obstacle votes from the current SLAM keyframes."""

import numpy as np

from .engine import warp


def navigation(poses, scans, res=0.06):
    path = np.asarray(poses)[:, :2, 3]
    origin = path.min(axis=0) - 3
    w, h = np.ceil((path.max(axis=0) + 3 - origin) / res).astype(int)
    if w * h > 16000000:
        raise ValueError("Navigation raster too large")
    floor = np.zeros(w * h, np.int32)
    raised = np.zeros_like(floor)
    for pose, scan in zip(poses, scans, strict=True):
        p = warp(pose, scan[np.hypot(scan[:, 0], scan[:, 1]) < 2.5])
        ix, iy = np.floor((p[:, :2] - origin) / res).astype(int).T
        idx = iy * w + ix
        z = p[:, 2]
        np.add.at(floor, np.unique(idx[abs(z) < 0.03]), 1)
        np.add.at(raised, np.unique(idx[((z > 0.048) & (z < 1.65)) | (z < -0.06)]), 1)
    cells = np.where(raised >= 3, 100, np.where(floor > 0, 0, -1)).astype("i1")
    return cells.reshape(h, w), origin, res
