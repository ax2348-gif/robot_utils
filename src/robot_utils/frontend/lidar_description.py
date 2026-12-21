"""Read-only workstation LiDAR frames for the composite robot description."""

import asyncio

import httpx
import numpy as np

from ..nodes.description.frames import FrameTree, describe_T


def _extend(doc, device):
    root = device["root"]
    local = device["frames"]
    mount = device["mount"]
    if root != "sensor" or local[root]["parent"] is not None or mount["parent"] != "base":
        return doc
    frames, poses = doc["frames"], doc["frames_in_base"]
    if "base" not in frames or "lidar" in doc.get("lidars", {}) or any(
        name.startswith("lidar/") for name in (*frames, *poses)
    ):
        return doc
    added = {}
    for name, spec in local.items():
        if name == root:
            spec = mount
        elif name == "imu" and not device.get("imu", {}).get("calibrated"):
            continue
        r, t = np.asarray(spec["rotation"], float), np.asarray(spec["translation"], float)
        if r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all() or not np.allclose(
            r.T @ r, np.eye(3), atol=1e-5
        ) or np.linalg.det(r) < 0:
            return doc
        added[f"lidar/{name}"] = dict(parent="base" if name == root else f"lidar/{spec['parent']}",
                                      translation=t.tolist(), rotation=r.tolist(),
                                      source="LiDAR node (nominal)" if spec.get("nominal") else "LiDAR node")
    tree = FrameTree({"base": {"parent": None}, **added})
    matrices = {k: np.round(tree.T("base", k), 9).tolist() for k in added}
    info = dict(device, node="lidar", reachable=True, pose_in_base=describe_T(tree.T("base", f"lidar/{root}")))
    return dict(doc, frames={**frames, **added}, frames_in_base={**poses, **matrices},
                lidars={**doc.get("lidars", {}), "lidar": info})


async def with_lidar(client, port, doc):
    """A missing optional service must never take the robot description down."""
    if not isinstance(doc, dict) or "frames" not in doc:
        return doc
    try:
        # No credentials, pooled cookies or redirects to another origin.
        req = httpx.Request("GET", f"http://127.0.0.1:{port}/description")
        r = await asyncio.wait_for(client.send(req, follow_redirects=False), .25)
        return _extend(doc, r.raise_for_status().json())
    except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return doc
