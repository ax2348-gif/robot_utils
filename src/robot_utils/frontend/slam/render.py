"""Render the exact polyline in map pixels and calibrated colour pixels."""

import base64

import cv2
import numpy as np

from .registration import rot

GOLD = (72, 202, 255)
CYAN = (219, 219, 65)


def image(a, ext):
    ok, buf = cv2.imencode(ext, a)
    if not ok:
        raise ValueError("Failed to encode preview")
    mime = "png" if ext == ".png" else "jpeg"
    return "data:image/" + mime + ";base64," + base64.b64encode(buf).decode("ascii")


def render(mapper, path=None, radius=0.31, heading=None, spread=None):
    frame, pose, grid = mapper.last, mapper.pose, mapper.grid
    bev = np.full((*grid.base.shape, 3), (39, 30, 22), np.uint8)
    bev[grid.surface == 0] = (104, 85, 68)
    bev[grid.clearance >= radius] = (119, 116, 53)
    bev[grid.live & (grid.surface == 0)] = (146, 150, 73)
    bev[grid.surface == 100] = (211, 225, 230)
    bev[(grid.surface == 100) & (grid.base != 100)] = (76, 96, 243)
    bev = bev[::-1].copy()
    rgb = frame.rgb.copy()
    x, y = np.rint(grid.pixels(pose[:2])).astype(int)
    tip = np.rint(grid.pixels(pose[:2] + 0.52 * rot(pose[2])[0])).astype(int)
    cv2.circle(bev, (x, y), round(radius / grid.res), CYAN, 1, cv2.LINE_AA)
    cv2.arrowedLine(bev, (x, y), tuple(tip), CYAN, 2, cv2.LINE_AA, tipLength=0.35)
    visible = None
    if path is not None:
        coords = np.rint(grid.pixels(path)).astype(np.int32)
        band = (235, 156, 127)
        shade = bev.copy()
        for pt, width in zip(coords, spread):
            cv2.circle(shade, tuple(pt), int(np.ceil((radius + width) / grid.res)), band, -1, cv2.LINE_AA)
        cv2.polylines(shade, [coords], False, GOLD, max(1, round(2 * radius / grid.res)), cv2.LINE_AA)
        bev = cv2.addWeighted(bev, 0.56, shade, 0.44, 0)
        cv2.polylines(bev, [coords], False, GOLD, 2, cv2.LINE_AA)
        cv2.circle(bev, tuple(coords[-1]), 3, GOLD, -1)
        arrow = np.linspace(path[-1], path[-1] + 0.38 * rot(heading)[0], 25)
        tip = np.rint(grid.pixels(arrow[-1])).astype(int)
        cv2.arrowedLine(bev, tuple(coords[-1]), tuple(tip), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.36)
        w, h = frame.camera.size

        def project(line):
            points = (line - pose[:2]) @ rot(-pose[2])
            xyz = np.c_[points, np.zeros(len(points))]
            uv = frame.camera.project(xyz)
            z = (xyz - frame.camera.t) @ frame.camera.R[:, 2]
            good = np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
            idx = np.where(good)[0]
            u, v = np.minimum((uv[good] * [640 / w, 360 / h]).astype(int), [639, 359]).T
            depth = frame.z[v, u]
            good[idx] &= (depth > 0) & (depth >= z[idx] - 0.08)
            indices = np.where(good)[0]
            runs = [
                np.rint(uv[ii]).astype(np.int32)
                for ii in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
                if len(ii) > 1
            ]
            return runs, good

        normal = np.gradient(path, axis=0) @ rot(np.pi / 2)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        for side in (-1, 1):
            for width, color in ((radius, GOLD), (radius + spread[:, None], band)):
                lines, _ = project(path + side * normal * width)
                cv2.polylines(rgb, lines, False, color, 3, cv2.LINE_AA)
        lines, good = project(path)
        visible = float(good.mean())
        cv2.polylines(rgb, lines, False, (18, 26, 33), 9, cv2.LINE_AA)
        cv2.polylines(rgb, lines, False, GOLD, 5, cv2.LINE_AA)
        arrows, seen = project(arrow)
        if good[-1]:
            end = np.rint(frame.camera.project(np.r_[(path[-1] - pose[:2]) @ rot(-pose[2]), 0.0][None])[0]).astype(
                int
            )
            cv2.circle(rgb, tuple(end), 10, GOLD, 3, cv2.LINE_AA)
        if seen.all():
            cv2.arrowedLine(
                rgb, tuple(arrows[0][0]), tuple(arrows[0][-1]), (255, 255, 255), 4, cv2.LINE_AA, tipLength=0.24
            )
        if visible < 1:
            cv2.rectangle(rgb, (0, 0), (w, 42), (25, 31, 34), -1)
            cv2.putText(
                rgb,
                "Partial view - check full route on map" if visible else "Route outside visible floor - check map",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                GOLD,
                2,
            )
    return dict(
        bev=image(bev, ".png"),
        rgb=image(rgb, ".jpg"),
        visible_fraction=visible,
        map_pose=pose.tolist(),
        origin=grid.origin.tolist(),
        resolution_m=grid.res,
        mode="atlas" if mapper.reference else "local",
        tracking=mapper.status,
        quality=mapper.quality,
        localized=mapper.trusted,
        stamp=frame.stamp,
    )
