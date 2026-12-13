"""Detection in full-resolution colour pixels. No kinematics enter the pose solver."""
from collections import defaultdict
from functools import lru_cache

from ..description.fiducials import mount
from .motion import quat_to_R
from .register import inv, rigid

import numpy as np


@lru_cache
def dictionary(family):
    import cv2
    names = {"apriltag_25h9": "DICT_APRILTAG_25h9", "apriltag_36h11": "DICT_APRILTAG_36h11",
             "aruco_4x4_50": "DICT_4X4_50"}
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, names[family]))


def palette_image(bgr, palette):
    """Project pixels onto the shared field and code directions, invariant to overall brightness."""
    import cv2
    if not palette:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    colors = np.float32([palette["field"][::-1], palette["code"][::-1]])
    lengths = np.linalg.norm(colors, axis=1)
    colors /= np.maximum(lengths[:, None], 1)
    contrast = 1 - float(colors[0] @ colors[1])
    if min(lengths) < 10 or contrast < .005 or min(lengths) < .20 * max(lengths):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return gray if lengths[0] > lengths[1] else 255 - gray
    # The difference of projections is one dot product. No threshold before subpixel refinement.
    pixels = bgr.astype(np.float32)
    intensity = cv2.sqrt(np.einsum("ijk,ijk->ij", pixels, pixels))
    response = cv2.transform(pixels, (colors[0] - colors[1])[None, :])
    response /= np.maximum(intensity, 10) * contrast
    return np.clip(127.5 * (1 + response), 0, 255).astype(np.uint8)


def pose(k, corners, size):
    """Both IPPE solutions are from pixels only. Retain the runner-up error to expose ambiguity."""
    import cv2
    K = np.array([[k.fx, 0., k.cx], [0., k.fy, k.cy], [0., 0., 1.]])
    D = np.asarray(k.dist, float)[[0, 1, 6, 7, 2, 3, 4, 5]]
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (size / 2)
    _, rs, ts, _ = cv2.solvePnPGeneric(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    solutions = []
    for r, t in zip(rs, ts):
        r, t = cv2.solvePnPRefineLM(obj, corners, K, D, r, t)
        R = cv2.Rodrigues(r)[0]
        p = obj @ R.T + t.ravel()
        if not np.isfinite(p).all() or p[:, 2].min() <= 0 or R[:, 2] @ t.ravel() >= 0:
            continue
        residual = np.column_stack(k.project(p)) - corners
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if np.isfinite(rms):
            solutions.append((rms, rigid(R, t.ravel())))
    solutions.sort(key=lambda pair: pair[0])
    if not solutions:
        return None
    rms, T = solutions[0]
    # Both initial estimates may converge to the same physical pose.
    other = next((err for err, alt in solutions[1:] if not np.allclose(alt, T, atol=1e-5)), None)
    return T, rms, other


def detect(frame, tags, palettes, warnings):
    """Yield configured codes with exactly one observation in this frame."""
    import cv2
    bgr = cv2.imdecode(np.frombuffer(frame.color, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (frame.color_k.height, frame.color_k.width):
        raise ValueError("unusable or mismatched colour JPEG")
    groups = defaultdict(dict)
    for name, tag in tags.items():
        palette = palettes.get(tag.get("palette"))
        key = (tuple(palette["field"]), tuple(palette["code"])) if palette else None
        groups[key, tag["family"]][tag["id"]] = name
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    for (key, family), names in groups.items():
        channel = palette_image(bgr, dict(field=key[0], code=key[1]) if key else None)
        detector = cv2.aruco.ArucoDetector(dictionary(family), params)
        quads, ids, _ = detector.detectMarkers(channel)
        found = defaultdict(list)
        for quad, code in zip(quads, [] if ids is None else ids.ravel()):
            if code in names:
                found[names[code]].append(quad.reshape(4, 2).astype(float))
        for name, matches in found.items():
            if len(matches) != 1:
                warnings.append(f"{name}: duplicate ID in image")
                continue
            corners = matches[0]
            solved = pose(frame.color_k, corners, tags[name]["size_m"])
            if solved is None or solved[1] > 2.5:
                warnings.append(f"{name}: rejected pose")
                continue
            yield name, corners, solved


def frames(T, base):
    return {"camera": T.tolist(), "base": (base @ T).tolist() if base is not None else None}


def points(T, offset, gap):
    """Gripper landmarks. Only the two individual pad tips depend on the encoder gap."""
    R, origin = T[:3, :3], T[:3, 3]
    result = {"midpoint": origin, "tcp": origin + R @ offset, "axis": origin + .04*R[:, 0]}
    if gap is not None:
        for side, sign in (("left", 1), ("right", -1)):
            result[side] = origin + sign * gap/2 * R[:, 1]
            result[side+"_root"] = result[side] - .075 * R[:, 0]
    return result


def gripper(T, offset, gap, k, base):
    landmarks = points(T, offset, gap)
    camera = {key: v.tolist() for key, v in landmarks.items()}
    in_base = None if base is None else {key: (base[:3, :3] @ v + base[:3, 3]).tolist()
                                        for key, v in landmarks.items()}
    pixels = {key: [float(u) for u in k.project(v)] for key, v in landmarks.items() if v[2] > .01}
    return {"end_link": frames(T, base), "camera": camera, "base": in_base, "pixels": pixels}


def sample(rows, t):
    """Select the closest measured pose on the local monotonic clock, never an old fallback."""
    if not rows or t is None or not np.isfinite(t):
        return None
    when, row = min(rows, key=lambda x: abs(x[0]-t))
    if abs(when-t) > .05:
        return None
    return when-t, row


def observe(f, config, samples):
    tags, palettes = config.get("fiducials", {}), config.get("palettes", {})
    base, k = f.T_cd_base, f.color_k
    warnings = []
    out = {"seq": f.header["seq"], "t_color": f.header["t_color"], "frame": "color_optical",
           "base_source": config.get("base_source") if base is not None else None,
           "palettes": palettes, "markers": {}, "links": {}, "grippers": {}, "warnings": warnings}
    if f.header.get("covered"):
        warnings.append("camera covered")
        return out
    if not tags:
        warnings.append("no markers configured or description unavailable")
        return out
    for name, corners, (T, rms, other) in detect(f, tags, palettes, warnings):
        tag = tags[name]
        ambiguous = other is not None and other - rms < .25
        out["markers"][name] = {"family": tag["family"], "id": tag["id"], "parent": tag["parent"],
                                "corners": corners.tolist(), "pose": frames(T, base), "rms_px": rms,
                                "alternate_rms_px": other, "ambiguous": ambiguous}
        link = T @ inv(mount(tag))
        out["links"][name] = {"parent": tag["parent"], "pose": frames(link, base),
                              "mount": "calibrated" if tag.get("calibrated_pose") else "nominal"}
    for arm, spec in config.get("grippers", {}).items():
        matches = [n for n, v in out["markers"].items() if v["parent"] == arm+"/end_link"]
        name = min(matches, key=lambda n: (out["markers"][n]["ambiguous"], out["markers"][n]["rms_px"]), default=None)
        visual = fk = gap = dt = predicted = delta = None
        offset = spec["tcp"]
        nearest = sample(samples.get(arm), out["t_color"])
        if nearest is not None:
            dt, row = nearest
            if np.isfinite(row["g_gap"]):
                gap = max(0., float(row["g_gap"]))
            if row.get("offset") is not None:
                offset = row["offset"]
            if base is not None and spec["mount"] is not None and row["pose"] is not None:
                p, q = row["pose"]
                R = quat_to_R(q)
                predicted = inv(base) @ np.array(spec["mount"]) @ rigid(R, p - R @ offset)
                fk = gripper(predicted, offset, gap, k, base)
        if name:
            measured = np.array(out["links"][name]["pose"]["camera"])
            visual = gripper(measured, offset, gap, k, base)
            if predicted is not None:
                delta = {point: float(np.linalg.norm(np.subtract(visual["camera"][point], fk["camera"][point])))
                         for point in ("tcp", "midpoint")}
                delta["rotation_deg"] = float(np.degrees(np.arccos(np.clip(
                    (np.trace(predicted[:3, :3].T @ measured[:3, :3])-1)/2, -1, 1))))
        out["grippers"][arm] = {"marker": name, "vision": visual, "fk": fk, "delta": delta,
                                 "gap_m": gap, "sample_dt_s": dt, "tcp_offset": list(offset)}
    return out
