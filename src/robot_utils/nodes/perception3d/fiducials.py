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


def _opponent(palette):
    """Select the channel difference that best separates two similar filament colours."""
    if not palette:
        return None
    colors = np.float32([palette["field"][::-1], palette["code"][::-1]])
    delta = colors[0] - colors[1]
    spread = float(np.ptp(delta))
    if spread < 15 or np.linalg.norm(delta) > 80 or min(colors.max(axis=1)) < 25:
        return None
    # Reject a grey illumination offset. The printed purple/blue pair has almost
    # identical B values, so R-G carries most of the signal after MJPEG encoding.
    weight = np.zeros(3, np.float32)
    weight[delta.argmax()] = 220 / spread
    weight[delta.argmin()] = -220 / spread
    return np.r_[weight, 127.5 - colors.mean(axis=0) @ weight].astype(np.float32)


def palette_image(bgr, palette):
    """Separate nearby colours by channel difference and stronger colours by hue."""
    import cv2
    if not palette:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    opponent = _opponent(palette)
    if opponent is not None:
        return cv2.transform(bgr, opponent[None, :])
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


def refine_edges(channel, corners):
    """Estimate the four outside edges from the quiet-field to code transition.

    Use the middle of each edge to avoid rounded or blurred corners. Reject weak,
    clipped and inconsistent transitions rather than extrapolating from a short arc.
    """
    import cv2
    edge = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edge, axis=1)
    if (min(lengths) < 25 or np.min(corners) < 3 or np.max(corners[:, 0]) > channel.shape[1]-4
            or np.max(corners[:, 1]) > channel.shape[0]-4):
        return corners
    tangent = edge / lengths[:, None]
    normal = tangent[:, ::-1] * [-1., 1.]
    along = np.linspace(.12, .88, 25)
    cross = np.linspace(-2.5, 2.5, 21)
    centers = corners[:, None] + edge[:, None] * along[:, None]
    xy = centers[:, :, None] + normal[:, None, None] * cross[:, None]
    samples = cv2.remap(channel, xy.reshape(-1, len(cross), 2).astype(np.float32),
                        None, cv2.INTER_LINEAR).astype(float)
    # Locate the centre of the transition, allowing for different contrast on each ray.
    hi, lo = samples[:, :3].mean(1), samples[:, -3:].mean(1)
    mid = (hi + lo) / 2
    mask = (samples[:, :-1] >= mid[:, None]) & (samples[:, 1:] < mid[:, None])
    i = mask.argmax(1)
    a = np.arange(len(i))
    z = cross[i] + (cross[1]-cross[0]) * (samples[a, i]-mid) / np.maximum(1., samples[a, i]-samples[a, i+1])
    valid = ((hi-lo > 60) & (mask.sum(1) == 1) & (np.abs(z) < 1.9)).reshape(4, -1)
    if np.min(valid.sum(1)) < 16:
        return corners
    z = z.reshape(4, -1)
    X = np.column_stack((np.ones_like(along), along-.5))
    weights = valid.astype(float)
    for _ in range(3):
        Xt = X.T * weights[:, None]
        beta = np.linalg.solve(Xt @ X, Xt @ z[..., None])[..., 0]
        weights = valid / np.maximum(1., np.abs(z - beta @ X.T)/.3)
    normals = normal - tangent * (beta[:, 1]/lengths)[:, None]
    offsets = (normals * centers[:, len(along)//2]).sum(1) + beta[:, 0]
    M = np.stack((normals, np.roll(normals, 1, axis=0)), axis=1)
    b = np.stack((offsets, np.roll(offsets, 1)), axis=1)
    if np.min(np.abs(np.linalg.det(M))) < .3:
        return corners
    refined = np.linalg.solve(M, b[..., None])[..., 0]
    return refined if np.max(np.abs(refined - corners)) < 2.5 else corners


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
    for (key, family), names in groups.items():
        palette = dict(field=key[0], code=key[1]) if key else None
        channel = palette_image(bgr, palette)
        params = cv2.aruco.DetectorParameters()
        weak = _opponent(palette) is not None
        if weak:
            # Chroma subsampling blurs the corners. Use the outside edges below
            # instead of fitting to individual corner gradients in this case.
            params.adaptiveThreshWinSizeMax = 43
            params.adaptiveThreshWinSizeStep = 5
            params.polygonalApproxAccuracyRate = .047
        else:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(dictionary(family), params)
        quads, ids, _ = detector.detectMarkers(channel)
        if weak and ids is None:
            quads, ids, _ = detector.detectMarkers(cv2.GaussianBlur(channel, (5, 5), 1.))
        found = defaultdict(list)
        for quad, code in zip(quads, [] if ids is None else ids.ravel()):
            if code in names:
                found[names[code]].append(quad.reshape(4, 2).astype(float))
        for name, matches in found.items():
            if len(matches) != 1:
                warnings.append(f"{name}: duplicate ID in image")
                continue
            corners = refine_edges(channel, matches[0])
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


def _difference(vision, fk):
    delta = {point: float(np.linalg.norm(np.subtract(vision["camera"][point], fk["camera"][point])))
             for point in ("tcp", "midpoint")}
    a, b = (np.asarray(g["end_link"]["camera"])[:3, :3] for g in (vision, fk))
    delta["rotation_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1, 1))))
    return delta


def sample(rows, t):
    """Select the closest measured pose on the local monotonic clock, never an old fallback."""
    if not rows or t is None or not np.isfinite(t):
        return None
    when, row = min(rows, key=lambda x: abs(x[0]-t))
    if abs(when-t) > .05:
        return None
    return when-t, row


def marker_input(f, samples):
    """The minimum synchronized state for offboard detection. No decoding, fits or history on the wire."""
    config = f.marker_config or {}
    selected = {}
    for arm in config.get("grippers", {}):
        pair = sample(samples.get(arm), f.header["t_color"])
        if pair is None:
            continue
        dt, row = pair
        p = row["pose"]
        selected[arm] = {"dt": dt, "pose": [v.tolist() for v in p] if p is not None else None,
                         "offset": row.get("offset"), "gap": row["g_gap"] if np.isfinite(row["g_gap"]) else None}
    return {"version": 1, "intrinsics": f.color_k.to_json(),
            "base_color": None if f.T_cd_base is None else f.T_cd_base.tolist(),
            "config": {key: config[key] for key in ("serial", "base_source", "palettes", "fiducials", "grippers")
                       if key in config}, "samples": selected}


def observe_record(header, payload, fits=None):
    """Run the ordinary detector on a marker_input=true fused record, including optional client-local fits."""
    from types import SimpleNamespace
    from .register import Intrinsics
    data = header.get("marker_input") or {}
    if data.get("version") != 1:
        raise ValueError("missing or incompatible marker_input, update the upstream 3d_perception node")
    sub = header["color"]
    off, size = sub["offset"], sub["len"]
    if off is None or off < 0 or size <= 0 or off + size > len(payload):
        raise ValueError("expected a complete colour image")
    frame = SimpleNamespace(header=header, color=memoryview(payload)[off:off+size],
                            color_k=Intrinsics.from_json(data["intrinsics"]),
                            T_cd_base=None if data["base_color"] is None else np.asarray(data["base_color"]))
    samples = {}
    for arm, item in data["samples"].items():
        pose = item["pose"]
        row = {"pose": None if pose is None else tuple(np.asarray(v) for v in pose),
               "offset": item["offset"], "g_gap": np.nan if item["gap"] is None else item["gap"]}
        samples[arm] = [(header["t_color"] + item["dt"], row)]
    return observe(frame, dict(data["config"], fits=fits or {}), samples)


def observe(f, config, samples):
    tags, palettes = config.get("fiducials", {}), config.get("palettes", {})
    base, k = f.T_cd_base, f.color_k
    warnings = []
    out = {"seq": f.header["seq"], "t_color": f.header["t_color"], "frame": "color_optical",
           "base_source": config.get("base_source") if base is not None else None,
           "intrinsics": k.to_json(), "camera_serial": config.get("serial"),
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
                                "size_m": tag["size_m"], "end_tag": mount(tag).tolist(),
                                "corners": corners.tolist(), "pose": frames(T, base), "rms_px": rms,
                                "alternate_rms_px": other, "ambiguous": ambiguous}
        link = T @ inv(mount(tag))
        out["links"][name] = {"parent": tag["parent"], "pose": frames(link, base),
                              "mount": "calibrated" if tag.get("calibrated_pose") else "nominal"}
    for arm, spec in config.get("grippers", {}).items():
        matches = [n for n, v in out["markers"].items() if v["parent"] == arm+"/end_link"]
        name = min(matches, key=lambda n: (out["markers"][n]["ambiguous"], out["markers"][n]["rms_px"]), default=None)
        visual = fk = gap = dt = predicted = delta = arm_end = fusion = None
        offset = spec["tcp"]
        nearest = sample(samples.get(arm), out["t_color"])
        if nearest is not None:
            dt, row = nearest
            if np.isfinite(row["g_gap"]):
                gap = max(0., float(row["g_gap"]))
            if row.get("offset") is not None:
                offset = row["offset"]
            if row["pose"] is not None:
                p, q = row["pose"]
                R = quat_to_R(q)
                arm_end = rigid(R, p - R @ offset)
                if base is not None and spec["mount"] is not None:
                    predicted = inv(base) @ np.array(spec["mount"]) @ arm_end
                    fk = gripper(predicted, offset, gap, k, base)
        if name:
            measured = np.array(out["links"][name]["pose"]["camera"])
            visual = gripper(measured, offset, gap, k, base)
            if predicted is not None:
                delta = _difference(visual, fk)
            fit = config.get("fits", {}).get(name)
            if fit is not None and arm_end is not None:
                from .fusion import update
                m = out["markers"][name]
                if (fit.serial != out["camera_serial"] or fit.intrinsics != out["intrinsics"]
                        or not np.allclose(fit.nominal_end_tag, m["end_tag"])
                        or any(getattr(fit, key) != m[key] for key in ("parent", "family", "id", "size_m"))):
                    warnings.append(f"{name}: fusion calibration mismatch")
                elif abs(dt) > .015 or m["ambiguous"]:
                    warnings.append(f"{name}: fusion skipped for timing or ambiguity")
                else:
                    try:
                        posterior, nis = update(fit, k, arm_end, m["corners"])
                        prior = np.array(fit.camera_arm) @ arm_end
                        fusion = {"nis": nis, "prior": gripper(prior, offset, gap, k, base),
                                  "estimate": gripper(posterior, offset, gap, k, base)}
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        warnings.append(f"{name}: fusion skipped: {exc}")
        calibrated = None
        cal = spec.get("calibration")
        if spec.get("calibration_error"):
            warnings.append(f"{arm}: {spec['calibration_error']}")
        if cal:
            if cal["serial"] != out["camera_serial"] or cal["intrinsics"] != out["intrinsics"]:
                warnings.append(f"{arm}: eye-to-hand camera mismatch")
            elif arm_end is not None and abs(dt) <= .015:
                # Independent of tag visibility. Never feed this back to the arm or alter its base frame.
                model = gripper(np.array(cal["camera_arm"]) @ arm_end, offset, gap, k, base)
                calibrated = dict(marker=cal["marker"], camera_arm=cal["camera_arm"], fk=model,
                                  delta=_difference(visual, model) if visual else None)
        out["grippers"][arm] = {"calibration": calibrated, "arm_end": None if arm_end is None else arm_end.tolist(), "fusion": fusion,
                                 "marker": name, "vision": visual, "fk": fk, "delta": delta,
                                 "gap_m": gap, "sample_dt_s": dt, "tcp_offset": list(offset)}
    return out
