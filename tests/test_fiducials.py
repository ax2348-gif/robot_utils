"""Use printed bits and camera pixels, including colours that grayscale cannot distinguish."""
import json
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robot_utils.nodes.description.fiducials import inventory
from robot_utils.nodes.perception3d.fiducials import dictionary, observe, palette_image, pose
from robot_utils.nodes.perception3d.motion import quat_from_R
from robot_utils.nodes.perception3d.node import Fused, PerceptionNode
from robot_utils.nodes.perception3d.register import Intrinsics
from robot_utils.nodes.perception3d.server import create_app
from robot_utils.robots import load

cv2 = pytest.importorskip("cv2", minversion="4.8")
K = Intrinsics(700, 700, 320, 240, 640, 480)


def scene():
    config = inventory(load("openarm_bimanual").description)
    config["base_source"] = "nominal"
    config["grippers"] = {"arm_left": {"mount": np.eye(4), "tcp": [-.2026, 0., 0.]}}
    # Two palettes in a single frame. Left is equal luma, right conventional.
    config["palettes"]["left_gripper"] = dict(field=[220, 78, 66], code=[24, 158, 169])
    config["palettes"]["right_gripper"] = dict(field=[255]*3, code=[0]*3)
    image = np.zeros((480, 640, 3), np.uint8)
    for x, name in [(45, "left_gripper"), (355, "right_gripper")]:
        tag = config["fiducials"][name]
        pair = config["palettes"][tag["palette"]]
        bits = cv2.aruco.generateImageMarker(dictionary(tag["family"]), tag["id"], 140)
        image[100:340, x:x+240] = pair["field"][::-1]
        image[150:290, x+50:x+190][bits == 0] = pair["code"][::-1]
    gray = palette_image(image, None)
    assert np.ptp(gray[150:290, 95:235]) <= 1
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes()
    h = dict(seq=42, t_color=10., color={}, depth={})
    return Fused(h, data, np.zeros((480, 640), np.uint16), K, K, np.eye(4), time.monotonic(), config)


def test_inventory():
    d = inventory(load("openarm_bimanual").description)
    a, b = d["fiducials"].values()
    assert a["palette"] != b["palette"]
    assert d["palettes"][a["palette"]] == d["palettes"][b["palette"]]
    for invalid in (dict(id=b["id"]), dict(id=35), dict(size_m=0), dict(palette="none")):
        with pytest.raises(ValueError):
            inventory(dict(d, fiducials={"a": dict(a, **invalid), "b": b}))


def test_measurement_independence():
    f = scene()
    cfg = f.marker_config
    obs = observe(f, cfg, {})
    assert set(obs["markers"]) == {"left_gripper", "right_gripper"}
    T = np.asarray(obs["links"]["left_gripper"]["pose"]["camera"])
    g = obs["grippers"]["arm_left"]
    assert g["fk"] is None and "left" not in g["vision"]["camera"]
    tcp = g["vision"]["camera"]["tcp"]
    measured = {"pose": (np.array(tcp) + [.02, 0, 0], quat_from_R(T[:3, :3])), "g_gap": .045}
    samples = {"arm_left": [(10.004, measured)]}
    paired = observe(f, cfg, samples)["grippers"]["arm_left"]
    assert paired["vision"]["camera"]["tcp"] == tcp
    assert paired["delta"]["tcp"] == pytest.approx(.02)
    p = paired["vision"]["camera"]
    assert np.linalg.norm(np.subtract(p["left"], p["right"])) == pytest.approx(.045)
    f.T_cd_base = None
    g = observe(f, cfg, samples)["grippers"]["arm_left"]
    assert g["vision"]["base"] is None and g["fk"] is None and g["vision"]["camera"] == p
    f.header["t_color"] += .1
    assert observe(f, cfg, samples)["grippers"]["arm_left"]["gap_m"] is None
    f.header["covered"] = True
    assert not observe(f, cfg, samples)["markers"]


def test_pose_with_distortion():
    k = Intrinsics(712, 704, 320, 240, 640, 480, (.05, .02, .01, -.1, .04, .03, .003, -.005))
    R = cv2.Rodrigues(np.array([2.8, .08, .2]))[0]
    t = np.array([.12, .06, .42])
    pts = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * .0168
    uv = np.column_stack(k.project(pts @ R.T + t))
    T, err, _ = pose(k, uv, .0336)
    assert err < 1e-5
    np.testing.assert_allclose(T[:3], np.column_stack((R, t)), atol=1e-6)


def test_observation_routes():
    node = PerceptionNode(None, None, None)
    with TestClient(create_app(node, start=False)) as client:
        f = scene()
        node.slot.publish(f)
        report = client.get("/fiducials").json()
        assert report["markers"]["right_gripper"]["id"] == 13
        for key in ["links", "grippers"]:
            assert client.get("/"+key+"/observed").json()[key] == report[key]
        for enabled in [True, False]:
            data = client.get("/frame", params={"observe": enabled}).content
            n, = struct.unpack(">I", data[:4])
            h = json.loads(data[4:4+n])
            assert h.get("observations") == (report if enabled else None)
            assert data[4+n:].startswith(f.color)
        f.t_published -= 2
        assert client.get("/fiducials?timeout=0.01").status_code == 503


def test_mujoco_head_camera():
    pytest.importorskip("mujoco")
    from sim_helpers import gl_available
    if not gl_available():
        pytest.skip("no GL context")
    from robot_utils.nodes.sim.node import SimNode, world_from
    from robot_utils.nodes.sim.world import load_config
    profile = load("openarm_bimanual")
    path = Path(__file__).resolve().parents[1] / "deploy/sim/sim_fiducials.yaml"
    cfg = load_config(str(path), overrides={"time": {"run": False}}, robot=profile.sim)
    world = world_from("local", cfg, profile.name)
    sim = SimNode(world)
    try:
        k = Intrinsics.from_json(sim.cameras.cam("camera").intrinsics("color"))
        jpeg = sim.cameras.snapshot_jpeg("camera")
        f = Fused(dict(seq=1, t_color=0), jpeg, None, k, k)
        report = observe(f, inventory(profile.description), {})
        assert {m["id"] for m in report["markers"].values()} == {2, 13}
        for arm, gap in [("arm_left", .045), ("arm_right", .03)]:
            assert 2*world.d.qpos[world.arm_ix[arm].finger_q] == pytest.approx(gap, abs=.001)
    finally:
        sim.cameras.close()
        world.close()
