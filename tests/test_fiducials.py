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
    config["grippers"] = {"arm_left": {"mount": np.eye(4).tolist(), "tcp": [-.2026, 0., 0.]}}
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


def test_low_contrast_opponent_projection():
    # Filament colours under indoor light. Nearly identical blue, 2 grey levels apart.
    palette = dict(field=[102, 78, 129], code=[72, 88, 129])
    pix = np.uint8([[palette["field"][::-1], palette["code"][::-1]]])
    assert np.ptp(palette_image(pix, None)) < 5
    projected = palette_image(pix, palette)
    assert int(projected[0, 0]) - int(projected[0, 1]) >= 210
    np.testing.assert_array_equal(palette_image(pix+20, palette), projected)
    np.testing.assert_array_equal(palette_image(pix, dict(field=palette["code"], code=palette["field"])),
                                  projected[:, ::-1])


def test_low_contrast_two_tags_in_mjpeg():
    f = scene()
    bgr = np.full((480, 640, 3), 88, np.uint8)
    for x, (name, tag) in zip((90, 380), f.marker_config["fiducials"].items()):
        palette = dict(field=[102, 78, 129], code=[72, 88, 129])
        f.marker_config["palettes"][name] = palette
        tag["id"] = 13 if name.startswith("left") else 2
        bits = cv2.aruco.generateImageMarker(dictionary(tag["family"]), tag["id"], 84)
        bgr[150:258, x:x+108] = palette["field"][::-1]
        bgr[162:246, x+12:x+96][bits == 0] = palette["code"][::-1]
    f.color = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    obs = observe(f, f.marker_config, {})
    assert {k: m["id"] for k, m in obs["markers"].items()} == {"left_gripper": 13, "right_gripper": 2}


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


def test_camera_arm_comparison_does_not_require_fusion_or_visibility(monkeypatch):
    from robot_utils.nodes.description.fiducials import mount
    from robot_utils.nodes.perception3d.fiducials import marker_input, observe_record
    from robot_utils.nodes.perception3d.fusion import Fit
    from robot_utils.nodes.perception3d.node import ArmReader

    f = scene()
    key = "left_gripper"
    arm = "arm_left"
    tag = f.marker_config["fiducials"][key]
    T = np.eye(4)
    T[0, 3] = -.02
    fit = Fit(**{k: tag[k] for k in ("id", "family", "size_m", "parent")},
              marker=key, serial="TEST", intrinsics=K.to_json(), camera_arm=T.tolist(),
              end_tag=mount(tag).tolist(), nominal_end_tag=mount(tag).tolist(),
              pixel_sd=.5, rotation_sd_rad=.01, translation_sd_m=.001, validation={})
    node = PerceptionNode(None, None, None)
    node.marker_calibrations[fit.parent] = fit
    monkeypatch.setattr(ArmReader, "start", lambda self: None)
    desc = dict(f.marker_config, arms=[dict(name=arm, frame=arm, tcp=[-.2026, 0, 0])],
                frames_in_base={arm: np.eye(4).tolist()})
    cfg = dict(node._marker_setup(desc), serial="TEST")
    f.marker_config = cfg
    vision = observe(f, cfg, {})["grippers"][arm]["vision"]
    V = np.array(vision["end_link"]["camera"])
    row = dict(pose=(np.array(vision["camera"]["tcp"]) + [.02, 0, 0], quat_from_R(V[:3, :3])), g_gap=.03)
    samples = {arm: [(10.003, row)]}
    result = observe(f, cfg, samples)
    g = result["grippers"][arm]
    assert g["fusion"] is None
    assert g["delta"]["tcp"] == pytest.approx(.02)
    assert g["calibration"]["delta"]["tcp"] < 1e-6
    header = dict(f.header, color={"offset": 0, "len": len(f.color)}, marker_input=marker_input(f, samples))
    assert observe_record(header, f.color) == result
    f.color = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    unseen = observe(f, cfg, samples)["grippers"][arm]
    assert unseen["vision"] is None and unseen["calibration"]["fk"] == g["calibration"]["fk"]
    assert observe(f, cfg, {arm: [(10.03, row)]})["grippers"][arm]["calibration"] is None
    assert observe(f, dict(cfg, serial="OTHER"), samples)["grippers"][arm]["calibration"] is None
    tag["id"] = 4
    assert "calibration" not in node._marker_setup(desc)["grippers"][arm]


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



def test_offboard_record_is_equivalent_without_server_detection(monkeypatch):
    from robot_utils.nodes.perception3d.fiducials import observe_record
    from types import SimpleNamespace
    from threading import Event

    node = PerceptionNode(None, None, None)
    f = scene()
    # A fit never crosses the wire, even if one is installed on the upstream node.
    f.marker_config["fits"] = {"private": object()}
    history = [(10.003, {"pose": (np.array([.1, .05, .5]), np.array([1., 0., 0., 0.])),
                         "offset": [-.1, 0., 0.], "g_gap": .043})]
    node.arm_readers["arm_left"] = SimpleNamespace(history=history, wake=Event(), stop=Event())
    def fail(*args):
        pytest.fail("offboard-only request must not call upstream detector")
    monkeypatch.setattr(node, "observations", fail)
    with TestClient(create_app(node, start=False)) as client:
        f.t_published = time.monotonic()
        node.slot.publish(f)
        data = client.get("/frame?marker_input=true&depth=false").content
        n, = struct.unpack(">I", data[:4])
        header, payload = json.loads(data[4:4+n]), data[4+n:]
        assert payload == f.color
        assert not header["depth"]["len"] and "observations" not in header
        assert "fits" not in header["marker_input"]["config"]
        assert observe_record(header, payload) == observe(f, f.marker_config, {"arm_left": history})
        assert client.get("/frame?observe=true&marker_input=true").status_code == 422
        assert client.get("/frame?color=false&marker_input=true").status_code == 422
        with pytest.raises(ValueError, match="complete"):
            observe_record(header, payload[:-1])
        with pytest.raises(ValueError, match="incompatible"):
            observe_record({}, payload)


def test_camera_fit_and_gated_fusion():
    pytest.importorskip("scipy")
    from robot_utils.nodes.perception3d.fusion import fit_reports, project, square, update
    from robot_utils.nodes.perception3d.register import inv, rigid
    from robot_utils.nodes.description.fiducials import mount
    rng = np.random.default_rng(90)
    tag = inventory(load("openarm_bimanual").description)["fiducials"]["left_gripper"]
    Y = mount(tag)
    X = rigid(cv2.Rodrigues(np.array([.02, .01, -.03]))[0], [.01, -.02, 0.])
    reports = []
    for i in range(50):
        V = rigid(cv2.Rodrigues(rng.normal([2.85, 0., 0.], .28))[0], rng.normal([0., 0., .43], .04))
        corners = project(K, V, square(.0336)).reshape(4, 2) + rng.normal(0, .17, (4, 2))
        noisy = rigid(cv2.Rodrigues(rng.normal(0, .004, 3))[0] @ V[:3, :3],
                      V[:3, 3] + rng.normal(0, .0005, 3))
        A = inv(X) @ noisy @ inv(Y)
        g = dict(arm_end=A.tolist(), sample_dt_s=.002)
        marker = dict(tag, corners=corners.tolist(), end_tag=Y.tolist(), ambiguous=False, pose=dict(camera=V.tolist()))
        reports.append(dict(camera_serial="TEST", intrinsics=K.to_json(), markers=dict(left_gripper=marker),
                            grippers=dict(arm_left=g)))
    fit = fit_reports(reports, "left_gripper")
    assert np.linalg.norm(np.array(fit.camera_arm)[:3, 3] - X[:3, 3]) < .003
    assert .08 < fit.pixel_sd < .30
    assert .00015 < fit.translation_sd_m < .001
    assert fit.validation["n_test"] == 10
    exact = project(K, X @ A @ Y, square(.0336)).reshape(4, 2)
    posterior, nis = update(fit, K, A, exact)
    assert nis < 1
    np.testing.assert_allclose(posterior, X @ A, atol=.004)
    with pytest.raises(ValueError, match="inconsistent"):
        update(fit, K, A, exact + 80)
    with pytest.raises(ValueError, match="vary"):
        fit_reports([reports[0]]*25, "left_gripper")
    reports[-1]["camera_serial"] = "another"
    with pytest.raises(ValueError, match="mixed"):
        fit_reports(reports, "left_gripper")


def test_edge_refinement():
    from robot_utils.nodes.perception3d.fiducials import refine_edges
    field = np.full((100, 100), 230, np.uint8)
    field[20:80, 20:80] = 20
    truth = np.array([[19.5, 19.5], [79.5, 19.5], [79.5, 79.5], [19.5, 79.5]])
    initial = truth + np.array([[.4, -.5], [.5, .3], [-.5, .4], [.2, -.4]])
    refined = refine_edges(cv2.GaussianBlur(field, (5, 5), .8), initial)
    assert np.max(np.abs(refined-truth)) < .1
    np.testing.assert_equal(refine_edges(field*0, initial), initial)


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
