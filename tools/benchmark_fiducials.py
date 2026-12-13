"""Offline Monte Carlo check on rendered bimanual head camera JPEGs. No device I/O.

Run from the repo root with the sim and fiducials extras installed.
Angles perturb the rendered pose, not commands sent to an arm.
"""
from copy import deepcopy
from pathlib import Path

import cv2
import mujoco
import numpy as np

from robot_utils.nodes.description.fiducials import inventory, mount
from robot_utils.nodes.perception3d.fiducials import observe
from robot_utils.nodes.perception3d.fusion import fit_reports, update
from robot_utils.nodes.perception3d.motion import quat_from_R
from robot_utils.nodes.perception3d.node import Fused
from robot_utils.nodes.perception3d.register import Intrinsics, inv, rigid
from robot_utils.nodes.sim.node import SimNode, world_from
from robot_utils.nodes.sim.world import load_config
from robot_utils.robots import load


def render(profile):
    path = Path(__file__).resolve().parents[1] / "deploy/sim/sim_fiducials.yaml"
    cfg = load_config(str(path), overrides={"time": {"run": False}}, robot=profile.sim)
    world = world_from("local", cfg, profile.name)
    sim = SimNode(world)
    rng = np.random.default_rng(230)
    try:
        m, d = world.m, world.d
        start = d.qpos.copy()
        k = Intrinsics.from_json(sim.cameras.cam("camera").intrinsics("color"))
        for i in range(100):
            d.qpos[:] = start
            for ix in world.arm_ix.values():
                if i:
                    d.qpos[ix.q] += rng.uniform(-1., 1., 7)*[.08, .08, .15, .14, .36, .21, .39]
            mujoco.mj_forward(m, d)
            c = d.cam("camera_color")
            camera = rigid(c.xmat.reshape(3, 3) @ np.diag([1., -1., -1.]), c.xpos)
            truth = {}
            for arm in world.arm_ix:
                b = d.body(arm+"_end_link")
                truth[arm] = inv(camera) @ rigid(b.xmat.reshape(3, 3), b.xpos)
            jpeg = sim.cameras.snapshot_jpeg("camera")
            yield Fused(dict(seq=i, t_color=i), jpeg, None, k, k, np.eye(4)), truth
    finally:
        sim.cameras.close()
        world.close()


def experiment(views, description, noise_scale):
    rng = np.random.default_rng(712)
    # Inject a camera-to-arm bias and imperfect mounting. Add random errors at the tag.
    X = rigid(cv2.Rodrigues(np.radians([1., -2., .5]))[0], [.015, -.009, .011])
    config = deepcopy(description)
    config.update(serial="SYNTHETIC", grippers={})
    for tag in config["fiducials"].values():
        tag["pose"]["xyz"][0] += .001
        tag["pose"]["rpy"][2] += .01
        arm = tag["parent"].split("/")[0]
        config["grippers"][arm] = {"mount": np.eye(4), "tcp": [-.2026, 0., 0.]}
    reports = []
    for f, truth in views:
        samples = {}
        for tag in description["fiducials"].values():
            arm = tag["parent"].split("/")[0]
            Y = mount(tag)
            T = truth[arm] @ Y
            rotation = cv2.Rodrigues(rng.normal(0, np.radians(.5)*noise_scale, 3))[0]
            noisy = rigid(rotation @ T[:3, :3], T[:3, 3] + rng.normal(0, .0015*noise_scale, 3))
            A = inv(X) @ noisy @ inv(Y)
            tcp = (A @ [-.2026, 0, 0, 1])[:3]
            samples[arm] = [(f.header["t_color"], {"pose": (tcp, quat_from_R(A[:3, :3])), "g_gap": .03})]
        reports.append(observe(f, config, samples))

    print(f"Injected FK SD {1.5*noise_scale:g} mm, {0.5*noise_scale} deg")
    for name, tag in description["fiducials"].items():
        arm = tag["parent"].split("/")[0]
        fit = fit_reports(reports[:60], name, (.001, np.radians(.5)))
        print(name, "fit SD (px, mm, deg)",
              np.round([fit.pixel_sd, fit.translation_sd_m*1000, np.degrees(fit.rotation_sd_rad)], 3))
        rows = []
        for (frame, truth), report in zip(views[60:], reports[60:]):
            m = report["markers"].get(name)
            if not m or m["ambiguous"]:
                continue
            g = report["grippers"][arm]
            A = np.array(g["arm_end"])
            try:
                fused, _ = update(fit, frame.color_k, A, m["corners"])
            except ValueError:
                continue
            V = np.array(m["pose"]["camera"])
            estimates = [A, np.array(fit.camera_arm) @ A, V @ inv(np.array(m["end_tag"])),
                         V @ inv(np.array(fit.end_tag)), fused, V @ inv(mount(tag))]
            points = np.array([[-.2026, 0, 0, 1], [0., 0, 0, 1]]).T
            rows.append(np.linalg.norm((np.array(estimates)-truth[arm]) @ points, axis=1)*1000)
        print(f"{len(rows)}/40 held-out pairs. Rows are uncalibrated FK, calibrated FK, nominal vision, "
              "calibrated vision, fused, known-mount vision. Columns are TCP and midpoint (mm).")
        if rows:
            print("median and p90", np.percentile(rows, [50, 90], axis=0).round(3))


if __name__ == "__main__":
    profile = load("openarm_bimanual")
    views = list(render(profile))
    for scale in (1., .2):
        experiment(views, inventory(profile.description), scale)
