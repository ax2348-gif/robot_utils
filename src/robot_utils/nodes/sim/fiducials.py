"""Render physical tag faces in the MuJoCo scene only. No contacts, telemetry or detector shortcuts."""
import mujoco
import numpy as np

from ..description.fiducials import mount
from ..perception3d.fiducials import dictionary


def markers(model, info):
    import cv2
    for tag in info["fiducials"].values():
        name = tag["parent"].replace("/", "_")
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            continue
        palette = info["palettes"].get(tag["palette"], {"field": [255]*3, "code": [0]*3})
        codes = dictionary(tag["family"])
        n = codes.markerSize + 2
        grid = cv2.aruco.generateImageMarker(codes, tag["id"], n)
        cell = tag["size_m"] / n
        width = tag["size_m"] / 2 + cell
        boxes = [([0, 0, -0.0016], [width, width, 0.0015], "field")]
        for y, x in zip(*np.where(grid == 0)):
            boxes.append(([(x-(n-1)/2)*cell, ((n-1)/2-y)*cell, -0.00005], [cell/2, cell/2, 0.00005], "code"))
        # The OpenArm profile's stock camera occupies the mounting holes used by this accessory.
        hide = {i for i in np.flatnonzero(model.geom_bodyid == body)
                if model.geom(i).name.endswith(("_hand_camera_gray_visual", "_wrist_camera_arm", "_wrist_camera"))}
        if name.endswith("_end_link"):
            hide.update(i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name == "wrist_camera_depth_optical")
        yield body, mount(tag), hide, [(np.array(p), np.array(s), np.array([*palette[c], 255], np.float32)/255)
                                       for p, s, c in boxes]


def draw(scene, data, tags):
    for body, T, hide, boxes in tags:
        for i in range(scene.ngeom):
            g = scene.geoms[i]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in hide:
                g.pos[:] = (0, 0, -1000)
        R = data.xmat[body].reshape(3, 3)
        pos = data.xpos[body] + R @ T[:3, 3]
        rot = R @ T[:3, :3]
        for offset, size, color in boxes:
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, size, pos + rot @ offset, rot.ravel(), color)
            g.specular = 0
            scene.ngeom += 1
