"""Generate the OpenArm v2 arm URDFs (left and right) from Anvil's OpenArm v2 bimanual URDF (README.md).

    python -m robot_utils.robots.openarm.build_urdf            # reads anvil/openarm_v2_bimanual.urdf, writes urdf/

Source: ``anvil/openarm_v2_bimanual.urdf`` and its meshes (the owner's copy of Anvil's package, obtained 2026-11-25,
vendored unchanged; README.md "Source and licence"). Each arm, in our conventions (the arm node, the sim and the WBC
rely on them):

- **prefixes stripped** (``right_joint_3`` -> ``joint3``, ``right_link3`` -> ``link3``); Anvil's ``link0`` is our
  ``base_link``, with its axes turned to the body's (x forward, z up: the profile mounts it with rpy 0). Anvil mounts
  link0 on its torso with rpy (-+pi/2, 0, 0) (its 1.5708); that rotation is folded into base_link's geometry and
  joint1's origin, so link1..link7 keep Anvil's own frames. At q = 0 every joint axis and joint origin coincides with
  Enactic's (our previous URDFs; test_openarm.py checks it by FK): the same q is the same arm pose;
- **as Anvil's**: joint origins (joint2's and joint4's slid along their axes onto the joint centres: ``AXIS_SNAP``),
  axes, limits (J6 as Anvil states it: left -45..+70 deg, right -70..+45), efforts, velocities, inertials, visual
  meshes and their materials (multi-material OBJs), the arm links' collision meshes (the convex decompositions:
  README.md "Collisions"), the J6 crank / bar linkage (``link6_crank``, ``link6_bar``: mimic joints of joint6);
- **J1, the one deliberate change** (``J1_WINDOW``): Enactic's window, not Anvil's +-140 deg;
- **the Anvil gripper** mapped onto ``end_link`` / ``finger_left`` / ``finger_right`` (``hand_frames``): Anvil's hand
  (fixed on link7) becomes end_link's geometry and inertia; end_link sits at the fingertips (the fine tips' far end),
  midway between the jaws, x out of the fingertips, its y = -hand y, so that at every q it has the orientation our
  previous end_link had (the jaws along it, z toward the wrist camera). ``finger_left`` is Anvil's actuated
  ``finger_joint1`` (its "right_finger", moving along end_link +y), ``finger_right`` its mimic (-1); travel 0..0.05 m
  per finger (Anvil's URDF; README.md on the 110 mm in Anvil's docs); effort and velocity as Anvil's; the gripper
  collides as its type's boxes (``GRIPPER``).
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "anvil" / "openarm_v2_bimanual.urdf"
MESH_PREFIX = "../anvil/"          # the source's mesh paths are relative to it; ours from urdf/
DEG = math.pi / 180
# The torso mount's rotation of each arm's link0 (Anvil's left/right_body_link0_joint rpy, -+1.5708 = pi/2 rounded):
# folded into base_link so base_link's axes are the body's.
MOUNT_ROLL = {"left": -math.pi / 2, "right": math.pi / 2}
# J1, the one deliberate change from Anvil (the owner's choice, 2026-11-25): Enactic's window, right -80..+200 deg,
# left -200..+80 (200 deg of forward flexion on both), not Anvil's +-140 deg (+-2.4435). The window is a mounting
# choice, not a joint property (both span 280 deg, centred 60 deg apart; re-clocking the J1 housing or another
# mounting plate shifts it), and Enactic's keeps the overhead forward reach (200 vs 140 deg forward), which matters
# more for human teleop than Anvil's 60 deg more backward (140 vs 80). Mapped physically: Anvil's joint1 axis is its
# link0 +z on both sides, which the mount turns into the body's +y on the left and -y on the right, exactly Enactic's
# axes (left +y, right -y), and the zero pose is the same (the arm hanging down), so the same numbers are the same arm
# poses (FK: test_openarm.py).
J1_WINDOW = {"left": (-3.4907, 1.3963), "right": (-1.3963, 3.4907)}
ANVIL_J1 = (-2.4435, 2.4435)
# end_link on Anvil's hand: the fingertips' far end along the hand's z (the fine tips' farthest vertices, 0.1027 /
# 0.1023 m on the two fingers at q = 0: their mean), midway between the jaws (hand y = 0), on the hand's centre plane
# (hand x = 0, where Anvil's hand_tcp lies); x = hand z (out of the fingertips), y = -hand y, z = hand x.
TIP = 0.1025
# Joints whose origin Anvil offsets along their own axis (joint2 by 30.1 mm, joint4 by 31.5 mm, the left and right
# differently): each origin is slid along its axis onto the previous joint's axis (``AXIS_SNAP``), as Enactic places
# them, so the joint origins are the shoulder centre (joint2), the elbow (joint4) and the wrist centre (joint6) on both
# arms, as the WBC's human-like model and its capsules take them (arm_type.yaml ``geometry``). Sliding an origin along
# its axis moves the child link's frame, not the link: its geometry, inertial and the next joint's origin move back by
# the same amount, so the model is physically Anvil's.
AXIS_SNAP = (2, 4)
# The gripper collides as its type's boxes (robots/grippers.py ``anvil``, bounded from Anvil's visual meshes), not as
# Anvil's 28 hand and 24 + 24 finger convex pieces: the sim's grasp contact uses the jaw boxes anyway (world.py
# ``_jaws``), the hand's pieces cost ~40 % more solver time in contact than its boxes, and four of them
# (hand_collision_c00..c03) are a 168 mm wide rail that matches no visual mesh (README.md "Collisions").
GRIPPER = "anvil"
R_HAND_END = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])     # columns: end x, y, z in hand axes


# -- small transforms ---------------------------------------------------------------------------------------------

def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def matrix_rpy(R: np.ndarray) -> tuple:
    p = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    if abs(math.cos(p)) < 1e-9:
        return (math.atan2(-R[1, 2], R[1, 1]), p, 0.0)
    return (math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0]))


def T_of(origin) -> np.ndarray:
    T = np.eye(4)
    if origin is not None:
        T[:3, :3] = rpy_matrix(*[float(v) for v in (origin.get("rpy") or "0 0 0").split()])
        T[:3, 3] = [float(v) for v in (origin.get("xyz") or "0 0 0").split()]
    return T


def T_make(R=np.eye(3), p=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _f(v) -> str:
    return " ".join("0" if abs(float(x)) < 1e-12 else f"{float(x):.9g}" for x in v)


def set_origin(el: ET.Element, T: np.ndarray) -> None:
    o = el.find("origin")
    if o is None:
        o = ET.Element("origin")
        el.insert(0, o)
    o.attrib.clear()
    o.set("xyz", _f(T[:3, 3]))
    o.set("rpy", _f(matrix_rpy(T[:3, :3])))


# -- pieces -----------------------------------------------------------------------------------------------------

def geometry(src_link: ET.Element, dst: ET.Element, T: np.ndarray = np.eye(4), tags=("visual", "collision")) -> None:
    """``src_link``'s visual / collision elements onto ``dst``, each placed by T (dst <- src frame), mesh paths made
    relative to urdf/."""
    for tag in tags:
        for g in src_link.findall(tag):
            g2 = ET.fromstring(ET.tostring(g))
            set_origin(g2, T @ T_of(g.find("origin")))
            for m in g2.iter("mesh"):
                m.set("filename", MESH_PREFIX + m.get("filename"))
            dst.append(g2)


def inertial(src_link: ET.Element, dst: ET.Element, T: np.ndarray = np.eye(4)) -> None:
    """``src_link``'s inertial onto ``dst``, placed by T: the COM moved, the tensor turned into dst's axes."""
    i = src_link.find("inertial")
    To = T @ T_of(i.find("origin"))
    t = i.find("inertia")
    I = np.array([[float(t.get(a)) for a in r] for r in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"),
                                                            ("ixz", "iyz", "izz"))])
    R = To[:3, :3]
    I2 = R @ I @ R.T
    el = ET.SubElement(dst, "inertial")
    ET.SubElement(el, "origin", xyz=_f(To[:3, 3]), rpy="0 0 0")
    ET.SubElement(el, "mass", value=i.find("mass").get("value"))
    ET.SubElement(el, "inertia", **{k: f"{I2[a, b]:.9g}" for k, (a, b) in
                                    (("ixx", (0, 0)), ("ixy", (0, 1)), ("ixz", (0, 2)), ("iyy", (1, 1)),
                                     ("iyz", (1, 2)), ("izz", (2, 2)))})


def joint(robot: ET.Element, src: ET.Element, name: str, parent: str, child: str, T: np.ndarray = None,
          limit: dict = None, mimic: str = None) -> ET.Element:
    """A joint as ``src`` (Anvil's), renamed and re-parented; origin T (default Anvil's), limit overrides."""
    j = ET.SubElement(robot, "joint", name=name, type=src.get("type"))
    o = ET.SubElement(j, "origin")
    Tj = T_of(src.find("origin")) if T is None else T
    o.set("xyz", _f(Tj[:3, 3]))
    o.set("rpy", _f(matrix_rpy(Tj[:3, :3])))
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    if src.get("type") != "fixed":
        ET.SubElement(j, "axis", xyz=src.find("axis").get("xyz"))
        a = {k: src.find("limit").get(k) for k in ("lower", "upper", "effort", "velocity")}
        a.update(limit or {})
        ET.SubElement(j, "limit", **a)
    m = src.find("mimic")
    if m is not None:
        ET.SubElement(j, "mimic", joint=mimic, multiplier=m.get("multiplier", "1"), offset=m.get("offset", "0"))
    return j


def gripper_boxes(lk: ET.Element, frame: str, sy: float = 1.0) -> None:
    """The gripper type's ``frame`` boxes (``end`` or ``finger``; the right finger mirrored in y) as ``lk``'s
    collision geometry."""
    from ..grippers import get
    g = get(GRIPPER)
    for b, nm in zip(g.boxes, g.box_names):
        if b[0] != frame:
            continue
        c = ET.SubElement(lk, "collision", name=f"{lk.get('name')}_{nm.replace(' ', '_')}")
        ET.SubElement(c, "origin", xyz=_f([b[1] / 1000, sy * b[2] / 1000, b[3] / 1000]), rpy="0 0 0")
        ET.SubElement(ET.SubElement(c, "geometry"), "box", size=_f([v / 1000 for v in b[4:7]]))


def hand_frames(src: ET.Element, side: str) -> dict:
    """Where the gripper's frames are (4x4): ``end`` in link7 (end_link), each Anvil finger frame at q = 0 in
    end_link (``finger_<anvil name>``), Anvil's ``tcp`` and ``wrist_cam`` in end_link."""
    px = f"{side}_"
    J = {j.get("name"): j for j in src.findall("joint")}
    T_7h = T_of(J[px + "openarm_hand_joint"].find("origin"))
    T_he = T_make(R_HAND_END, (0.0, 0.0, TIP))
    T_eh = np.linalg.inv(T_he)
    out = {"end": T_7h @ T_he, "hand_in_end": T_eh}
    for jn, nm in (("finger_joint1", "right_finger"), ("finger_joint2", "left_finger")):
        out["finger_" + nm] = T_eh @ T_of(J[px + jn].find("origin"))
    out["tcp"] = T_eh @ T_of(J[px + "hand_tcp_joint"].find("origin"))
    out["wrist_cam"] = T_eh @ T_of(J[px + "wrist_cam_joint"].find("origin"))
    return out


def snaps(J: dict, px: str) -> dict:
    """{link: 4x4}: the slide of each ``AXIS_SNAP`` joint's child frame along that joint's axis, onto the previous
    joint's axis (the closest point between the two axis lines; the parent frame's origin lies on the previous axis)."""
    out = {}
    for k in AXIS_SNAP:
        j, jp = J[f"{px}joint_{k}"], J[f"{px}joint_{k - 1}"]
        T = T_of(j.find("origin"))
        o, d2 = T[:3, 3], T[:3, :3] @ np.array([float(v) for v in j.find("axis").get("xyz").split()])
        d1 = np.array([float(v) for v in jp.find("axis").get("xyz").split()])
        # min |o + s d2 - t d1| over s, t (unit vectors)
        b = d1 @ d2
        s = (b * (o @ d1) - (o @ d2)) / (1 - b * b)
        out[f"link{k}"] = T_make(p=s * np.array([float(v) for v in j.find("axis").get("xyz").split()]))
    return out


def arm(src: ET.Element, side: str) -> ET.Element:
    px = f"{side}_"
    links = {lk.get("name"): lk for lk in src.findall("link")}
    J = {j.get("name"): j for j in src.findall("joint")}
    robot = ET.Element("robot", name=f"openarm_v2_{side}_arm")
    T0 = T_make(rpy_matrix(MOUNT_ROLL[side], 0.0, 0.0))                 # base_link <- Anvil link0
    H = hand_frames(src, side)
    S = snaps(J, px)                                                    # link -> its frame's slide (AXIS_SNAP)

    # links: base_link (Anvil's link0 turned to the body's axes; it has no visual mesh in Anvil's package, its torso
    # covers it: its collision mesh is drawn), link1..link7 and the J6 linkage as Anvil's, end_link (Anvil's hand),
    # the fingers
    base = ET.SubElement(robot, "link", name="base_link")
    inertial(links[px + "link0"], base, T0)
    geometry(links[px + "link0"], base, T0, tags=("collision",))
    for c in list(base.findall("collision")):
        v = ET.fromstring(ET.tostring(c).replace(b"<collision", b"<visual").replace(b"</collision", b"</visual"))
        v.set("name", "base_link_shell")
        ET.SubElement(v, "material", name="sheet_metal").append(ET.Element("color", rgba="0.88 0.89 0.9 1"))
        base.insert(list(base).index(c), v)
    for n in ("link1", "link2", "link3", "link4", "link5", "link6", "link6_crank", "link6_bar", "link7"):
        lk = ET.SubElement(robot, "link", name=n)
        Si = np.linalg.inv(S.get(n, np.eye(4)))
        inertial(links[px + n], lk, Si)
        geometry(links[px + n], lk, Si)
    end = ET.SubElement(robot, "link", name="end_link")
    inertial(links[px + "hand"], end, H["hand_in_end"])
    geometry(links[px + "hand"], end, H["hand_in_end"], tags=("visual",))
    gripper_boxes(end, "end")
    fingers = (("finger_left", "right_finger", "finger_joint1"), ("finger_right", "left_finger", "finger_joint2"))
    for ours, theirs, _ in fingers:
        lk = ET.SubElement(robot, "link", name=f"{ours}_link")
        # the finger link's frame is end_link's at q = 0 (the jaw boxes, the arm node's finger frames assume it)
        inertial(links[px + theirs], lk, H["finger_" + theirs])
        geometry(links[px + theirs], lk, H["finger_" + theirs], tags=("visual",))
        gripper_boxes(lk, "finger", 1.0 if ours == "finger_left" else -1.0)

    # joints
    for k in range(1, 8):
        src_j = J[f"{px}joint_{k}"]
        parent = "base_link" if k == 1 else f"link{k - 1}"
        if k == 1:
            robot.append(ET.Comment(
                f" joint1: Enactic's window {J1_WINDOW[side][0]}..{J1_WINDOW[side][1]} rad "
                f"({'-200..+80' if side == 'left' else '-80..+200'} deg: 200 deg of forward flexion), NOT Anvil's "
                f"{ANVIL_J1[0]}..{ANVIL_J1[1]} (+-140 deg). The owner's choice, 2026-11-25: the window is a mounting "
                "choice, and Enactic's keeps the overhead forward reach. Mapped by FK (Anvil's and Enactic's joint1 "
                "axes and zero poses coincide), README.md. "))
            joint(robot, src_j, "joint1", parent, "link1", T0 @ T_of(src_j.find("origin")),
                  limit={"lower": f"{J1_WINDOW[side][0]}", "upper": f"{J1_WINDOW[side][1]}"})
        else:
            T = np.linalg.inv(S.get(parent, np.eye(4))) @ T_of(src_j.find("origin")) @ S.get(f"link{k}", np.eye(4))
            joint(robot, src_j, f"joint{k}", parent, f"link{k}", T)
    for n in ("link6_crank", "link6_bar"):
        src_j = J[f"{px}{n}_joint"]
        joint(robot, src_j, f"{n}_joint", src_j.find("parent").get("link")[len(px):], n, mimic="joint6")
    fj = ET.SubElement(robot, "joint", name="end_joint", type="fixed")
    ET.SubElement(fj, "origin", xyz=_f(H["end"][:3, 3]), rpy=_f(matrix_rpy(H["end"][:3, :3])))
    ET.SubElement(fj, "parent", link="link7")
    ET.SubElement(fj, "child", link="end_link")
    for ours, theirs, jn in fingers:
        src_j = J[px + jn]
        lim = src_j.find("limit")
        j = ET.SubElement(robot, "joint", name=ours, type="prismatic")
        ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(j, "parent", link="end_link")
        ET.SubElement(j, "child", link=f"{ours}_link")
        ET.SubElement(j, "axis", xyz="0 1 0")
        hi = float(lim.get("upper"))
        lo_, hi_ = ("0", f"{hi:.9g}") if ours == "finger_left" else (f"{-hi:.9g}", "0")
        ET.SubElement(j, "limit", lower=lo_, upper=hi_, effort=lim.get("effort"), velocity=lim.get("velocity"))
        if ours == "finger_right":
            ET.SubElement(j, "mimic", joint="finger_left", multiplier="-1", offset="0")
    return robot


def render(src: ET.Element, side: str) -> str:
    """One arm's URDF text, as written to urdf/."""
    r = arm(src, side)
    ET.indent(r, space="  ")
    head = (f"<?xml version=\"1.0\"?>\n<!-- OpenArm v2 {side} arm with the Anvil gripper: Anvil's OpenArm v2 "
            "bimanual URDF (anvil/, README.md: no licence included) in our conventions, Enactic's J1 window. "
            "GENERATED by build_urdf.py: do not edit. -->\n")
    return head + ET.tostring(r, encoding="unicode") + "\n"


def main() -> None:
    src = ET.parse(SRC).getroot()
    for side in ("left", "right"):
        (HERE / "urdf" / f"openarm_v2_{side}_arm.urdf").write_text(render(src, side))
        print("wrote", side)


if __name__ == "__main__":
    main()
