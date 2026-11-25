"""Gripper types: a parallel gripper on an arm's end_link (two prismatic fingers along end_link y, the right one
mimicking the left; one motor through a pinion and racks). What the arm node's gripper law, the sim's finger joints
and contacts, the URDF, the block views and the WBC need of one.

- ``rebot``: the reBot arm's own gripper (arm/config.py, arm/geometry.py: unchanged; the reBot arm keeps it).
- ``anvil``: Anvil's Customizable Gripper, as on the Anvil OpenArm 2.0 (robots/openarm/README.md): 0-110 mm,
  linear direct drive, a DM-J4310-2EC motor (below: what is stated, what is derived).

The frame is the reBot's end_link convention: origin at the fingertips midway between the jaws, x out of the
fingertips (the approach), y the jaw travel (the left jaw at +y), z completing it. Boxes are arm/geometry.py's
format ``[frame, cx, cy, cz, sx, sy, sz]`` (mm, axis-aligned): frame ``end`` (on end_link) or ``finger`` (on the left
finger at gap 0, its inner face at y = 0; the right finger is its mirror in y).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

REBOT = "rebot"


@dataclass(frozen=True)
class GripperType:
    name: str
    boxes: tuple                 # [frame, cx, cy, cz, sx, sy, sz] mm
    box_names: tuple
    travel: float                # m, each finger (the URDF's finger_left upper limit)
    pitch_radius: float          # m, the pinion (gap per motor rad = 2 r)
    open_rad: float              # motor rad when fully open (0 = closed; negative opens)
    default_max_force: float     # N squeeze (the arm node's default force limit)
    hard_max_force: float        # N squeeze (the most a request may set)
    motor_torque_max: float      # N m, the gripper motor
    g_kp: float                  # the motor's MIT gains (N m / rad, N m s / rad)
    g_kd: float
    length: float                # m, flange face to fingertips
    tcp: tuple                   # m in end_link: the grasp point (the WBC / teleop TCP)
    jaw_height_root: float       # m, the pad's extent along end_link z at its root / tip
    jaw_height_tip: float
    end_mass: float              # kg, end_link (the motor block, the housing, the rail)
    end_com: tuple               # m in end_link
    end_inertia: tuple           # kg m^2, ixx iyy izz about the COM (end_link axes)
    finger_mass: float
    finger_effort: float         # N, the URDF finger joint's effort limit
    finger_velocity: float       # m/s, each finger
    doc: str = ""

    @property
    def gap_per_rad(self) -> float:
        return 2 * self.pitch_radius

    @property
    def gap_max(self) -> float:
        """m: the gap at the fully open motor angle (<= 2 x travel)."""
        return -self.open_rad * self.gap_per_rad

    def public(self) -> dict:
        return {**asdict(self), "gap_max": self.gap_max, "gap_per_rad": self.gap_per_rad}


def _rebot() -> GripperType:
    from ..nodes.arm.geometry import REBOT_BOX_NAMES, REBOT_BOXES
    sel = [(b, n) for b, n in zip(REBOT_BOXES, REBOT_BOX_NAMES) if b[0] in ("end", "finger")]
    return GripperType(
        name=REBOT, boxes=tuple(tuple(b) for b, _ in sel), box_names=tuple(n for _, n in sel),
        travel=0.0285, pitch_radius=0.008, open_rad=-3.1, default_max_force=50.0, hard_max_force=120.0,
        motor_torque_max=7.0, g_kp=1.0, g_kd=0.05, length=0.1603, tcp=(-0.15, 0.0, 0.0),
        jaw_height_root=0.033, jaw_height_tip=0.008, end_mass=0.5, end_com=(-0.0738, 0.0, 0.0),
        end_inertia=(0.00037354, 0.00015830, 0.00045353), finger_mass=0.03, finger_effort=8.0, finger_velocity=0.08,
        doc="the reBot arm's gripper (rebot_ctl): 49.6 mm of gap at the calibrated open angle, 57 mm finger travel")


# anvil: Anvil's Customizable Gripper (docs.anvil.bot/products/customizable-gripper and .../technical-reference/
# controlling-the-customizable-gripper, read 2026-11-25). Stated there: 0-110 mm operating range, a linear direct
# mechanism, a DM-J4310-2EC motor, 0 rad fully closed (0 mm) to -2.858 rad (-163.8 deg) fully open (110 mm), 150 N
# rated / 350 N max gripping force, 0.72 kg (0.658 kg without the camera mount: docs.anvil.bot/products/openarm), and
# the arm's reach 480 mm without the gripper, 650 mm with it (so ~170 mm flange to fingertips).
# Derived here:
# - linear: 110 mm over 2.858 rad = 38.49 mm of gap per motor rad, i.e. an equivalent pinion radius of 19.25 mm, each
#   finger 55 mm of travel;
# - force (an INFERENCE): the DM-J4310-2EC gives ~3 N m rated, 7 N m peak; tau / r is 156 N / 364 N, Anvil's 150 / 350 N,
#   so Anvil's figure is the sum of both fingers' forces. The arm node's convention is the squeeze (each jaw's force,
#   tau / 2 r): its default 75 N and its hard cap 175 N are Anvil's rated / max;
# - gains: the reBot gripper's MIT gains x (19.25 / 8)^2, the same squeeze per mm of gap error;
# - geometry: NOT measured from Anvil's CAD (github.com/anvil-robotics/anvil-gripper-hw, not fetched): boxes derived
#   from the numbers above and the motor's size, ESTIMATES. Flange to fingertips 170 mm: the motor block (60 long,
#   70 x 70: the DM-J4310 is ~56 across), the guide (18 long, 160 wide: the fingers' outer faces at 110 mm open are
#   2 x (55 + 22) apart), each finger a carriage on the guide and a finger 75 long, 22 thick, 40 wide. Masses split
#   0.598 kg (the base) + 2 x 0.03 kg (the fingers) = 0.658 kg (without the camera mount).
ANVIL = GripperType(
    name="anvil",
    boxes=(("end", -140.0, 0.0, 0.0, 60.0, 70.0, 70.0),         # motor block (DM-J4310-2EC) behind the flange
           ("end", -101.0, 0.0, 0.0, 18.0, 160.0, 30.0),        # finger guide
           ("finger", -83.5, 15.0, 0.0, 17.0, 30.0, 46.0),      # carriage (on the guide)
           ("finger", -37.5, 11.0, 0.0, 75.0, 22.0, 40.0)),     # finger (inner face at y = 0)
    box_names=("gripper motor block", "gripper guide", "jaw root", "jaw"),
    travel=0.055, pitch_radius=0.110 / 2.858 / 2, open_rad=-2.858, default_max_force=75.0, hard_max_force=175.0,
    motor_torque_max=7.0, g_kp=5.8, g_kd=0.29, length=0.170, tcp=(-0.035, 0.0, 0.0),
    jaw_height_root=0.040, jaw_height_tip=0.040, end_mass=0.598, end_com=(-0.12, 0.0, 0.0),
    end_inertia=(5.6e-4, 4.2e-4, 4.2e-4), finger_mass=0.03, finger_effort=175.0, finger_velocity=0.2,
    doc="Anvil's Customizable Gripper (docs.anvil.bot): 0-110 mm, 150 N rated / 350 N max (both fingers), DM-J4310-2EC; "
        "boxes and inertias ESTIMATES from the published numbers (no CAD)")
assert abs(ANVIL.gap_max - 0.110) < 1e-9 and abs(2 * ANVIL.travel - ANVIL.gap_max) < 1e-9
assert abs(-ANVIL.boxes[0][1] + ANVIL.boxes[0][4] / 2 - 170.0) < 1e-9


def get(name: str | None) -> GripperType:
    if name in (None, REBOT):
        return _rebot()
    if name == ANVIL.name:
        return ANVIL
    raise ValueError(f"unknown gripper {name!r} (have rebot, anvil)")


def of_public(d: dict | None) -> GripperType:
    """A GripperType from ``public()`` (the arm node's environment), or the reBot's."""
    if not d:
        return _rebot()
    keys = {f for f in GripperType.__dataclass_fields__}
    return GripperType(**{k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
                          for k, v in d.items() if k in keys})
