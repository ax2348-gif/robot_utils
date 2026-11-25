"""Arm types: what the arm node, the sim and the WBC need of an arm that is not the reBot (docs/plans/
bimanual_and_robot_swap.md, "the arm type seam").

``rebot`` (the default) keeps every existing path: rebot_ctl's hardware config, profiles, limits, motor models.
Another type is a YAML next to its URDFs (``robots/<package>/arm_type.yaml``, e.g. ``openarm_v2``): its DOF, MIT gains,
gravity scale, torque limits, the arm node's speed / acceleration caps; the gripper is the reBot's (its constants and
gains). The joint limits come from the arm's URDF.

The arm node runs one arm per process: its ``__main__`` puts the arm's type in the environment (``ENV``, JSON) before
importing the rest, so arm/config.py (``N``, the profile, the limits) and its spawned control process see it. The sim
and the WBC serve several arms in one process: they ask ``load(name)`` per arm.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib import resources
from typing import Optional

import yaml

REBOT = "rebot"
ENV = "ROBOT_ARM_TYPE"
TYPES = {"openarm_v2": "openarm/arm_type.yaml"}


@dataclass(frozen=True)
class ArmType:
    name: str
    dof: int
    kp: tuple
    kd: tuple
    tau_scale: tuple
    torque_max: tuple
    gripper_torque_max: float
    joint_vel: tuple
    joint_acc: tuple
    g_kp: float = 1.0           # the gripper's MIT gains (the reBot soft profile's, filled by load)
    g_kd: float = 0.05
    urdf: Optional[str] = None  # the arm's URDF file (set per arm: left / right)
    # a redundant arm's human-like geometry (wbc/humanlike.py): its shoulder / elbow / wrist points (indices into
    # the arm's joints: the joint origins), the joints a comfort term centres, the link capsules of the arm-proximity
    # term (upper arm and forearm only)
    geometry: Optional[dict] = None
    jam_bands: tuple = ()       # the arm node's jam detection bands (N m per joint)

    def public(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=None)
def _raw(name: str) -> dict:
    if name not in TYPES:
        raise ValueError(f"unknown arm type {name!r} (have {REBOT}, {', '.join(TYPES)})")
    return yaml.safe_load(resources.files(__package__).joinpath(TYPES[name]).read_text())


def load(name: str, urdf: Optional[str] = None) -> Optional[ArmType]:
    """The arm type ``name`` (None for the reBot: its own rebot_ctl paths)."""
    if name in (None, REBOT):
        return None
    r = _raw(name)
    # the gripper's gains from the YAML (never by importing arm/config.py here: the arm node loads its type before
    # that import, which fixes N for the process and its spawned control process)
    g_kp, g_kd = float(r.get("gripper_kp", 1.0)), float(r.get("gripper_kd", 0.05))
    t = tuple
    return ArmType(name=r["name"], dof=int(r["dof"]), kp=t(r["kp"]), kd=t(r["kd"]), tau_scale=t(r["tau_scale"]),
                   torque_max=t(r["torque_max"]), gripper_torque_max=float(r["gripper_torque_max"]),
                   joint_vel=t(r["joint_vel"]), joint_acc=t(r["joint_acc"]), g_kp=g_kp, g_kd=g_kd, urdf=urdf,
                   geometry=r.get("geometry"), jam_bands=t(r["jam_bands"]))


def current() -> Optional[dict]:
    """This process's arm type (the arm node's, from ``ENV``), or None (the reBot)."""
    s = os.environ.get(ENV)
    return json.loads(s) if s else None


def joint_limits(urdf: str, joints) -> dict:
    """{joint: (lower, upper)} from a URDF (the arm's joints, unprefixed)."""
    import xml.etree.ElementTree as ET
    r = ET.parse(urdf).getroot()
    out = {}
    for n in joints:
        lim = r.find(f"joint[@name='{n}']/limit")
        out[n] = (float(lim.get("lower")), float(lim.get("upper")))
    return out
