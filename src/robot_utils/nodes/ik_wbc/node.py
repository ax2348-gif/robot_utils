"""The ik_wbc node (docs/ik_wbc.md): the WBC's node framework (``WbcNode`` / ``ProcNode``, the control process,
the HTTP API: the client contract quest_teleop uses) with the split IK controller (control.py) plugged in through the
WBC's controller hook. Its own name, sockets, UDP port (9411), page, and IK settings: ``GET`` / ``POST /ik/settings``
(only while disabled), persisted in its data dir. Nothing IK-specific lives in ``nodes/wbc``."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from typing import Optional

import numpy as np

from ..common.lease import RequestError
from ..wbc.node import WbcNode
from ..wbc.proc_node import ProcNode
from .control import PRESETS, IkSettings

log = logging.getLogger("ik_wbc")

CONTROLLER = "robot_utils.nodes.ik_wbc.control:IkController"
NAME = "ik_wbc"
UDP_PORT = 9411                     # the WBC's is 9410
DATA_DIR = os.path.expanduser("~/.local/share/robot_utils/ik_wbc")
OLD_DATA_DIR = os.path.expanduser("~/.local/share/robot_utils/ik_teleop")     # before the rename (2026-12)
SETTINGS_FILE = "settings.json"
ELBOW_HINT = {"humanlike": "used: the operator's swivel hint turns the human-like elbow target (datagram swivel)",
              "anvil": "ignored: Anvil's rule leans to rest_q and has no operator elbow input"}


def settings_dict(s: IkSettings) -> dict:
    """The settings as the controller and the file take them (no notes)."""
    return asdict(s)


def adopt_old_dir(data_dir: Optional[str], old: str = OLD_DATA_DIR) -> None:
    """The node was ``ik_teleop``: its data dir moves to ``data_dir`` once (only when ``data_dir`` is missing)."""
    if data_dir and not os.path.exists(data_dir) and os.path.isdir(old):
        try:
            os.makedirs(os.path.dirname(data_dir) or ".", exist_ok=True)
            os.rename(old, data_dir)
            log.info("moved %s to %s", old, data_dir)
        except OSError as e:
            log.warning("%s: not moved to %s: %s", old, data_dir, e)


def load_settings(data_dir: Optional[str]) -> tuple[IkSettings, Optional[str]]:
    """(the persisted settings over the defaults, the load error or None). A missing file: the defaults; a bad one:
    the defaults and the error (the file is left as is until the next save)."""
    if not data_dir:
        return IkSettings(), None
    path = os.path.join(data_dir, SETTINGS_FILE)
    if not os.path.exists(path):
        return IkSettings(), None
    try:
        with open(path) as f:
            return IkSettings().updated(json.load(f) or {}), None
    except (OSError, ValueError, TypeError) as e:
        log.warning("%s: %s: the defaults instead", path, e)
        return IkSettings(), f"{path}: {e}"


def save_settings(data_dir: Optional[str], s: IkSettings) -> None:
    if not data_dir:
        return
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, SETTINGS_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(settings_dict(s), f, indent=1)
    os.replace(tmp, path)


class IkNodeMixin:
    """The IK teleop's part of either node class (``IkProcNode``, ``IkThreadNode``)."""

    def _ik_init(self, data_dir: Optional[str]) -> dict:
        if data_dir == DATA_DIR:
            adopt_old_dir(data_dir)
        self.data_dir = data_dir
        self.ik, self.ik_load_error = load_settings(data_dir)
        return settings_dict(self.ik)

    def _ik_busy(self) -> Optional[str]:
        if getattr(self, "_enabling", False) or self.state == "enabling":
            return "enabling"
        if self.enabled:
            return "enabled"
        return None

    def ik_settings_doc(self) -> dict:
        pub = self.ik.public()
        busy = self._ik_busy()
        return {"settings": settings_dict(self.ik), "defaults": settings_dict(IkSettings()), "notes": pub["notes"],
                "editable": busy is None, "why_not": None if busy is None else f"{busy}: disable first",
                "elbow_hint": ELBOW_HINT[self.ik.elbow_mode],
                "presets": {k: {kk: vv for kk, vv in v.items()} for k, v in PRESETS.items()},
                "arms": self._arm_info(),
                "file": os.path.join(self.data_dir, SETTINGS_FILE) if self.data_dir else None,
                "load_error": self.ik_load_error}

    def _arm_info(self) -> dict:
        """Per arm slot: its joints and (active arms) the joint limits (rad): the page's rest_q editor."""
        out = {}
        m = self.model
        dofs = self.slots.dofs if self.slots is not None else {}
        for e in (self.profile_ees or list(dofs)):
            d = {"dof": dofs.get(e), "active": m is not None and e in m.arm_q}
            if d["active"]:
                lo, hi = m.arm_limits(e)
                d["lo"], d["hi"] = [float(x) for x in lo], [float(x) for x in hi]
            out[e] = d
        return out

    def _check_rest_q(self, s: IkSettings) -> None:
        dofs = self.slots.dofs if self.slots is not None else {}
        for e, q in s.rest_q.items():
            if e not in dofs:
                raise ValueError(f"rest_q: no arm {e!r} (have {', '.join(dofs)})")
            if len(q) != dofs[e]:
                raise ValueError(f"rest_q {e}: {dofs[e]} joints, not {len(q)}")
            if self.model is not None and e in self.model.arm_q:      # Anvil: a rest pose outside the travel refused
                lo, hi = self.model.arm_limits(e)
                bad = [i + 1 for i, v in enumerate(q) if not lo[i] - 1e-9 <= v <= hi[i] + 1e-9]
                if bad:
                    raise ValueError(f"rest_q {e}: joint(s) {bad} outside the arm's travel "
                                     f"({np.round(lo, 3).tolist()} .. {np.round(hi, 3).tolist()} rad)")

    def set_ik_settings(self, changes: dict) -> dict:
        """New IK settings over the current ones: only while disabled (409); ValueError (422) when invalid; applied
        by the controller (the control process's), then saved."""
        changes = {k: v for k, v in dict(changes or {}).items() if k != "notes"}
        with self.lock:                                  # the enable takes this lock to begin: no race with it
            busy = self._ik_busy()
            if busy is not None:
                raise RequestError(409, f"the IK settings change only while disabled (ik_wbc is {busy})")
            new = self.ik.updated(changes)
            self._check_rest_q(new)
            self.set_ctl_settings(settings_dict(new))
            self.ik = new
        save_settings(self.data_dir, new)
        self.events.add("IK settings: " + ", ".join(f"{k}={v}" for k, v in changes.items()))
        return self.ik_settings_doc()

    def state_dict(self) -> dict:
        doc = super().state_dict()
        doc["controller"] = "ik_wbc"
        doc["ik"] = {"elbow_mode": self.ik.elbow_mode, "elbow_hint": ELBOW_HINT[self.ik.elbow_mode],
                     "settings": settings_dict(self.ik), "load_error": self.ik_load_error,
                     # the control process's numeric core: numba or numpy, and why (control.Core.info)
                     "core": doc.get("controller_info")}
        return doc


class IkProcNode(IkNodeMixin, ProcNode):
    """The node with its control loop in its own process (the WBC's ``ProcNode``, docs/wbc.md "Processes")."""

    def __init__(self, *, name: str = NAME, udp_port: int = UDP_PORT, data_dir: Optional[str] = DATA_DIR, **kw):
        settings = self._ik_init(data_dir)
        super().__init__(name=name, udp_port=udp_port, controller=CONTROLLER, ctl_settings=settings, **kw)


class IkThreadNode(IkNodeMixin, WbcNode):
    """The node with its control loop as a thread (the WBC's ``WbcNode``; tests, ``--control thread``)."""

    def __init__(self, model=None, *, name: str = NAME, udp_port: int = UDP_PORT,
                 data_dir: Optional[str] = DATA_DIR, **kw):
        settings = self._ik_init(data_dir)
        super().__init__(model, name=name, udp_port=udp_port, controller=CONTROLLER, ctl_settings=settings, **kw)
