"""Operator profiles: the wrist offset per hand the teleop applies (tools/quest_teleop/wrist.py; docs/quest_teleop_node.md,
"Operator profiles").

A profile is ``{name: {"left": [x, y, z], "right": [x, y, z], "source": str, "date": "YYYY-MM-DD"}}`` (metres, in the
controller's grip frame). Built in, always present and never overridden: ``default`` (``wrist.DEFAULT``, from
recorded body tracking) and ``none`` (zero: the grip origin, the behaviour before 2026-11-28, for comparison). The
others live in an admin file, ``~/.config/robot_utils/quest_operators.yaml`` (``$XDG_CONFIG_HOME``)::

    operators:
      alice: {left: [-0.040, 0.046, 0.020], right: [0.041, 0.045, 0.019], source: "pivot, live, residual 4.1 mm",
              date: "2026-11-28"}

Validated on every read (names ``[A-Za-z0-9_.-]``, 1-40 characters; offsets 3 finite numbers, ``|r|`` at most 0.15 m):
an invalid entry is left out and reported (``load`` returns it in ``errors``), never applied. The file is read when
the profiles are listed and at each teleop Start (an edit applies at the next Start), written only by ``save`` (a
calibration saved under a name; atomic replace). A missing file is no profiles, not an error, and is not created by
reading.
"""
from __future__ import annotations

import datetime
import os
import re
import threading
from pathlib import Path
from typing import Optional

import yaml

from .client import WR

BUILTIN = {
    "default": {"left": list(WR.DEFAULT["left"]), "right": list(WR.DEFAULT["right"]),
                "source": "built in: mean of two sessions' body-tracking medians (20261126-004212, 20261126-025455), "
                          "mirrored in x", "date": "2026-11-28", "builtin": True},
    "none": {"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0],
             "source": "built in: the grip origin (no wrist offset; the mapping before 2026-11-28)", "date": None,
             "builtin": True},
}
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
_lock = threading.Lock()


def path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / "robot_utils" / "quest_operators.yaml"


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(f"an operator name is 1-40 of A-Z a-z 0-9 _ . - (not {name!r})")
    return name


def _entry(name: str, v) -> dict:
    check_name(name)
    if name in BUILTIN:
        raise ValueError(f"{name!r} is built in")
    if not isinstance(v, dict):
        raise ValueError("a profile is {left: [x, y, z], right: [x, y, z], source, date}")
    off = WR.offsets(v)
    date = v.get("date")
    return {"left": [round(float(x), 6) for x in off["left"]], "right": [round(float(x), 6) for x in off["right"]],
            "source": str(v.get("source") or ""), "date": None if date is None else str(date), "builtin": False}


def load(file: Optional[Path] = None) -> tuple[dict, list]:
    """``(profiles, errors)``: the built-ins and the file's valid entries (name -> profile); ``errors`` lists what
    was left out and why (an unreadable file: one error, the built-ins only)."""
    file = Path(file) if file is not None else path()
    profiles = {k: dict(v) for k, v in BUILTIN.items()}
    errors: list = []
    try:
        text = file.read_text()
    except FileNotFoundError:
        return profiles, errors
    except OSError as e:
        return profiles, [f"{file}: {e}"]
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        return profiles, [f"{file}: not YAML: {e}"]
    ops = data.get("operators") if isinstance(data, dict) else None
    if ops is None:
        return profiles, errors if isinstance(data, dict) else [f"{file}: expected a mapping with 'operators'"]
    if not isinstance(ops, dict):
        return profiles, [f"{file}: 'operators' must be a mapping of name -> profile"]
    for name, v in ops.items():
        try:
            profiles[str(name)] = _entry(str(name), v)
        except ValueError as e:
            errors.append(f"{name}: {e}")
    return profiles, errors


def get(name: str, file: Optional[Path] = None) -> dict:
    """One profile (with ``name``); KeyError (with the reason) when unknown or invalid."""
    profiles, errors = load(file)
    if name not in profiles:
        why = next((e for e in errors if e.startswith(f"{name}:")), None)
        raise KeyError(why or f"no operator profile {name!r} (known: {', '.join(profiles)})")
    return {"name": name, **profiles[name]}


def offsets_of(profile: dict) -> dict:
    """``Config.wrist`` from a profile: ``{"left": (x, y, z), "right": (x, y, z)}``."""
    return {h: tuple(float(x) for x in profile[h]) for h in WR.HANDS}


def save(name: str, left, right, source: str = "", date: Optional[str] = None, file: Optional[Path] = None) -> dict:
    """Add or replace a profile in the admin file (validated; the built-in names refused; other entries kept as
    they are, invalid ones too). Returns the saved profile."""
    file = Path(file) if file is not None else path()
    entry = _entry(name, {"left": left, "right": right, "source": source,
                          "date": date or datetime.date.today().isoformat()})
    with _lock:
        data: dict = {}
        if file.exists():
            try:
                data = yaml.safe_load(file.read_text()) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"{file} is not YAML ({e}): fix or move it first") from None
            if not isinstance(data, dict) or not isinstance(data.get("operators", {}) or {}, dict):
                raise ValueError(f"{file}: expected a mapping with 'operators': fix or move it first")
        ops = dict(data.get("operators") or {})
        ops[name] = {k: entry[k] for k in ("left", "right", "source", "date")}
        data["operators"] = ops
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(file.name + ".tmp")
        tmp.write_text("# Quest teleop operator profiles: wrist offsets (m, the controller's grip frame); "
                       "docs/quest_teleop_node.md\n" + yaml.safe_dump(data, sort_keys=True, default_flow_style=None))
        os.replace(tmp, file)
    return {"name": name, **entry}


def summary(profile: dict) -> dict:
    """A profile for /state and events: name, offsets (m), source, date."""
    return {"name": profile.get("name"), "left": [round(float(x), 5) for x in profile["left"]],
            "right": [round(float(x), 5) for x in profile["right"]], "source": profile.get("source"),
            "date": profile.get("date"), "builtin": bool(profile.get("builtin"))}
