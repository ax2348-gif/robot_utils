"""Nodes that start at boot: persistent systemd user units for the boot nodes.

    python -m robot_utils.frontend.boot [--config nodes.yaml] [--dry-run]

Which nodes boot: ``boot: true`` (or ``boot: required``) in nodes.yaml is the default; the machine's
overlay ``~/.config/robot_utils/boot.yaml`` (written by the landing page: ``POST /api/nodes/<name>/boot``)
turns it on or off per node on top. The overlay holds only the nodes that differ from nodes.yaml.

Every other node runs as a transient unit the landing page starts (``systemd-run``; gone after a
reboot). A boot node instead gets a unit file ``~/.config/systemd/user/robot-node-<name>.service``,
enabled for ``default.target`` (the user's lingering session, so at boot) with ``Restart=on-failure``.
It has the same unit name, so the landing page's Start / Stop / logs work on it unchanged (the
manager starts a unit that has a file with ``systemctl start``). Stopping it from the page stops it
until the next boot. The unit runs the code of whoever wrote it: the writer's interpreter, working
directory and ``PYTHONPATH`` (manager.FORWARDED_ENV).

This command (``install.sh`` runs it):
- writes or updates the unit file of every boot node, and enables and starts it; a node already
  running as a transient unit is stopped first and comes back as the persistent unit (a few
  seconds' gap);
- disables and removes the unit files it wrote for this registry's nodes that no longer boot (only
  files carrying its marker line, never anything else in that folder), stopping them; a renamed
  node's old unit (``ik_teleop`` -> ``ik_wbc``) goes the same way. Units of nodes this registry does
  not know (another checkout's boot nodes: install.sh syncs the packaged registry on the bench) are
  kept and reported. The landing page does the same for one node at a time, but leaves a node it
  takes off boot running until someone stops it (a renamed node's old unit is stopped).
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import yaml

from ..collect.episodes import controller_name
from .config import ConfigError, NodeEntry, load_config
from .manager import FORWARDED_ENV, STOP_TIMEOUT_S, UNIT_PREFIX, unit_name

MARKER = "# written by robot_utils.frontend.boot (nodes.yaml boot: + ~/.config/robot_utils/boot.yaml); edits are overwritten"
OVERLAY_HEADER = """\
# Which nodes start at boot on this machine, on top of nodes.yaml's boot: (robot_utils.frontend.boot).
# Written by the landing page (each node's "starts at boot"); only nodes that differ from nodes.yaml.
# After a hand edit: python -m robot_utils.frontend.boot
"""


def _config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"))


def user_unit_dir() -> Path:
    return _config_home() / "systemd" / "user"


def overlay_path() -> Path:
    return _config_home() / "robot_utils" / "boot.yaml"


# -- the overlay -------------------------------------------------------------------------------

def load_overlay(path: Path | None = None) -> dict[str, bool]:
    """``{node: bool}`` from boot.yaml (``boot: {remote: true, ...}``); missing file = empty. A node named before the
    controllers' rename (``wbc``, ``ik_teleop``) reads as its new name; the new name's own entry wins."""
    p = path or overlay_path()
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{p}: {e}") from e
    if data is None:
        return {}
    raw = data.get("boot") if isinstance(data, dict) else []
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, bool) for k, v in raw.items()):
        raise ConfigError(f"{p}: expected 'boot:' mapping node names to true / false")
    out = {controller_name(k): v for k, v in raw.items() if controller_name(k) != k}
    out.update({k: v for k, v in raw.items() if controller_name(k) == k})
    return out


def save_overlay(overlay: dict[str, bool], path: Path | None = None) -> None:
    p = path or overlay_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump({"boot": dict(sorted(overlay.items()))}, default_flow_style=False) if overlay else "boot: {}\n"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(OVERLAY_HEADER + body, encoding="utf-8")
    os.replace(tmp, p)


def apply_overlay(nodes: list[NodeEntry], overlay: dict[str, bool]) -> list[NodeEntry]:
    """The registry with the overlay's boot choices; entries for unknown or unbootable nodes are ignored."""
    return [dataclasses.replace(n, boot=overlay[n.name]) if n.name in overlay and n.bootable else n for n in nodes]


def set_boot(nodes: list[NodeEntry], overlay: dict[str, bool], name: str, boot: bool) -> dict[str, bool]:
    """The overlay with ``name`` set to ``boot`` (dropped when that is nodes.yaml's default)."""
    default = next(n.boot for n in nodes if n.name == name)
    out = {k: v for k, v in overlay.items() if k != name}
    if boot != default:
        out[name] = boot
    return out


def missing_needs(nodes: list[NodeEntry]) -> dict[str, list[str]]:
    """Boot nodes whose ``needs:`` do not all start at boot: ``{node: [needs that don't]}``."""
    boots = {n.name for n in nodes if n.boot and n.bootable}
    return {n.name: [x for x in n.needs if x not in boots] for n in nodes
            if n.name in boots and any(x not in boots for x in n.needs)}


# -- unit files --------------------------------------------------------------------------------

def unit_text(node: NodeEntry, python: str, cwd: str, env: dict[str, str] | None = None) -> str:
    argv = " ".join(_quote(a) for a in node.start.argv(python, node.name))
    env = {k: os.environ[k] for k in FORWARDED_ENV if os.environ.get(k)} if env is None else env
    extra = "".join(f"Environment={_quote(f'{k}={v}')}\n" for k, v in sorted(env.items()))
    return f"""{MARKER}
[Unit]
Description=robot_utils node {node.name} (starts at boot)

[Service]
WorkingDirectory={cwd}
ExecStart={argv}
Environment=PYTHONUNBUFFERED=1
{extra}Restart=on-failure
RestartSec=5
TimeoutStopSec={STOP_TIMEOUT_S}
KillMode=mixed

[Install]
WantedBy=default.target
"""


def _quote(a: str) -> str:
    return '"' + a.replace("\\", "\\\\").replace('"', '\\"') + '"' if any(c in a for c in ' "\\') else a


def _show(run, unit: str) -> dict:
    out = run(["systemctl", "--user", "show", unit, "--no-pager", "-p", "Transient", "-p", "ActiveState",
               "-p", "LoadState"], capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def ours(f: Path) -> bool:
    return f.read_text(errors="replace").startswith(MARKER.split(" (")[0])


def sync(nodes: list[NodeEntry], *, unit_dir: Path | None = None, python: str = sys.executable,
         cwd: str | None = None, run: Callable = subprocess.run, dry_run: bool = False,
         only: set[str] | None = None, keep_running: bool = False, env: dict[str, str] | None = None) -> list[str]:
    """Bring the unit files in line with the boot nodes in ``nodes`` (the overlay already applied).
    ``only``: touch just these nodes' units. ``keep_running``: a node taken off boot keeps running (its unit
    stays loaded until stopped) instead of being stopped. Returns what it did (one line per action)."""
    udir = unit_dir or user_unit_dir()
    cwd = cwd or os.getcwd()
    did: list[str] = []
    only_units = None if only is None else {f"{UNIT_PREFIX}{n}.service" for n in only}
    known = {n.name for n in nodes}

    def node_of(unit: str) -> str:
        return unit[len(UNIT_PREFIX):-len(".service")]

    def scope(unit: str) -> bool:                # a renamed node's old unit goes with its new name
        return only_units is None or unit in only_units or f"{UNIT_PREFIX}{controller_name(node_of(unit))}.service" \
            in only_units
    want = {unit_name(n): n for n in nodes if n.boot and n.bootable and scope(unit_name(n))}
    changed: list[str] = []
    for unit, node in want.items():
        f, text = udir / unit, unit_text(node, python, cwd, env)
        if f.exists() and f.read_text() == text:
            continue
        did.append(f"write {f}")
        changed.append(unit)
        if not dry_run:
            udir.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(text)
            os.replace(tmp, f)
    stale, foreign = [], []
    for f in sorted(udir.glob("robot-node-*.service")):
        if f.name in want or not scope(f.name) or not ours(f):
            continue
        n = node_of(f.name)
        # only this registry's nodes (or a renamed one's old name): another registry's boot nodes (the bench's, when
        # install.sh syncs the packaged one) are not this sync's to remove
        (stale if n in known or controller_name(n) in known else foreign).append(f)
    for f in foreign:
        did.append(f"keep {f.name}: {node_of(f.name)} is not in this registry (another checkout's boot node?)")
    for f in stale:
        keep = keep_running and node_of(f.name) in known      # a renamed node's old unit: its module is gone, stop it
        did.append(f"disable and remove {f.name}" + (" (left running)" if keep else ""))
        if not dry_run:
            run(["systemctl", "--user", "disable", *([] if keep else ["--now"]), f.name],
                capture_output=True, text=True)
            f.unlink()
    if dry_run:
        return did + [f"enable and start {u}" for u in want]
    if changed or stale:
        run(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True)
    for unit in want:
        st = _show(run, unit)
        if st.get("Transient") == "yes" and st.get("ActiveState") in ("active", "activating"):
            # the landing page started it before it became a boot node: hand over to the unit file
            did.append(f"stop transient {unit}")
            run(["systemctl", "--user", "stop", unit], capture_output=True, text=True)
            run(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True)
        r = run(["systemctl", "--user", "enable", "--now", unit], capture_output=True, text=True)
        did.append(f"enable --now {unit}" + ("" if r.returncode == 0 else f": FAILED {r.stderr.strip()}"))
    return did


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_utils.frontend.boot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="node registry YAML (default: the packaged nodes.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="say what would change; change nothing")
    a = ap.parse_args(argv)
    try:
        nodes = apply_overlay(load_config(a.config), load_overlay())
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    did = sync(nodes, dry_run=a.dry_run)
    for line in did or ["nothing to do"]:
        print(line)
    for name, miss in missing_needs(nodes).items():
        print(f"warning: {name} starts at boot but needs {', '.join(miss)}, which don't")
    return 1 if any("FAILED" in line for line in did) else 0


if __name__ == "__main__":
    sys.exit(main())
