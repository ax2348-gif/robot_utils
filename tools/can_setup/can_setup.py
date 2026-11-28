#!/usr/bin/env python3
"""Stable names and automatic bring-up for the arms' USB-CAN adapters (CANable2, candleLight gs_usb): set up once,
safe to rerun.

On the robot's Pi, from the robot_utils checkout:

    sudo python3 tools/can_setup/can_setup.py --assign arm_l     # the one gs_usb adapter plugged in -> can_arm_l
    sudo python3 tools/can_setup/can_setup.py --assign arm_r --iface can1    # name the adapter by its interface
    python3 tools/can_setup/can_setup.py --check                 # reports only; changes nothing (no sudo)
    sudo python3 tools/can_setup/can_setup.py                    # repairs the installed files from the assignments

What it installs (each step checks first and writes only what differs):

1. ``/etc/udev/rules.d/76-robot-can.rules``: per adapter, by its USB serial, the name ``can_<role>`` (the rule file
   is the record of the assignments) and the start of ``can-up@<name>.service`` whenever it appears. Rule 76: after
   75-net-description.rules imports the USB properties, before 80-net-setup-link.rules (which only names an
   interface nothing has named).
2. ``/etc/systemd/system/can-up@.service``: brings the interface up as classic CAN (``BITRATE``, txqueuelen
   ``TXQUEUELEN``; bus-off restart after ``RESTART_MS`` where the adapter supports it, which gs_usb does not). Bound to the device: unplugging stops it, replugging starts it.
3. ``/etc/NetworkManager/conf.d/90-robot-can.conf``: NetworkManager leaves ``can_*`` alone (it does not manage CAN,
   this makes it explicit). Written only if NetworkManager is installed.
4. Reloads udev and systemd. A newly named adapter takes its name when it is next added: replug it once (or reboot).

Interface names: ``can_arm_l``, ``can_arm_r`` (15 characters at most). Standard library only; Linux.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

BITRATE = 1_000_000          # classic CAN (FD was refused by the adapter's bring-up, 2026-11-27)
RESTART_MS = 100             # automatic bus-off recovery where the adapter supports it (gs_usb / candleLight does
                             # not: "Device doesn't support restart from Bus Off"; its bus-off needs the interface
                             # taken down and up: systemctl restart can-up@<name>)
TXQUEUELEN = 1000
GS_USB = ("1d50", "606f")    # candleLight gs_usb (CANable2)
ROLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,10}$")    # can_<role> stays within IFNAMSIZ - 1 = 15

RULES = "etc/udev/rules.d/76-robot-can.rules"
UNIT = "etc/systemd/system/can-up@.service"
NM_CONF = "etc/NetworkManager/conf.d/90-robot-can.conf"
NM_DIR = "etc/NetworkManager"

HEADER = ("# Managed by robot_utils tools/can_setup/can_setup.py: one line per arm CAN adapter (matched by USB serial).\n"
          "# Edit with the tool (--assign / --unassign); the tool rewrites this file from these lines.\n")
# ACTION!="remove", not =="add": the rename makes the kernel send a "move" uevent, and systemd creates the device unit
# under the new name from that one; a rule matching only "add" leaves it without SYSTEMD_WANTS, so the bring-up never
# starts (seen on the Pi, 2026-11-27). On "move" udev skips NAME= by itself.
RULE = ('SUBSYSTEM=="net", ACTION!="remove", ENV{{ID_VENDOR_ID}}=="{vid}", ENV{{ID_MODEL_ID}}=="{pid}", '
        'ENV{{ID_SERIAL_SHORT}}=="{serial}", NAME="{name}", TAG+="systemd", ENV{{SYSTEMD_WANTS}}+="can-up@{name}.service"\n')
RULE_RE = re.compile(r'ENV\{ID_SERIAL_SHORT\}=="([^"]+)", NAME="([^"]+)"')

UNIT_TEXT = f"""# Managed by robot_utils tools/can_setup/can_setup.py
[Unit]
Description=CAN interface %i up (classic, {BITRATE} bit/s)
BindsTo=sys-subsystem-net-devices-%i.device
After=sys-subsystem-net-devices-%i.device

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=-/usr/sbin/ip link set %i down
ExecStart=/usr/sbin/ip link set %i type can bitrate {BITRATE}
ExecStart=-/usr/sbin/ip link set %i type can restart-ms {RESTART_MS}
ExecStart=/usr/sbin/ip link set %i txqueuelen {TXQUEUELEN}
ExecStart=/usr/sbin/ip link set %i up
ExecStop=-/usr/sbin/ip link set %i down
"""

NM_TEXT = ("# Managed by robot_utils tools/can_setup/can_setup.py: the arms' CAN adapters are brought up by can-up@.service\n"
           "[keyfile]\nunmanaged-devices=interface-name:can_*\n")


def iface_name(role: str) -> str:
    return f"can_{role}"


def parse_rules(text: str) -> dict:
    """{name: serial} from the managed rules file."""
    return {m.group(2): m.group(1) for m in RULE_RE.finditer(text)}


def render_rules(assign: dict) -> str:
    return HEADER + "".join(RULE.format(vid=GS_USB[0], pid=GS_USB[1], serial=s, name=n) for n, s in sorted(assign.items()))


def udev_props(iface: str, run=subprocess.run) -> dict:
    out = run(["udevadm", "info", "-q", "property", "-p", f"/sys/class/net/{iface}"],
              capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def gs_usb_ifaces(sysfs: Path, run=subprocess.run) -> list:
    """Interfaces whose udev properties say candleLight gs_usb."""
    found = []
    for p in sorted((sysfs / "class/net").glob("*")):
        try:
            pr = udev_props(p.name, run)
        except (subprocess.CalledProcessError, OSError):
            continue
        if (pr.get("ID_VENDOR_ID"), pr.get("ID_MODEL_ID")) == GS_USB:
            found.append(p.name)
    return found


class Setup:
    def __init__(self, root: Path = Path("/"), sysfs: Path = Path("/sys"), run=subprocess.run, out=print):
        self.root, self.sysfs, self.run, self.out = root, sysfs, run, out

    def path(self, rel: str) -> Path:
        return self.root / rel

    def assignments(self) -> dict:
        p = self.path(RULES)
        return parse_rules(p.read_text()) if p.exists() else {}

    def wanted(self, assign: dict) -> list:
        """[(path, text)] the installed files should hold."""
        files = [(self.path(RULES), render_rules(assign)), (self.path(UNIT), UNIT_TEXT)]
        if self.path(NM_DIR).is_dir():
            files.append((self.path(NM_CONF), NM_TEXT))
        return files

    def check(self) -> bool:
        assign, ok = self.assignments(), True
        if not assign:
            self.out("[ ] no adapter assigned yet (--assign <role>)")
            ok = False
        for name, serial in sorted(assign.items()):
            up = (self.sysfs / "class/net" / name).exists()
            self.out(f"[{'x' if up else ' '}] {name}: serial {serial}, {'present' if up else 'not present (unplugged, or not renamed yet: replug)'}")
        for p, text in self.wanted(assign):
            same = p.exists() and p.read_text() == text
            ok &= same
            self.out(f"[{'x' if same else ' '}] {p}{'' if same else (' differs' if p.exists() else ' missing')}")
        for name in sorted(assign):
            if (self.sysfs / "class/net" / name).exists():
                st = self.run(["ip", "-details", "link", "show", name], capture_output=True, text=True).stdout
                state = "UP" if ",UP" in st or "<UP" in st else "down"
                rate = re.search(r"bitrate (\d+)", st)
                svc = self.run(["systemctl", "is-active", f"can-up@{name}.service"], capture_output=True,
                               text=True).stdout.strip() or "?"
                self.out(f"    {name}: {state}, bitrate {rate.group(1) if rate else '?'}, can-up@{name}: {svc}")
                ok &= state == "UP" and svc == "active"
        return ok

    def apply(self, assign: dict) -> bool:
        changed = False
        for p, text in self.wanted(assign):
            if p.exists() and p.read_text() == text:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            self.out(f"wrote {p}")
            changed = True
        if changed and self.root == Path("/"):
            self.run(["udevadm", "control", "--reload"], check=True)
            self.run(["systemctl", "daemon-reload"], check=True)
            if self.path(NM_CONF).exists():
                self.run(["systemctl", "reload", "NetworkManager"], check=False)
        return changed

    def assign(self, role: str, iface: str | None) -> str:
        if not ROLE_RE.match(role):
            raise SystemExit(f"role {role!r}: lowercase letters, digits and _, at most 11 characters")
        if iface is None:
            cands = gs_usb_ifaces(self.sysfs, self.run)
            if len(cands) != 1:
                raise SystemExit(f"{len(cands)} gs_usb adapters present ({', '.join(cands) or 'none'}): "
                                 "plug in only this arm's adapter, or name it with --iface")
            iface = cands[0]
        pr = udev_props(iface, self.run)
        if (pr.get("ID_VENDOR_ID"), pr.get("ID_MODEL_ID")) != GS_USB:
            raise SystemExit(f"{iface} is not a gs_usb adapter ({pr.get('ID_VENDOR_ID')}:{pr.get('ID_MODEL_ID')})")
        serial = pr.get("ID_SERIAL_SHORT")
        if not serial:
            raise SystemExit(f"{iface}: no USB serial number; cannot tell adapters apart")
        name = iface_name(role)
        assign = {n: s for n, s in self.assignments().items() if s != serial}    # an adapter has one role
        assign[name] = serial
        self.apply(assign)
        self.out(f"{iface} (serial {serial}) -> {name}" + ("" if iface == name else ": replug it once to take the name"))
        return name


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="report only; change nothing")
    p.add_argument("--assign", metavar="ROLE", help="name an adapter can_ROLE (e.g. arm_l, arm_r)")
    p.add_argument("--iface", help="with --assign: the adapter's current interface (default: the only gs_usb one)")
    p.add_argument("--unassign", metavar="ROLE", help="forget can_ROLE's adapter")
    p.add_argument("--root", type=Path, default=Path("/"), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    s = Setup(a.root)
    if a.check:
        return 0 if s.check() else 1
    if a.root == Path("/") and os.geteuid() != 0:
        raise SystemExit("needs root to write the system files: rerun with sudo (or --check)")
    if a.assign:
        s.assign(a.assign, a.iface)
    elif a.unassign:
        assign = s.assignments()
        assign.pop(iface_name(a.unassign), None)
        s.apply(assign)
    else:
        s.apply(s.assignments())
    s.check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
