#!/usr/bin/env python3
"""Headset-side control for the Quest teleop: ``up``, ``down``, ``status`` (also as ``quest_up`` / ``quest_down`` /
``quest_status``). Mac or erid; stdlib only. Automates only the headset, not the teleop workflow.

    quest_up [--scheme body-frozen|standard] [--demo] [--ar [URL|:PORT]] [--body off|core|all] [--restart] [--wait 30]
    quest_down
    quest_status

The Quest runs an SSH server (the quest-dev-runtime APK); ``~/.ssh/config`` has ``Host quest`` (``--ssh-host``).
Commands go through quest_env's own script, ``sh "$QUEST_ENV_ROOT/quest" ...`` (what ``q`` does in an interactive
shell; profile.sh defines ``q`` only for interactive shells, so it is not used over SSH). The root comes from
``~/.config/quest-env/root`` as in profile.sh, else ``~/workspace/quest_env``.

``up``:
1. SSH reachability (``BatchMode``, short timeout): a clear message if the headset is asleep or offline.
2. ``git fetch`` then compare with the upstream; ``quest pull`` only if behind. ``pull`` fast-forwards only and
   refuses a dirty tree: a dirty tree is reported and left alone, never forced.
3. Telemetry, headless: ``quest run --no-viewer --scheme=<scheme>`` (``-s`` too with ``--demo``, which renders the
   headset's own kinematic demo; ``--ar=URL`` with ``--ar``: the robot AR view, quest_env ROBOT_AR.md; bare ``--ar``
   is this machine's sim stack at its address toward the headset; ``--body=core|all`` with ``--body``: Meta body
   tracking in each frame, quest_env BODY_TRACKING.md, runtime 1.7.0). The scheme works without ``-s``: the script
   writes ``off body-frozen`` to ``~/.config/quest-env/demo-mode`` and native reads the second word into
   ``operatorIntent_.bodyFrozen`` regardless of the demo. ``run`` restarts the XR process, so it is skipped when the stream already answers, the
   mode file, the AR URL (``~/.config/quest-env/robot-ar``) and the body setting (``body-tracking``) match and
   nothing was pulled (``--restart`` forces
   it).
4. Waits until port 9391 answers with ``teleop.quest_state.v1`` frames, then prints the status.

``down``: ``quest stop``. ``status``: ``quest status``, the mode file, the stream's liveness and the battery.

The path (``select_route``, before each command): the ssh alias's HostName (Tailscale) first, then the headset's LAN
address (the last one recorded, then mDNS: ``avahi-browse`` if installed, else a built-in query), each by a TCP
connect to port 8022 (``PROBE_S``). A LAN path runs ``ssh -o HostName=<address> -o HostKeyAlias=<alias> quest``:
user, key and port from the alias; the host key checked against the alias's own known_hosts entry (the config's
``HostKeyAlias``, else ``[HostName]:Port``), so no new trust is needed. The stream and the AR view follow the chosen
address. The LAN address is recorded (``LanCache``) whenever SSH answers, from the runtime's ``LAN:`` status line
(runtime 1.7.2 with its LAN listener on: quest_setup.py ``--lan``).
Nothing destructive is ever run on the headset (read-only queries, ``fetch``, ``pull --ff-only`` via the script,
``run``, ``stop``).
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

STREAM_PORT = 9391
SCHEMA = "teleop.quest_state.v1"
ROOT = 'R=$(cat "$HOME/.config/quest-env/root" 2>/dev/null || echo "$HOME/workspace/quest_env"); '
MODE_FILE = '"$HOME/.config/quest-env/demo-mode"'
AR_FILE = '"$HOME/.config/quest-env/robot-ar"'
BODY_FILE = '"$HOME/.config/quest-env/body-tracking"'
BODY_MODES = ("off", "core", "all")
XR_STATES = {"0": "UNKNOWN", "1": "IDLE (headset not worn?)", "2": "READY", "3": "SYNCHRONIZED", "4": "VISIBLE",
             "5": "FOCUSED", "6": "STOPPING", "7": "LOSS_PENDING", "8": "EXITING"}
SSH_PORT = 8022
PROBE_S = 1.0                   # a path's TCP connect to the SSH port
FETCH_S = 10                    # the headset's update check (``git fetch``), bounded on the headset
STATE_DIR = Path(".local/state/quest_teleop")   # under the home directory
TAILNET = ipaddress.ip_network("100.64.0.0/10")
STATUS = 'cat "$HOME/../status.txt" 2>/dev/null || true'   # the runtime's status (its files/), readable over SSH
UNREACHABLE = ("the headset does not answer SSH ({detail}). Is it asleep, off, or off the network, or is the "
               "quest-dev-runtime SSH server not running? Wake it (put it on / press power) and retry.")


@dataclass
class Result:
    rc: int
    out: str = ""
    err: str = ""


class SshRunner:
    """Runs one shell command on the headset: ``ssh -T -o BatchMode=yes -o ConnectTimeout=N [opts] <host> <command>``
    (``opts``: a route's, ``Route.ssh_opts``)."""

    def __init__(self, host: str = "quest", connect_timeout: int = 5, opts=()):
        self.host = host
        self.connect_timeout = connect_timeout
        self.opts = list(opts)

    def __call__(self, command: str, timeout: float = 60.0) -> Result:
        # -T: never a tty (with one, `quest run` would start its curses viewer and block)
        argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={self.connect_timeout}", *self.opts,
                self.host, command]
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return Result(124, "", f"timed out after {timeout:.0f} s")
        except FileNotFoundError:
            return Result(127, "", "ssh not found")
        return Result(p.returncode, p.stdout, p.stderr)


SIM_STACK_PORT = 8080   # python -m robot_utils.nodes.sim.stack's default


def local_address_toward(host: str) -> str:
    """This machine's address on the route to ``host`` (the Tailscale address when the headset is reached over
    Tailscale, the LAN address on a shared LAN): a UDP connect sends nothing, it only picks the route."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((host, 9))
        return s.getsockname()[0]


def resolve_ar(value: str, headset: str, local=local_address_toward) -> str:
    """``--ar`` value -> the URL the headset opens: ``auto`` (bare ``--ar``) or ``:PORT`` = this machine's sim stack
    at its address toward the headset; ``host[:port]`` gets ``http://``; a full URL is kept."""
    if "://" in value:
        return value.rstrip("/")
    if value == "auto" or value.startswith(":"):
        port = value[1:] if value.startswith(":") else str(SIM_STACK_PORT)
        return f"http://{local(headset)}:{port}"
    return f"http://{value}".rstrip("/")


def ssh_config(host: str) -> dict:
    """``ssh -G <host>`` (local only): each option's first value, lower-case keys; {} when ssh fails."""
    try:
        out = subprocess.run(["ssh", "-G", host], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    conf: dict = {}
    for line in out.splitlines():
        k, _, v = line.partition(" ")
        if k and v.strip():
            conf.setdefault(k.lower(), v.strip())
    return conf


def ssh_hostname(host: str) -> str:
    """The address ``ssh <host>`` connects to (``ssh -G``, local only), for the stream probe."""
    return ssh_config(host).get("hostname") or host


def hostkey_alias(conf: dict) -> Optional[str]:
    """The known_hosts name the alias's host key is recorded under: the config's ``HostKeyAlias``, else
    ``[HostName]:Port`` (``HostName`` on port 22), as ssh itself records it. A LAN path checks against it."""
    a = conf.get("hostkeyalias")
    if a and a != "none":
        return a
    h, port = conf.get("hostname"), conf.get("port", "22")
    if not h:
        return None
    return h if port == "22" else f"[{h}]:{port}"


def tcp_open(host: str, port: int, timeout: float = PROBE_S) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


# -- the headset's LAN address --------------------------------------------------------------------------

def parse_lan_status(text: str) -> tuple[Optional[str], Optional[str]]:
    """The runtime's ``LAN:`` status line (1.7.2) -> (Wi-Fi address, mDNS service name); (None, None) when LAN
    listening is off or the runtime predates it. ``LAN: 192.168.8.196 port 8022, mDNS quest-1a2b3c4d._ssh._tcp``"""
    for line in text.splitlines():
        m = re.match(r"\s*LAN: (\d+\.\d+\.\d+\.\d+) port \d+(?:, mDNS (.+)\._ssh\._tcp)?", line)
        if m:
            return m.group(1), m.group(2)
    return None, None


class LanCache:
    """The headset's last-known LAN address and mDNS name, per ssh alias (``STATE_DIR/lan-<alias>.json``): written
    whenever SSH answers with a ``LAN:`` line, read when the alias's HostName does not answer. ``STATE_DIR`` is under
    the home directory."""

    def __init__(self, alias: str = "quest", directory=None):
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", alias)
        self.path = (Path(directory).expanduser() if directory else Path.home() / STATE_DIR) / f"lan-{safe}.json"
        self.known: dict = {}          # the last load / save (no file read for /state)

    def load(self) -> dict:
        try:
            d = json.loads(self.path.read_text())
            self.known = d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            self.known = {}
        return self.known

    def save(self, address: str, name: Optional[str]) -> bool:
        """Record; True when it changed."""
        old = self.load()
        if old.get("address") == address and old.get("name") == name:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            d = {"address": address, "name": name, "recorded": time.time()}
            tmp.write_text(json.dumps(d) + "\n")
            os.replace(tmp, self.path)
        except OSError:
            return False
        self.known = d
        return True


MDNS_GROUP = ("224.0.0.251", 5353)
MDNS_SERVICE = "_ssh._tcp.local"


def _dns_name(name: str) -> bytes:
    return b"".join(bytes([len(l)]) + l for l in (x.encode() for x in name.rstrip(".").split("."))) + b"\0"


def _read_name(buf: bytes, off: int) -> tuple[str, int]:
    labels, end = [], None
    for _ in range(64):
        n = buf[off]
        if n == 0:
            off += 1
            break
        if n & 0xC0 == 0xC0:                       # a compression pointer
            if end is None:
                end = off + 2
            off = ((n & 0x3F) << 8) | buf[off + 1]
            continue
        labels.append(buf[off + 1:off + 1 + n].decode(errors="replace"))
        off += 1 + n
    return ".".join(labels), end if end is not None else off


def parse_mdns(buf: bytes) -> list[tuple[str, int, object]]:
    """A DNS message's resource records -> [(name, type, data)]: PTR (12) a name, SRV (33) (port, target), A (1) an
    address; other types are skipped."""
    out: list = []
    _, _, qd, an, ns, ar = struct.unpack("!6H", buf[:12])
    off = 12
    for _ in range(qd):
        _, off = _read_name(buf, off)
        off += 4
    for _ in range(an + ns + ar):
        name, off = _read_name(buf, off)
        rtype, _, _, rdlen = struct.unpack("!HHIH", buf[off:off + 10])
        off += 10
        rd = buf[off:off + rdlen]
        if rtype == 12:
            out.append((name, 12, _read_name(buf, off)[0]))
        elif rtype == 33 and rdlen >= 7:
            out.append((name, 33, (struct.unpack("!H", rd[4:6])[0], _read_name(buf, off + 6)[0])))
        elif rtype == 1 and rdlen == 4:
            out.append((name, 1, socket.inet_ntoa(rd)))
        off += rdlen
    return out


def _mdns_socket(multicast: bool) -> Optional[socket.socket]:
    """A query socket: ``multicast`` bound to port 5353 in the group (shared with avahi / mDNSResponder by
    SO_REUSEADDR / SO_REUSEPORT; None when that is refused), else an ephemeral port (answered by unicast)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
        if multicast:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            s.bind(("", MDNS_GROUP[1]))
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                         socket.inet_aton(MDNS_GROUP[0]) + socket.inet_aton("0.0.0.0"))
        return s
    except OSError:
        s.close()
        return None


def mdns_query(seconds: float = 1.0, multicast: bool = True) -> list[tuple[str, str, int]]:
    """``_ssh._tcp`` services on this LAN by a one-shot mDNS query -> [(instance, address, port)]. Asked twice: from an
    ephemeral port (RFC 6762 legacy unicast: the answer comes back by unicast) and, with ``multicast``, from port 5353
    in the group (the answer is multicast), so a responder that does only one of the two is heard. The address is the
    SRV target's A record, else the responder's own address."""
    import select
    q = struct.pack("!6H", 0, 0, 1, 0, 0, 0) + _dns_name(MDNS_SERVICE) + struct.pack("!HH", 12, 1)
    socks = [x for x in (_mdns_socket(False), _mdns_socket(True) if multicast else None) if x is not None]
    recs, src = [], {}
    try:
        for s in socks:
            try:
                s.sendto(q, MDNS_GROUP)
            except OSError:
                pass
        deadline = time.monotonic() + seconds
        while socks and (left := deadline - time.monotonic()) > 0:
            ready, _, _ = select.select(socks, [], [], left)
            for s in ready:
                try:
                    buf, peer = s.recvfrom(9000)
                    rr = parse_mdns(buf)
                except (OSError, struct.error, IndexError):
                    continue
                recs += rr
                for name, t, _ in rr:
                    if t == 33:
                        src[name] = peer[0]
    finally:
        for s in socks:
            s.close()
    a = {n.lower(): d for n, t, d in recs if t == 1}
    found = []
    for name, t, d in recs:
        if t == 33 and name.lower().endswith("." + MDNS_SERVICE):
            port, target = d
            f = (name[:-len(MDNS_SERVICE) - 1], a.get(target.lower(), src.get(name)), port)
            if f not in found:
                found.append(f)
    return found


def avahi_browse(seconds: float = 3.0) -> list[tuple[str, str, int]]:
    """``_ssh._tcp`` services from ``avahi-browse -rpt`` (resolved, IPv4) -> [(instance, address, port)]."""
    try:
        out = subprocess.run(["avahi-browse", "-rpt", "_ssh._tcp"], capture_output=True, text=True,
                             timeout=seconds).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in out.splitlines():
        f = line.split(";")
        if len(f) >= 9 and f[0] == "=" and f[2] == "IPv4" and f[8].isdigit():
            name = re.sub(r"\\(\d{3})", lambda m: chr(int(m.group(1))), f[3])
            found.append((name, f[7], int(f[8])))
    return found


def mdns_lookup(name: Optional[str] = None, seconds: float = 1.0) -> list[tuple[str, str, int]]:
    """The headset's ``_ssh._tcp`` services: named ``name`` (the recorded one) when given, else every ``quest-*``
    one (also when the recorded name is gone); ``avahi-browse`` when installed, else ``mdns_query``."""
    found = [f for f in (avahi_browse() if shutil.which("avahi-browse") else mdns_query(seconds)) if f[1]]
    named = [f for f in found if name and f[0] == name]
    return named or [f for f in found if f[0].startswith("quest-")]


# -- the path to the headset ----------------------------------------------------------------------------

@dataclass
class Route:
    """How the headset is reached: ``path`` tailscale (the alias's HostName in 100.64.0.0/10) | configured (another
    HostName) | lan; ``via``: where the address came from; ``tried``: [(path, address, via, answered)]."""
    path: str
    address: str
    port: int = SSH_PORT
    via: str = "ssh config"
    reachable: bool = True
    hostkey_alias: Optional[str] = None
    tried: list = field(default_factory=list)

    def ssh_opts(self) -> list[str]:
        if self.path != "lan":
            return []
        return ["-o", f"HostName={self.address}"] + (
            ["-o", f"HostKeyAlias={self.hostkey_alias}"] if self.hostkey_alias else [])

    def describe(self) -> str:
        name = {"tailscale": "Tailscale", "lan": "LAN", "configured": "the ssh config's HostName"}[self.path]
        failed = [f"{p} {a} ({v})" for p, a, v, ok in self.tried if not ok]
        if not self.reachable:
            return (f"headset path: none answers on port {self.port} (tried {', '.join(failed) or self.address}); "
                    f"using {self.address}")
        return (f"headset path: {name} {self.address}:{self.port}" + (f" ({self.via})" if self.path == "lan" else "")
                + (f"; not answering: {', '.join(failed)}" if failed else ""))

    def info(self) -> dict:
        return {"path": self.path, "address": self.address, "port": self.port, "via": self.via,
                "reachable": self.reachable, "hostkey_alias": self.hostkey_alias,
                "tried": [{"path": p, "address": a, "via": v, "answered": ok} for p, a, v, ok in self.tried]}


def select_route(alias: str = "quest", *, conf: Optional[dict] = None, cache: Optional[LanCache] = None,
                 connect: Callable[..., bool] = tcp_open, mdns: Callable[..., list] = mdns_lookup,
                 lan: bool = True) -> Route:
    """The path for this connect (module docstring): the alias's HostName, then the recorded LAN address, then
    mDNS, the first that accepts a TCP connect on the SSH port within ``PROBE_S``. None answering: the HostName,
    ``reachable`` False (ssh then reports why). ``lan`` False: the HostName only."""
    conf = ssh_config(alias) if conf is None else conf
    host = conf.get("hostname") or alias
    port = int(conf.get("port", SSH_PORT)) if str(conf.get("port", "")).isdigit() else SSH_PORT
    try:
        first = "tailscale" if ipaddress.ip_address(host) in TAILNET else "configured"
    except ValueError:
        first = "configured"
    tried = []
    ok = connect(host, port, PROBE_S)
    tried.append((first, host, "ssh config", ok))
    if ok or not lan:
        return Route(first, host, port, reachable=ok, tried=tried)
    alias_key = hostkey_alias(conf)
    cache = cache or LanCache(alias)
    known = cache.load()
    candidates = []
    if known.get("address") and known["address"] != host:
        candidates.append((known["address"], "recorded"))
    for addr, via in candidates + [(None, None)]:
        if addr is None:                         # mDNS only once the recorded address has failed
            for name, a, p in mdns(known.get("name")):
                if a != host and all(a != t[1] for t in tried) and p == port:
                    addr, via = a, f"mDNS {name}"
                    break
            if addr is None:
                break
        ok = connect(addr, port, PROBE_S)
        tried.append(("lan", addr, via, ok))
        if ok:
            return Route("lan", addr, port, via, True, alias_key, tried)
    return Route(first, host, port, reachable=False, tried=tried)


# -- the stream -----------------------------------------------------------------------------------

@dataclass
class StreamInfo:
    live: bool
    frames: int = 0
    rate_hz: float = 0.0
    session_id: Optional[str] = None
    focused: Optional[bool] = None
    xr_state: Optional[str] = None
    scheme: Optional[str] = None
    error: str = ""
    device: Optional[dict] = None     # the newest record's ``device`` block (battery), when the headset sends one

    def describe(self) -> str:
        if not self.live:
            return f"stream: not answering ({self.error or 'no frames'})"
        return (f"stream: live, {self.rate_hz:.0f} Hz, session {self.session_id}, "
                f"{'focused' if self.focused else 'NOT focused'} ({self.xr_state}), scheme {self.scheme}")


def probe_stream(host: str, port: int = STREAM_PORT, seconds: float = 1.0) -> StreamInfo:
    """Read the stream for ``seconds``: frame rate (our clock), session, focus, the intent's scheme."""
    try:
        sock = socket.create_connection((host, port), timeout=2)
    except OSError as e:
        return StreamInfo(False, error=f"{type(e).__name__}: {e}")
    n, first, last, t_first, t_last = 0, None, None, None, None
    deadline = time.monotonic() + seconds
    try:
        sock.settimeout(0.5)
        f = sock.makefile("rb")
        while time.monotonic() < deadline:
            try:
                line = f.readline()
            except OSError:
                break
            if not line:
                break
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if not isinstance(d, dict) or d.get("schema") != SCHEMA:
                continue
            t = time.monotonic()
            n += 1
            first = first or d
            t_first = t_first or t
            last, t_last = d, t
    finally:
        sock.close()
    if n == 0:
        return StreamInfo(False, error="connected, no frames")
    rate = (n - 1) / (t_last - t_first) if n > 1 and t_last > t_first else 0.0
    intent = last.get("control_intent") or {}
    dev = last.get("device")
    return StreamInfo(True, n, rate, last.get("session_id"), last.get("input_focused"), last.get("xr_session_state"),
                      intent.get("scheme"), device=dev if isinstance(dev, dict) else None)


# -- commands -------------------------------------------------------------------------------------

class QuestCtl:
    def __init__(self, run: Callable[..., Result], stream_host: str, *, port: int = STREAM_PORT,
                 probe: Callable[..., StreamInfo] = probe_stream, log: Callable[[str], None] = print,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 lan_cache: Optional[LanCache] = None):
        self.run, self.stream_host, self.port = run, stream_host, port
        self.probe, self.log, self.sleep, self.clock = probe, log, sleep, clock
        self.lan_cache = lan_cache
        self.lan: tuple = (None, None)       # the headset's LAN address and mDNS name, as its runtime reports them

    def q(self, args: str, timeout: float = 60.0) -> Result:
        return self.run(ROOT + f'sh "$R/quest" {args}', timeout)

    def reachable(self) -> bool:
        """SSH answers; also reads the runtime's status for its LAN address (recorded in ``lan_cache``)."""
        r = self.run(f"echo quest-ok; {STATUS}", 15)
        if r.rc == 0 and "quest-ok" in r.out:
            self.lan = parse_lan_status(r.out)
            if self.lan[0] and self.lan_cache is not None and self.lan_cache.save(*self.lan):
                self.log(f"headset LAN address recorded: {self.lan[0]}" + (f" (mDNS {self.lan[1]})" if self.lan[1]
                                                                            else ""))
            return True
        self.log(UNREACHABLE.format(detail=(r.err.strip().splitlines() or [f"exit {r.rc}"])[-1]))
        return False

    def repo_state(self) -> Optional[tuple[int, int]]:
        """(commits behind upstream, dirty files) after a fetch; None if it could not be determined. The fetch is
        bounded on the headset (``FETCH_S``; offline it fails fast or times out), and a failure only skips the
        update."""
        r = self.run(ROOT + f'T=$(command -v timeout >/dev/null && echo "timeout {FETCH_S}"); '
                     '$T git -C "$R" fetch --quiet && '
                     'echo "behind=$(git -C "$R" rev-list --count HEAD..@{u})" && '
                     'echo "dirty=$(git -C "$R" status --porcelain | wc -l)"', FETCH_S + 20)
        vals = {}
        for line in r.out.splitlines():
            k, _, v = line.strip().partition("=")
            if k in ("behind", "dirty") and v.strip().isdigit():
                vals[k] = int(v)
        if r.rc != 0 or len(vals) != 2:
            self.log(f"could not check for updates (exit {r.rc}): {(r.err.strip() or r.out.strip())[-200:]}")
            return None
        return vals["behind"], vals["dirty"]

    def package_stale(self) -> Optional[bool]:
        """Is the running telemetry library another build than the clone's package (a branch checked out or files
        updated without a pull)? From ``quest status`` (the runtime keeps each library under its sha256) and the
        package's sha256; None when either is unknown."""
        r = self.q("status", 30)
        try:
            sel = json.loads(r.out).get("selected") or ""
        except (ValueError, AttributeError):
            return None
        parts = sel.split("/")
        loaded = parts[-2] if len(parts) >= 2 and len(parts[-2]) == 64 else None
        p = self.run(ROOT + 'sha256sum "$R/packages/telemetry/libapp.so"', 30)
        pkg = p.out.split()[0] if p.rc == 0 and p.out.split() else None
        if not loaded or not pkg or len(pkg) != 64:
            return None
        return loaded != pkg

    def mode(self) -> str:
        r = self.run(f"cat {MODE_FILE} 2>/dev/null", 15)
        return " ".join(r.out.split()) if r.rc == 0 else ""

    def ar_url(self) -> Optional[str]:
        """The robot AR URL the running telemetry was launched with (``url=`` in the AR file), None without one."""
        r = self.run(f"cat {AR_FILE} 2>/dev/null", 15)
        for line in r.out.splitlines() if r.rc == 0 else []:
            if line.startswith("url="):
                return line[4:].strip()
        return None

    def body_mode(self) -> str:
        """The body tracking the running telemetry was launched with (``joints=`` in the body file): core / all, or
        off without the file (quest_env BODY_TRACKING.md)."""
        r = self.run(f"cat {BODY_FILE} 2>/dev/null", 15)
        for line in r.out.splitlines() if r.rc == 0 else []:
            if line.startswith("joints="):
                return line[7:].strip()
        return "off"

    def xr_state(self) -> str:
        """The telemetry process's last OpenXR session state, from ``quest status`` (its pid) and logcat (read-only).
        The stream only flows once the session runs (FOCUSED/VISIBLE): IDLE means the headset is not being worn."""
        r = self.q("status", 30)
        try:
            st = json.loads(r.out)
            pid = st["last_load"]["pid"]
            alive = st.get("last_load_process_alive")
        except (ValueError, KeyError, TypeError):
            return "unknown"
        if not alive:
            return "not running"
        r = self.run(f"logcat -d 2>/dev/null | grep ' {int(pid)} ' | grep 'OpenXR session state' | tail -1", 30)
        word = r.out.strip().split(" ")[-1] if r.rc == 0 and r.out.strip() else ""
        return XR_STATES.get(word, f"unknown ({word or 'no log line'})")

    @staticmethod
    def battery(info: Optional[StreamInfo]) -> str:
        """The headset battery from the telemetry stream's ``device`` block. Over SSH it cannot be read: the shell
        runs in an Android app sandbox (sysfs power_supply and the battery service are denied), so only the
        telemetry app (Android's battery broadcast) reports it, and only while telemetry runs."""
        d = info.device if info is not None else None
        if d and isinstance(d.get("battery_pct"), (int, float)):
            extra = ", charging" if d.get("charging") else (", plugged" if d.get("plugged") else "")
            t = d.get("temperature_c")
            return f"{int(d['battery_pct'])}%{extra}" + (f", {t:.0f} C" if isinstance(t, (int, float)) else "")
        if info is not None and info.live:
            return "not reported (the headset's telemetry predates the battery field: quest pull + restart)"
        return "unavailable while telemetry is stopped (the SSH shell cannot read it)"

    def wait_stream(self, wait: float) -> StreamInfo:
        deadline = self.clock() + wait
        info = self.probe(self.stream_host, self.port, 1.0)
        while not info.live and self.clock() < deadline:
            self.sleep(0.5)
            info = self.probe(self.stream_host, self.port, 1.0)
        return info

    def up(self, scheme: str = "body-frozen", demo: bool = False, restart: bool = False, wait: float = 30.0,
           ar: Optional[str] = None, body: str = "off") -> int:
        if not self.reachable():
            return 2
        pulled = False
        state = self.repo_state()
        if state is not None:
            behind, dirty = state
            if behind and dirty:
                self.log(f"headset clone is {behind} commit(s) behind but has {dirty} local change(s): not pulling "
                         "(quest pull refuses a dirty tree; resolve it on the headset). Using the current version.")
            elif behind:
                self.log(f"headset clone is {behind} commit(s) behind: quest pull")
                r = self.q("pull", 180)
                if r.rc != 0:
                    self.log(f"quest pull failed (exit {r.rc}): {(r.err.strip() or r.out.strip())[-300:]}")
                    return 3
                pulled = True
            else:
                self.log("headset clone is up to date" + (f" ({dirty} local change(s))" if dirty else ""))
        want = f"{'live' if demo else 'off'}{' body-frozen' if scheme == 'body-frozen' else ''}"
        body = body if body in BODY_MODES else "off"
        current, current_ar, current_body = self.mode(), self.ar_url(), self.body_mode()
        live = self.probe(self.stream_host, self.port, 1.0)
        stale = live.live and not pulled and not restart and self.package_stale()
        if live.live and current == want and current_ar == ar and current_body == body and not pulled and \
                not restart and not stale:
            self.log(f"telemetry already running ({want}{', AR ' + ar if ar else ''}); not restarting")
        else:
            why = ("--restart" if restart else "updated" if pulled else
                   "stream not answering" if not live.live else
                   "the running library is not the clone's package" if stale else
                   f"mode {current or 'unset'!r} -> {want!r}" if current != want else
                   f"AR {current_ar or 'off'} -> {ar or 'off'}" if current_ar != ar else
                   f"body {current_body} -> {body}")
            # --body only when wanted: a quest_env without body tracking rejects the option.
            args = f"run --no-viewer --scheme={scheme}" + (" -s" if demo else "") + (f" --ar={ar}" if ar else "") \
                + (f" --body={body}" if body != "off" else "")
            self.log(f"starting telemetry: quest {args} ({why})")
            r = self.q(args, 120)
            if r.rc == 2 and body != "off":
                # a quest_env without body tracking rejects --body: body tracking is optional (the chest / hips hint
                # sources and the elbow hint then just have no input), so run without it
                self.log("this quest_env has no body tracking (--body rejected): starting without it; the elbow "
                         "hint and the chest / hips hint sources get no input")
                args = args.replace(f" --body={body}", "")
                body = "off"
                r = self.q(args, 120)
            if r.rc != 0:
                self.log(f"quest run failed (exit {r.rc}): {(r.err.strip() or r.out.strip())[-300:]}"
                         + (" (--body needs quest_env with body tracking)" if body != "off" and r.rc == 2 else ""))
                return 4
        info = self.wait_stream(wait)
        if not info.live:
            self.log(f"port {self.port} on {self.stream_host} did not answer within {wait:.0f} s: {info.error}. "
                     f"XR session: {self.xr_state()}. The stream flows only while the XR session runs: put the "
                     "headset on (or `q focus` on the headset), then quest_status.")
            return 5
        self.log(info.describe())
        if info.scheme and info.scheme != scheme:
            self.log(f"warning: the stream reports scheme {info.scheme!r}, wanted {scheme!r}")
        self.log(f"battery: {self.battery(info)}")
        return 0

    def down(self) -> int:
        if not self.reachable():
            return 2
        r = self.q("stop", 60)
        self.log((r.out.strip() or r.err.strip() or "stopped") if r.rc == 0 else f"quest stop failed (exit {r.rc}): "
                 f"{(r.err.strip() or r.out.strip())[-300:]}")
        return 0 if r.rc == 0 else 4

    def status(self) -> int:
        if not self.reachable():
            return 2
        r = self.q("status", 30)
        self.log("native: " + (r.out.strip() or r.err.strip() or f"exit {r.rc}"))
        self.log(f"mode file: {self.mode() or 'unset'}")
        self.log(f"XR session: {self.xr_state()}")
        info = self.probe(self.stream_host, self.port, 1.0)
        self.log(info.describe())
        self.log(f"battery: {self.battery(info)}")
        return 0


def main(argv=None, prog: Optional[str] = None) -> int:
    prog = prog or Path(sys.argv[0]).name
    implied = {"quest_up": "up", "quest_down": "down", "quest_status": "status"}.get(prog)
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if implied is None:
        ap.add_argument("command", choices=("up", "down", "status"))
    ap.add_argument("--ssh-host", default="quest", help="ssh config host of the headset (default %(default)s)")
    ap.add_argument("--stream-host", default=None, help="stream address (default: the chosen path's address; "
                                                       "fixes the path to the ssh host's HostName)")
    ap.add_argument("--no-lan", action="store_true", help="only the ssh host's HostName (no LAN fallback)")
    ap.add_argument("--port", type=int, default=STREAM_PORT)
    ap.add_argument("--scheme", choices=("body-frozen", "standard"), default="body-frozen")
    ap.add_argument("--demo", action="store_true", help="also the headset's own kinematic demo (-s)")
    ap.add_argument("--ar", nargs="?", const="auto", metavar="URL|:PORT",
                    help="robot AR view of a robot frontend (plain http). Bare --ar: this machine's sim stack "
                    f"(port {SIM_STACK_PORT}) at its address toward the headset; :PORT another port; or a URL / host")
    ap.add_argument("--body", choices=BODY_MODES, default="off",
                    help="Meta body tracking in each frame (quest_env BODY_TRACKING.md; runtime 1.7.0): core joints, "
                         "all joints, or off (default)")
    ap.add_argument("--restart", action="store_true", help="restart telemetry even if it is already running")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds to wait for the stream")
    args = ap.parse_args(argv)
    command = implied or args.command
    route = select_route(args.ssh_host, lan=not args.no_lan and not args.stream_host)
    print(route.describe(), flush=True)
    stream_host = args.stream_host or route.address
    ctl = QuestCtl(SshRunner(args.ssh_host, opts=route.ssh_opts()), stream_host, port=args.port,
                   log=lambda s: print(s, flush=True), lan_cache=LanCache(args.ssh_host))
    if command == "up":
        ar = None
        if args.ar:
            try:
                ar = resolve_ar(args.ar, stream_host)
            except OSError as e:
                print(f"--ar: no route to the headset at {stream_host} ({e}); pass the URL", flush=True)
                return 2
            print(f"robot AR: {ar}", flush=True)
        return ctl.up(args.scheme, args.demo, args.restart, args.wait, ar, args.body)
    return ctl.down() if command == "down" else ctl.status()


if __name__ == "__main__":
    sys.exit(main())
