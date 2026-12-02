"""quest_up / quest_down / quest_status (tools/quest_teleop/quest_ctl.py) against a fake SSH runner (the headset's
shell, scripted) and the fake headset's stream. No real SSH, no headset."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quest_teleop import quest_ctl  # noqa: E402
from quest_teleop.fake_headset import SCENARIOS, FakeHeadsetServer, play  # noqa: E402
from quest_teleop.quest_ctl import QuestCtl, Result, StreamInfo, probe_stream  # noqa: E402

FORBIDDEN = ("rm ", "reset", "--force", " -f ", "clean", "checkout", "stash", "push", "reboot", "kill")


class FakeQuest:
    """The headset's shell as seen through SSH: answers the commands quest_ctl sends, records them."""

    def __init__(self, *, reachable=True, behind=0, dirty=0, mode="off body-frozen", running=True,
                 pull_rc=0, run_rc=0, battery="87", xr=5):
        self.reachable, self.behind, self.dirty, self.mode = reachable, behind, dirty, mode
        self.running, self.pull_rc, self.run_rc, self.battery = running, pull_rc, run_rc, battery
        self.xr = xr
        self.ar = None                        # the robot AR URL in ~/.config/quest-env/robot-ar (None: no file)
        self.body = None                      # joints= in ~/.config/quest-env/body-tracking (None: no file)
        self.loaded = self.package = None     # sha256 of the running library / of the clone's package (None: unknown)
        self.commands: list[str] = []
        self.status = "SSH running: quest@100.72.77.83, 127.0.0.1 port 8022\nLAN: off\n"

    def __call__(self, cmd, timeout=60.0):
        self.commands.append(cmd)
        if not self.reachable:
            return Result(255, "", "ssh: connect to host 100.72.77.83 port 8022: Operation timed out")
        if cmd.startswith("echo quest-ok"):          # with the runtime's status (its LAN: line)
            return Result(0, "quest-ok\n" + self.status)
        if "rev-list" in cmd:
            return Result(0, f"behind={self.behind}\ndirty={' ' * 6}{self.dirty}\n")
        if 'quest" pull' in cmd:
            if self.pull_rc == 0:
                self.behind = 0
            return Result(self.pull_rc, "Updated.\n", "" if self.pull_rc == 0 else "Working tree has local changes")
        if 'quest" run' in cmd:
            if self.run_rc == 0:
                self.running = True
                self.mode = "live" if " -s" in cmd else "off"
                if "--scheme=body-frozen" in cmd:
                    self.mode += " body-frozen"
                self.ar = cmd.split("--ar=", 1)[1].split()[0] if "--ar=" in cmd else None
                self.body = cmd.split("--body=", 1)[1].split()[0] if "--body=" in cmd else None
                self.loaded = self.package
            return Result(self.run_rc, "", "" if self.run_rc == 0 else "No built telemetry package")
        if 'quest" stop' in cmd:
            self.running = False
            return Result(0, "stopped\n")
        if 'quest" status' in cmd:              # the real output shape (live check, 2026-11-21)
            return Result(0, json.dumps({"ok": True, "runtime_pid": 5939, "xr_pids": [11444] if self.running else [],
                                         **({"selected": f"/data/native/apps/{self.loaded}/libapp.so"}
                                            if self.loaded else {}),
                                         "last_load": {"pid": 11444, "state": "entry-returned"},
                                         "last_load_process_alive": self.running}) + "\n")
        if "sha256sum" in cmd:
            return Result(0, f"{self.package}  libapp.so\n") if self.package else Result(1, "", "No such file")
        if cmd.startswith("logcat"):
            return Result(0, f"11-21 18:50:44.031 11444 11475 I QuestRuntimeXR: OpenXR session state {self.xr}\n")
        if "body-tracking" in cmd:
            return Result(0, f"joints={self.body}\n") if self.body else Result(1, "")
        if "robot-ar" in cmd:
            return Result(0, f"url={self.ar}\n") if self.ar else Result(1, "")
        if "demo-mode" in cmd:
            return Result(0, self.mode + "\n")
        if "power_supply" in cmd:
            return Result(0, self.battery + "\n") if self.battery else Result(1, "")
        return Result(127, "", f"unexpected command: {cmd}")

    def ran(self, word):
        return [c for c in self.commands if word in c]


def ctl_for(fq, live=lambda fq: fq.running, scheme="body-frozen"):
    logs = []

    def probe(host, port, seconds):
        if live(fq):
            dev = {"battery_pct": int(fq.battery), "charging": False, "plugged": False, "temperature_c": 31.0} \
                if fq.battery else None
            return StreamInfo(True, 72, 72.0, "1700000000000000001", True, "FOCUSED",
                              "body-frozen" if fq.mode.endswith("body-frozen") else "standard", device=dev)
        return StreamInfo(False, error="ConnectionRefusedError")

    clock = [0.0]

    def sleep(dt):
        clock[0] += dt

    return QuestCtl(fq, "100.72.77.83", probe=probe, log=logs.append, sleep=sleep, clock=lambda: clock[0]), logs


def assert_safe(fq):
    for c in fq.commands:
        assert not any(w in c for w in FORBIDDEN), c


def test_up_unreachable_says_why_and_does_nothing_else():
    fq = FakeQuest(reachable=False)
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 2
    assert len(fq.commands) == 1 and "asleep" in logs[0] and "Operation timed out" in logs[0]
    assert ctl.down() == 2 and ctl.status() == 2


def test_up_already_running_and_up_to_date_does_not_restart():
    fq = FakeQuest()
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 0
    assert not fq.ran('quest" pull') and not fq.ran('quest" run')
    assert any("not restarting" in s for s in logs)
    assert any(s.startswith("stream: live, 72 Hz, session 1700000000000000001, focused") for s in logs)
    assert "battery: 87%, 31 C" in logs                    # from the stream's device block
    assert_safe(fq)


def test_up_body_tracking_restarts_only_when_the_setting_changes():
    fq = FakeQuest()
    ctl, logs = ctl_for(fq)
    assert ctl.up(body="core") == 0
    (cmd,) = fq.ran('quest" run')
    assert cmd.endswith("--body=core") and any("body off -> core" in s for s in logs)
    assert ctl.up(body="core") == 0 and len(fq.ran('quest" run')) == 1       # already so: no restart
    assert ctl.up() == 0
    assert "--body" not in fq.ran('quest" run')[-1] and fq.body is None      # off: the option is never sent
    assert any("body core -> off" in s for s in logs)
    assert_safe(fq)


def test_up_pulls_only_when_behind_then_restarts_to_load_it():
    fq = FakeQuest(behind=3)
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 0
    assert len(fq.ran('quest" pull')) == 1
    assert fq.ran('quest" run --no-viewer --scheme=body-frozen')
    assert any("(updated)" in s for s in logs)
    assert_safe(fq)


def test_up_dirty_tree_is_reported_not_pulled_or_forced():
    fq = FakeQuest(behind=2, dirty=1, running=False, mode="")
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 0
    assert not fq.ran('quest" pull')
    assert any("local change" in s and "not pulling" in s for s in logs)
    assert fq.ran('quest" run')                                 # still starts the current version
    assert_safe(fq)


def test_up_failed_pull_stops_there():
    fq = FakeQuest(behind=1, pull_rc=1)
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 3
    assert not fq.ran('quest" run') and any("quest pull failed" in s for s in logs)


@pytest.mark.parametrize("scheme,demo,want", [("body-frozen", False, "off body-frozen"), ("standard", False, "off"),
                                              ("body-frozen", True, "live body-frozen")])
def test_up_starts_headless_with_the_scheme_when_the_mode_differs(scheme, demo, want):
    fq = FakeQuest(mode="live")
    ctl, logs = ctl_for(fq)
    assert ctl.up(scheme, demo) == 0
    (cmd,) = fq.ran('quest" run')
    assert f"--no-viewer --scheme={scheme}" in cmd and (" -s" in cmd) == demo
    assert fq.mode == want
    assert_safe(fq)


def test_up_waits_for_the_stream_and_times_out_with_advice():
    fq = FakeQuest(running=False, mode="")
    calls = {"n": 0}

    def live(fq_):
        calls["n"] += 1
        return fq_.running and calls["n"] > 4                    # answers after a few probes

    ctl, logs = ctl_for(fq, live)
    assert ctl.up() == 0 and calls["n"] == 5
    fq2 = FakeQuest(running=False, mode="")
    fq2.xr = 1                                                 # what the live check met: session IDLE, not worn
    ctl2, logs2 = ctl_for(fq2, lambda fq_: False)
    assert ctl2.up(wait=3) == 5
    assert any("did not answer within 3 s" in s and "XR session: IDLE (headset not worn?)" in s for s in logs2)


def test_restart_forces_run():
    fq = FakeQuest()
    ctl, _ = ctl_for(fq)
    assert ctl.up(restart=True) == 0 and fq.ran('quest" run')


def test_down_and_status():
    fq = FakeQuest()
    ctl, logs = ctl_for(fq)
    assert ctl.status() == 0
    assert any(s.startswith('native: {"ok": true') for s in logs) and "mode file: off body-frozen" in logs
    assert "XR session: FOCUSED" in logs
    assert ctl.down() == 0 and fq.ran('quest" stop') and not fq.running
    logs.clear()
    fq.battery = ""
    assert ctl.status() == 0
    assert "XR session: not running" in logs
    assert "battery: unavailable while telemetry is stopped (the SSH shell cannot read it)" in logs
    assert any(s.startswith("stream: not answering") for s in logs)
    assert_safe(fq)


def test_commands_resolve_the_quest_env_root_like_profile_sh():
    fq = FakeQuest()
    ctl, _ = ctl_for(fq)
    ctl.status()
    cmd = fq.ran('quest" status')[0]
    assert cmd.startswith('R=$(cat "$HOME/.config/quest-env/root" 2>/dev/null || echo "$HOME/workspace/quest_env"); ')
    # the composed command is valid sh (parse only)
    assert subprocess.run(["sh", "-n", "-c", cmd]).returncode == 0
    ctl.up()
    (git,) = fq.ran("rev-list")
    assert subprocess.run(["sh", "-n", "-c", git]).returncode == 0


def test_probe_reads_the_fake_headset_stream():
    server = FakeHeadsetServer()
    stop = threading.Event()
    th = threading.Thread(target=play, args=(server, SCENARIOS["idle"]()), kwargs=dict(rate=72, loop=True, stop=stop),
                          daemon=True)
    th.start()
    try:
        info = probe_stream("127.0.0.1", server.port, 1.0)
    finally:
        stop.set()
        th.join(2)
        server.close()
    assert info.live and 55 < info.rate_hz < 90
    assert info.focused is True and info.xr_state == "FOCUSED" and info.scheme == "body-frozen"
    assert info.session_id
    dead = probe_stream("127.0.0.1", server.port, 0.2)
    assert not dead.live and dead.error


def test_ssh_runner_builds_a_batch_mode_command(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return subprocess.CompletedProcess(argv, 0, "quest-ok\n", "")

    monkeypatch.setattr(quest_ctl.subprocess, "run", fake_run)
    r = quest_ctl.SshRunner("quest", 5)("echo quest-ok")
    assert r.rc == 0 and seen["argv"][:7] == ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "quest"]


def test_up_with_ar_restarts_only_when_the_ar_url_changes():
    fq = FakeQuest()
    ctl, logs = ctl_for(fq)
    assert ctl.up(ar="http://100.65.75.106:8080") == 0
    assert fq.ran("--ar=http://100.65.75.106:8080") and fq.ar == "http://100.65.75.106:8080"
    assert any("AR off -> http://100.65.75.106:8080" in s for s in logs)
    n = len(fq.ran('quest" run'))
    assert ctl.up(ar="http://100.65.75.106:8080") == 0 and len(fq.ran('quest" run')) == n     # same URL: no restart
    assert ctl.up() == 0 and len(fq.ran('quest" run')) == n + 1 and fq.ar is None            # AR off: restart
    assert_safe(fq)


def test_ar_values_resolve_to_the_url_the_headset_opens():
    from quest_teleop.quest_ctl import resolve_ar
    local = lambda host: {"100.72.77.83": "100.65.75.106"}[host]     # noqa: E731
    assert resolve_ar("auto", "100.72.77.83", local) == "http://100.65.75.106:8080"
    assert resolve_ar(":8090", "100.72.77.83", local) == "http://100.65.75.106:8090"
    assert resolve_ar("erid:8080", "100.72.77.83", local) == "http://erid:8080"
    assert resolve_ar("http://botcore-desktop.local/", "100.72.77.83", local) == "http://botcore-desktop.local"


def test_local_address_toward_picks_the_route_without_sending():
    from quest_teleop.quest_ctl import local_address_toward
    assert local_address_toward("127.0.0.1") == "127.0.0.1"


def test_battery_comes_from_the_stream_never_from_ssh():
    """The SSH shell runs in an Android app sandbox (sysfs and the battery service denied): quest_ctl reads the
    battery only from the telemetry stream's device block, and says why when it cannot."""
    from quest_teleop.quest_ctl import QuestCtl
    on = StreamInfo(True, 72, 72.0, "s", True, "FOCUSED", "body-frozen",
                    device={"battery_pct": 54, "charging": True, "plugged": True, "temperature_c": 33.4})
    assert QuestCtl.battery(on) == "54%, charging, 33 C"
    old = StreamInfo(True, 72, 72.0, "s", True, "FOCUSED", "body-frozen")
    assert QuestCtl.battery(old).startswith("not reported")
    assert QuestCtl.battery(StreamInfo(False)).startswith("unavailable while telemetry is stopped")
    fq = FakeQuest()
    ctl, _ = ctl_for(fq)
    ctl.status()
    assert not fq.ran("power_supply") and not fq.ran("dumpsys")


def test_up_restarts_when_the_running_library_is_not_the_clones_package():
    """A branch checked out on the headset (or files copied) leaves the old library running: up reloads it."""
    fq = FakeQuest()
    fq.loaded, fq.package = "a" * 64, "b" * 64
    ctl, logs = ctl_for(fq)
    assert ctl.up() == 0
    assert fq.ran('quest" run') and any("not the clone's package" in s for s in logs)
    n = len(fq.ran('quest" run'))
    assert ctl.up() == 0 and len(fq.ran('quest" run')) == n      # now the same: not restarted again
    assert_safe(fq)


# -- the path to the headset: Tailscale, else its LAN address (recorded, then mDNS) ---------------------------

TS, LAN = "100.72.77.83", "192.168.8.196"
CONF = {"hostname": TS, "port": "8022", "user": "quest"}
LAN_STATUS = ("SSH running: quest@100.72.77.83, 192.168.8.196, 127.0.0.1 port 8022\n"
              "LAN: 192.168.8.196 port 8022, mDNS quest-1a2b3c4d._ssh._tcp\nWorkspace: /data/x\n")


def test_the_runtime_lan_line_parses():
    assert quest_ctl.parse_lan_status(LAN_STATUS) == (LAN, "quest-1a2b3c4d")
    assert quest_ctl.parse_lan_status("LAN: 10.0.0.7 port 8022, mDNS quest-a (2)._ssh._tcp") == ("10.0.0.7", "quest-a (2)")
    assert quest_ctl.parse_lan_status("LAN: 10.0.0.7 port 8022, mDNS pending") == ("10.0.0.7", None)
    for off in ("LAN: off", "LAN: on, no Wi-Fi IPv4 address", "SSH running: quest@100.1.2.3 port 8022", ""):
        assert quest_ctl.parse_lan_status(off) == (None, None)


def test_the_host_key_alias_is_the_entry_ssh_already_uses():
    assert quest_ctl.hostkey_alias(CONF) == "[100.72.77.83]:8022"
    assert quest_ctl.hostkey_alias({"hostname": "h", "port": "22"}) == "h"
    assert quest_ctl.hostkey_alias({**CONF, "hostkeyalias": "quest"}) == "quest"
    assert quest_ctl.hostkey_alias({**CONF, "hostkeyalias": "none"}) == "[100.72.77.83]:8022"


def route(tmp_path, up=(), mdns=(), cached=None, lan=True):
    cache = quest_ctl.LanCache("quest", tmp_path)
    if cached:
        cache.save(*cached)
    probes, browsed = [], []

    def connect(host, port, timeout):
        probes.append((host, port))
        assert timeout <= 1.0
        return host in up

    def look(name=None):
        browsed.append(name)
        return list(mdns)
    r = quest_ctl.select_route("quest", conf=CONF, cache=cache, connect=connect, mdns=look, lan=lan)
    return r, probes, browsed


def test_tailscale_first_and_nothing_else_when_it_answers(tmp_path):
    r, probes, browsed = route(tmp_path, up={TS, LAN}, cached=(LAN, "quest-1a2b3c4d"))
    assert (r.path, r.address, r.reachable) == ("tailscale", TS, True)
    assert probes == [(TS, 8022)] and browsed == [] and r.ssh_opts() == []
    assert r.describe() == "headset path: Tailscale 100.72.77.83:8022"


def test_the_recorded_lan_address_when_tailscale_does_not_answer(tmp_path):
    r, probes, browsed = route(tmp_path, up={LAN}, cached=(LAN, "quest-1a2b3c4d"))
    assert (r.path, r.address, r.via) == ("lan", LAN, "recorded") and browsed == []
    # user, key and port from the alias; the host key checked against the Tailscale address's own entry
    assert r.ssh_opts() == ["-o", f"HostName={LAN}", "-o", "HostKeyAlias=[100.72.77.83]:8022"]
    assert "LAN 192.168.8.196:8022 (recorded); not answering: tailscale 100.72.77.83" in r.describe()
    assert r.info()["tried"][0] == {"path": "tailscale", "address": TS, "via": "ssh config", "answered": False}


def test_mdns_when_the_recorded_address_fails_too(tmp_path):
    new = "192.168.8.201"                                         # DHCP gave the headset another address
    r, probes, browsed = route(tmp_path, up={new}, cached=(LAN, "quest-1a2b3c4d"),
                               mdns=[("quest-1a2b3c4d", new, 8022)])
    assert (r.path, r.address, r.via) == ("lan", new, "mDNS quest-1a2b3c4d")
    assert probes == [(TS, 8022), (LAN, 8022), (new, 8022)] and browsed == ["quest-1a2b3c4d"]
    r, _, browsed = route(tmp_path / "fresh", up={new}, mdns=[("quest-1a2b3c4d", new, 8022)])   # nothing recorded
    assert r.path == "lan" and browsed == [None]


def test_no_path_falls_back_to_the_hostname_unreachable(tmp_path):
    r, probes, _ = route(tmp_path, cached=(LAN, None), mdns=[("quest-x", "192.168.8.7", 8022)])
    assert (r.path, r.address, r.reachable) == ("tailscale", TS, False) and r.ssh_opts() == []
    assert len(probes) == 3 and "none answers" in r.describe()
    r, probes, browsed = route(tmp_path, cached=(LAN, None), lan=False)
    assert probes == [(TS, 8022)] and browsed == [] and not r.reachable


def test_the_lan_address_is_recorded_whenever_ssh_answers(tmp_path):
    fq = FakeQuest()
    ctl, logs = ctl_for(fq)
    ctl.lan_cache = cache = quest_ctl.LanCache("quest", tmp_path)
    assert ctl.status() == 0 and cache.load() == {}                  # LAN: off: nothing recorded
    fq.status = LAN_STATUS
    assert ctl.status() == 0
    assert {k: cache.load()[k] for k in ("address", "name")} == {"address": LAN, "name": "quest-1a2b3c4d"}
    assert logs.count("headset LAN address recorded: 192.168.8.196 (mDNS quest-1a2b3c4d)") == 1
    ctl.status()
    assert sum("recorded" in s for s in logs) == 1                   # unchanged: not rewritten, not logged


def test_the_update_check_is_bounded_on_the_headset():
    fq = FakeQuest()
    ctl, _ = ctl_for(fq)
    seen = []
    inner = ctl.run
    ctl.run = lambda cmd, timeout=60.0: seen.append((cmd, timeout)) or inner(cmd, timeout)
    ctl.repo_state()
    cmd, timeout = seen[0]
    assert f'echo "timeout {quest_ctl.FETCH_S}"' in cmd and '$T git -C "$R" fetch' in cmd and timeout <= 30


def test_ssh_runner_puts_the_route_options_before_the_host(monkeypatch):
    seen = {}
    monkeypatch.setattr(quest_ctl.subprocess, "run",
                        lambda argv, **kw: seen.setdefault("argv", argv) and subprocess.CompletedProcess(argv, 0, "", ""))
    quest_ctl.SshRunner("quest", 5, opts=["-o", "HostName=10.0.0.2"])("true")
    assert seen["argv"][6:] == ["-o", "HostName=10.0.0.2", "quest", "true"]


def dns_name(n):
    return b"".join(bytes([len(p)]) + p.encode() for p in n.split(".")) + b"\0"


def mdns_answer(instance="quest-1a2b3c4d", host="Android.local", addr=LAN, port=8022, with_a=True):
    """A responder's answer as Android's NSD sends it: PTR, then SRV and A (names compressed)."""
    import struct
    svc = dns_name("_ssh._tcp.local")
    hdr = struct.pack("!6H", 0, 0x8400, 0, 1, 0, 2 if with_a else 1)
    body = hdr
    off_svc = len(body) + 0
    ptr_rd = bytes([len(instance)]) + instance.encode() + b"\xc0" + bytes([off_svc])
    body += svc + struct.pack("!HHIH", 12, 1, 120, len(ptr_rd))
    off_inst = len(body)
    body += ptr_rd
    srv_rd = struct.pack("!HHH", 0, 0, port) + dns_name(host)
    body += b"\xc0" + bytes([off_inst]) + struct.pack("!HHIH", 33, 0x8001, 120, len(srv_rd))
    off_host = len(body) + 6
    body += srv_rd
    if with_a:
        import socket as s
        body += b"\xc0" + bytes([off_host]) + struct.pack("!HHIH", 1, 0x8001, 120, 4) + s.inet_aton(addr)
    return body


def test_mdns_answers_parse_with_compression():
    recs = quest_ctl.parse_mdns(mdns_answer())
    assert ("_ssh._tcp.local", 12, "quest-1a2b3c4d._ssh._tcp.local") in recs
    assert ("quest-1a2b3c4d._ssh._tcp.local", 33, (8022, "Android.local")) in recs
    assert ("Android.local", 1, LAN) in recs


def test_mdns_query_against_a_responder(monkeypatch):
    """The one-shot query over real sockets: a responder on loopback answers by unicast (legacy unicast; the
    group's socket is left out: real LAN traffic would reach it)."""
    import socket as s
    resp = s.socket(s.AF_INET, s.SOCK_DGRAM)
    resp.bind(("127.0.0.1", 0))
    monkeypatch.setattr(quest_ctl, "MDNS_GROUP", resp.getsockname())
    got = []

    def serve():
        q, peer = resp.recvfrom(9000)
        got.append(q)
        resp.sendto(mdns_answer(), peer)
        resp.sendto(mdns_answer("printer", "p.local", "192.168.8.50", 22), peer)
        resp.sendto(mdns_answer("quest-other", "o.local", with_a=False), peer)   # no A: the responder's address
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    try:
        found = quest_ctl.mdns_query(0.5, multicast=False)
    finally:
        th.join(2)
        resp.close()
    assert b"\x04_ssh\x04_tcp\x05local\x00\x00\x0c\x00\x01" in got[0]          # PTR _ssh._tcp.local IN
    assert ("quest-1a2b3c4d", LAN, 8022) in found and ("printer", "192.168.8.50", 22) in found
    assert ("quest-other", "127.0.0.1", 8022) in found
    monkeypatch.setattr(quest_ctl.shutil, "which", lambda name: None)
    monkeypatch.setattr(quest_ctl, "mdns_query", lambda seconds=1.0: found)
    assert quest_ctl.mdns_lookup("quest-1a2b3c4d") == [("quest-1a2b3c4d", LAN, 8022)]
    assert [f[0] for f in quest_ctl.mdns_lookup()] == ["quest-1a2b3c4d", "quest-other"]
    assert [f[0] for f in quest_ctl.mdns_lookup("quest-gone")] == ["quest-1a2b3c4d", "quest-other"]


def test_mdns_query_on_this_network_returns_quickly():
    """The real query (both sockets; whatever this network has): bounded, never raises."""
    t0 = time.monotonic()
    found = quest_ctl.mdns_query(0.3)
    assert time.monotonic() - t0 < 1.0 and all(len(f) == 3 for f in found)


def test_avahi_browse_output_parses(monkeypatch):
    out = ("+;eth0;IPv4;quest-1a2b3c4d;_ssh._tcp;local\n"
           "=;eth0;IPv4;quest-1a2b3c4d;_ssh._tcp;local;Android.local;192.168.8.196;8022;\"user=quest\"\n"
           "=;eth0;IPv6;quest-1a2b3c4d;_ssh._tcp;local;Android.local;fe80::1;8022;\n"
           "=;eth0;IPv4;quest-a\\032\\0402\\041;_ssh._tcp;local;b.local;192.168.8.9;8022;\n")
    monkeypatch.setattr(quest_ctl.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, out, ""))
    assert quest_ctl.avahi_browse() == [("quest-1a2b3c4d", LAN, 8022), ("quest-a (2)", "192.168.8.9", 8022)]


def test_the_stream_reader_moves_to_another_address():
    from quest_teleop.quest_stream import QuestReader
    a, b = FakeHeadsetServer(), FakeHeadsetServer()
    r = QuestReader("127.0.0.1", a.port, reconnect_s=0.05).start()
    try:
        deadline = time.monotonic() + 5
        while a.n_clients < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert a.n_clients == 1
        r.set_address("localhost", b.port)
        while b.n_clients < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert b.n_clients == 1 and r.address == ("localhost", b.port)
    finally:
        r.close()
        a.close()
        b.close()
