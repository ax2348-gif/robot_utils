"""Boot nodes (nodes.yaml boot: + the boot.yaml overlay): config rules, unit files, sync, the API, and the manager starting them."""
import asyncio
import subprocess

import pytest

from robot_utils.frontend.boot import MARKER, sync, unit_text
from robot_utils.frontend.config import ConfigError, load_config, parse_config
from robot_utils.frontend.manager import SystemdRunner


def nodes(*entries):
    return parse_config({"nodes": list(entries)})


def test_config_boot_needs_start_and_enabled():
    n = nodes({"name": "power", "boot": True, "start": {"module": "robot_utils.nodes.power"}})[0]
    assert n.boot and n.as_dict()["boot"] is True
    assert nodes({"name": "x", "start": {"module": "m"}})[0].boot is False
    with pytest.raises(ConfigError, match="needs a 'start'"):
        nodes({"name": "x", "boot": True})
    with pytest.raises(ConfigError, match="needs a 'start'"):
        nodes({"name": "x", "boot": True, "enabled": False, "start": {"module": "m"}})
    with pytest.raises(ConfigError, match="true, false or required"):
        nodes({"name": "x", "boot": "yes", "start": {"module": "m"}})


def test_packaged_registry_boots_the_power_node_only():
    boot = [n.name for n in load_config() if n.boot]
    assert boot == ["power"]


def test_unit_text():
    n = nodes({"name": "power", "boot": True, "start": {"module": "robot_utils.nodes.power", "args": ["--bus", "1"]}})[0]
    t = unit_text(n, "/r/.venv/bin/python", "/r")
    assert t.startswith(MARKER)
    assert "ExecStart=/r/.venv/bin/python -m robot_utils.nodes.power --name power --bus 1" in t
    assert "WorkingDirectory=/r" in t and "Restart=on-failure" in t and "WantedBy=default.target" in t


class FakeSystemctl:
    def __init__(self, transient_active=()):
        self.calls, self.transient_active = [], set(transient_active)

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        out = ""
        if argv[:3] == ["systemctl", "--user", "show"]:
            unit = argv[3]
            out = "Transient=yes\nActiveState=active\n" if unit in self.transient_active else "Transient=no\nActiveState=inactive\n"
        if argv[:3] == ["systemctl", "--user", "stop"]:
            self.transient_active.discard(argv[3])
        return subprocess.CompletedProcess(argv, 0, out, "")


def test_sync_writes_enables_hands_over_and_removes(tmp_path):
    reg = nodes({"name": "power", "boot": True, "start": {"module": "robot_utils.nodes.power"}},
                {"name": "swerve", "start": {"module": "robot_utils.nodes.swerve"}})
    (tmp_path / "robot-node-swerve.service").write_text(MARKER + "\n[Unit]\n")    # ours, no longer boot
    (tmp_path / "robot-node-old.service").write_text(MARKER + "\n[Unit]\n")       # ours, not in this registry
    (tmp_path / "robot-node-hand.service").write_text("[Unit]\n# someone's own unit\n")
    run = FakeSystemctl(transient_active={"robot-node-power.service"})
    did = sync(reg, unit_dir=tmp_path, python="/py", cwd="/r", run=run)
    assert (tmp_path / "robot-node-power.service").read_text() == unit_text(reg[0], "/py", "/r")
    assert not (tmp_path / "robot-node-swerve.service").exists()
    assert (tmp_path / "robot-node-old.service").exists()                         # another registry's: kept
    assert any(d.startswith("keep robot-node-old.service") for d in did)
    assert (tmp_path / "robot-node-hand.service").exists()                        # never touches others
    flat = [" ".join(c) for c in run.calls]
    assert "systemctl --user stop robot-node-power.service" in flat               # transient handed over
    assert flat.index("systemctl --user stop robot-node-power.service") < flat.index("systemctl --user enable --now robot-node-power.service")
    assert "systemctl --user disable --now robot-node-swerve.service" in flat
    assert any("enable --now robot-node-power.service" in d for d in did)
    # a second run changes nothing on disk
    run2 = FakeSystemctl()
    did2 = sync(reg, unit_dir=tmp_path, python="/py", cwd="/r", run=run2)
    assert not any(d.startswith("write") for d in did2)
    assert ["systemctl", "--user", "daemon-reload"] not in run2.calls


def test_sync_dry_run_changes_nothing(tmp_path):
    reg = nodes({"name": "power", "boot": True, "start": {"module": "m"}})
    run = FakeSystemctl()
    did = sync(reg, unit_dir=tmp_path, python="/py", cwd="/r", run=run, dry_run=True)
    assert did and not list(tmp_path.iterdir()) and run.calls == []


def test_manager_starts_a_unit_file_with_systemctl():
    calls = []

    def fake(persistent):
        async def run(*argv, timeout=None):
            calls.append(list(argv))
            if argv[:3] == ("systemctl", "--user", "show") and "Transient" in argv:
                return 0, ("LoadState=loaded\nTransient=no\nFragmentPath=/u/robot-node-power.service\n" if persistent
                           else "LoadState=not-found\nTransient=no\nFragmentPath=\n"), ""
            if argv[:3] == ("systemctl", "--user", "show"):
                return 0, "LoadState=loaded\nActiveState=active\nMainPID=42\n", ""
            return 0, "", ""
        return run

    node = nodes({"name": "power", "boot": True, "start": {"module": "robot_utils.nodes.power"}})[0]
    asyncio.run(SystemdRunner(run=fake(True)).start(node, ["py", "-m", "x"], "/r"))
    assert ["systemctl", "--user", "start", "robot-node-power.service"] in calls
    assert not any(c[0] == "systemd-run" for c in calls)
    calls.clear()
    asyncio.run(SystemdRunner(run=fake(False)).start(node, ["py", "-m", "x"], "/r"))
    assert any(c[0] == "systemd-run" for c in calls)


# -- boot: required, needs:, the machine's boot.yaml overlay ------------------------------------

from functools import partial                                                     # noqa: E402

import httpx                                                                      # noqa: E402
from fastapi.testclient import TestClient                                         # noqa: E402

from robot_utils.frontend import boot as bootmod                                  # noqa: E402
from robot_utils.frontend.app import create_app                                   # noqa: E402
from robot_utils.frontend.manager import NodeManager                              # noqa: E402

REG = [{"name": "power", "boot": "required", "start": {"module": "robot_utils.nodes.power"}},
       {"name": "swerve", "start": {"module": "robot_utils.nodes.swerve"}},
       {"name": "estimator", "start": {"module": "robot_utils.nodes.estimator"}},
       {"name": "remote", "needs": ["swerve", "estimator"], "start": {"module": "robot_utils.nodes.remote"}},
       {"name": "far", "host": "pi2", "port": 9000}]


@pytest.fixture
def xdg(tmp_path, monkeypatch):
    """A temp XDG_CONFIG_HOME: boot.yaml and the unit folder land there, never in the real ~/.config."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path


def test_config_required_and_needs():
    reg = nodes(*REG)
    power, remote = reg[0], reg[3]
    assert power.boot and power.boot_required and not reg[1].boot_required
    assert remote.needs == ("swerve", "estimator") and remote.as_dict()["needs"] == ["swerve", "estimator"]
    assert not reg[4].bootable and power.bootable
    with pytest.raises(ConfigError, match="not in the registry"):
        nodes({"name": "a", "needs": ["ghost"]})
    with pytest.raises(ConfigError, match="itself"):
        nodes({"name": "a", "needs": ["a"]})
    with pytest.raises(ConfigError, match="list of node names"):
        nodes({"name": "a", "needs": "b"})
    with pytest.raises(ConfigError, match="true, false or required"):
        nodes({"name": "a", "boot": "always", "start": {"module": "m"}})


def test_packaged_power_is_required():
    assert [n.name for n in load_config() if n.boot_required] == ["power"]


def test_overlay_paths_follow_xdg(xdg):
    assert bootmod.overlay_path() == xdg / "robot_utils" / "boot.yaml"
    assert bootmod.user_unit_dir() == xdg / "systemd" / "user"


def test_overlay_roundtrip_and_apply(xdg):
    reg = nodes(*REG)
    assert bootmod.load_overlay() == {}                                           # no file yet
    ov = bootmod.set_boot(reg, {}, "remote", True)
    ov = bootmod.set_boot(reg, ov, "power", False)
    assert ov == {"remote": True, "power": False}
    bootmod.save_overlay(ov)
    text = bootmod.overlay_path().read_text()
    assert text.startswith("# Which nodes start at boot") and bootmod.load_overlay() == ov
    eff = {n.name: n.boot for n in bootmod.apply_overlay(reg, bootmod.load_overlay())}
    assert eff == {"power": False, "swerve": False, "estimator": False, "remote": True, "far": False}
    # back to the nodes.yaml default: the entry goes
    assert bootmod.set_boot(reg, ov, "remote", False) == {"power": False}
    # unknown / unbootable names are ignored
    assert [n.boot for n in bootmod.apply_overlay(reg, {"far": True, "ghost": True})] == [True, False, False, False, False]


def test_overlay_names_from_before_the_rename(xdg):
    """boot.yaml written before the controllers' rename: wbc / ik_teleop read as qp_wbc / ik_wbc."""
    p = bootmod.overlay_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("boot: {ik_teleop: true, wbc: false, remote: true}\n")
    assert bootmod.load_overlay() == {"ik_wbc": True, "qp_wbc": False, "remote": True}
    p.write_text("boot: {ik_teleop: true, ik_wbc: false}\n")
    assert bootmod.load_overlay() == {"ik_wbc": False}                    # the new name's own entry wins


def test_overlay_errors(xdg):
    p = bootmod.overlay_path()
    p.parent.mkdir(parents=True)
    p.write_text("boot: {remote: yes please}\n")
    with pytest.raises(ConfigError, match="true / false"):
        bootmod.load_overlay()
    p.write_text("boot: [remote]\n")
    with pytest.raises(ConfigError):
        bootmod.load_overlay()
    p.write_text("# empty\n")
    assert bootmod.load_overlay() == {}


def test_missing_needs():
    reg = nodes(*REG)
    on = bootmod.apply_overlay(reg, {"remote": True, "swerve": True})
    assert bootmod.missing_needs(on) == {"remote": ["estimator"]}
    assert bootmod.missing_needs(bootmod.apply_overlay(reg, {"remote": True, "swerve": True, "estimator": True})) == {}
    assert bootmod.missing_needs(reg) == {}                                       # remote not booting: no warning


def test_unit_carries_forwarded_env():
    n = nodes({"name": "remote", "start": {"module": "robot_utils.nodes.remote"}})[0]
    t = unit_text(n, "/py", "/r", {"PYTHONPATH": "/bench/src:/bench/x"})
    assert "Environment=PYTHONPATH=/bench/src:/bench/x\n" in t
    assert "PYTHONPATH" not in unit_text(n, "/py", "/r", {})


def test_sync_only_one_node_and_keep_running(tmp_path):
    reg = bootmod.apply_overlay(nodes(*REG), {"remote": True})
    (tmp_path / "robot-node-swerve.service").write_text(MARKER + "\n")            # ours, out of scope: kept
    run = FakeSystemctl()
    did = sync(reg, unit_dir=tmp_path, python="/py", cwd="/r", run=run, only={"remote"}, env={})
    assert (tmp_path / "robot-node-remote.service").exists()
    assert not (tmp_path / "robot-node-power.service").exists()                   # not in scope
    assert (tmp_path / "robot-node-swerve.service").exists()
    assert did[-1] == "enable --now robot-node-remote.service"
    # taken off boot: disabled and removed, but not stopped
    reg2 = bootmod.apply_overlay(nodes(*REG), {})
    run2 = FakeSystemctl()
    did2 = sync(reg2, unit_dir=tmp_path, python="/py", cwd="/r", run=run2, only={"remote"}, keep_running=True, env={})
    assert not (tmp_path / "robot-node-remote.service").exists()
    assert ["systemctl", "--user", "disable", "robot-node-remote.service"] in run2.calls
    assert not any("--now" in c for c in run2.calls)
    assert did2 == ["disable and remove robot-node-remote.service (left running)"]


def test_old_marker_still_ours(tmp_path):
    f = tmp_path / "robot-node-power.service"
    f.write_text("# written by robot_utils.frontend.boot (nodes.yaml boot: true); edits are overwritten\n")
    assert bootmod.ours(f)
    f.write_text("[Unit]\n")
    assert not bootmod.ours(f)


def test_cli_applies_the_overlay(xdg, tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "nodes.yaml"
    import yaml
    cfg.write_text(yaml.safe_dump({"nodes": REG}))
    bootmod.save_overlay({"remote": True})
    assert bootmod.main(["--config", str(cfg), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "robot-node-remote.service" in out and "robot-node-power.service" in out
    assert "warning: remote starts at boot but needs swerve, estimator" in out
    assert not (xdg / "systemd").exists()                                         # dry run wrote nothing



def test_a_boot_ik_teleop_becomes_ik_wbc(xdg):
    """The robot before the controllers' rename: boot.yaml says ik_teleop: true and boot.py wrote
    robot-node-ik_teleop.service. The bench registry (deploy/openarm_bench/nodes.yaml) now names it ik_wbc: the sync
    (install.sh's, as main runs it) removes the old unit and writes, enables and starts robot-node-ik_wbc.service."""
    from pathlib import Path
    from robot_utils.frontend.config import NodeEntry, StartRecipe
    reg = load_config(Path(__file__).resolve().parents[1] / "deploy" / "openarm_bench" / "nodes.yaml")
    bootmod.overlay_path().parent.mkdir(parents=True, exist_ok=True)
    bootmod.overlay_path().write_text("boot: {ik_teleop: true}\n")
    udir = xdg / "systemd" / "user"
    udir.mkdir(parents=True)
    old = NodeEntry(name="ik_teleop", kind="ik_teleop", start=StartRecipe(module="robot_utils.nodes.ik_teleop"),
                    boot=True)
    (udir / "robot-node-ik_teleop.service").write_text(unit_text(old, "/py", "/r"))  # written by boot.py
    eff = bootmod.apply_overlay(reg, bootmod.load_overlay())
    assert next(n for n in eff if n.name == "ik_wbc").boot
    run = FakeSystemctl()
    did = sync(eff, unit_dir=udir, python="/py", cwd="/r", run=run, env={})
    flat = [" ".join(c) for c in run.calls]
    assert not (udir / "robot-node-ik_teleop.service").exists()
    assert "systemctl --user disable --now robot-node-ik_teleop.service" in flat
    assert "robot_utils.nodes.ik_wbc" in (udir / "robot-node-ik_wbc.service").read_text()
    assert "systemctl --user enable --now robot-node-ik_wbc.service" in flat and not any("FAILED" in d for d in did)
    # the landing page's next change to boot.yaml writes the new name
    bootmod.save_overlay(bootmod.set_boot(eff, bootmod.load_overlay(), "remote", True))
    assert bootmod.load_overlay() == {"ik_wbc": True, "remote": True}
    assert "ik_teleop" not in bootmod.overlay_path().read_text()


class _Runner:
    def __init__(self, kind):
        self.kind = kind


def boot_client(xdg, kind="systemd"):
    reg = nodes(*REG)
    run = FakeSystemctl()
    unit_dir = xdg / "systemd" / "user"
    mgr = NodeManager(reg, _Runner(kind), cwd="/r", python="/py")
    app = create_app(reg, transport=httpx.MockTransport(lambda r: httpx.Response(404)), manager=mgr,
                     boot_sync=partial(bootmod.sync, unit_dir=unit_dir, run=run, env={}))
    return TestClient(app), run, unit_dir


def test_api_boot_state(xdg):
    c, _, _ = boot_client(xdg)
    with c:
        r = c.get("/api/boot").json()
    by = {n["name"]: n for n in r["nodes"]}
    assert by["power"] == {"name": "power", "bootable": True, "boot": True, "default": True, "required": True, "needs": []}
    assert by["remote"]["needs"] == ["swerve", "estimator"] and not by["far"]["bootable"]
    assert r["missing_needs"] == {} and r["overlay"] == str(xdg / "robot_utils" / "boot.yaml")


def test_api_set_boot_writes_overlay_and_unit(xdg):
    c, run, unit_dir = boot_client(xdg)
    with c:
        r = c.post("/api/nodes/remote/boot", json={"boot": True})
        assert r.status_code == 200
        body = r.json()
        assert body["needs_off"] == ["swerve", "estimator"]
        assert body["missing_needs"] == {"remote": ["swerve", "estimator"]}
        assert bootmod.load_overlay() == {"remote": True}
        unit = (unit_dir / "robot-node-remote.service").read_text()
        assert "ExecStart=/py -m robot_utils.nodes.remote --name remote" in unit and "WorkingDirectory=/r" in unit
        assert not (unit_dir / "robot-node-power.service").exists()               # only the node asked about
        for need in ("swerve", "estimator"):
            assert c.post(f"/api/nodes/{need}/boot", json={"boot": True}).status_code == 200
        assert c.get("/api/boot").json()["missing_needs"] == {}
        # off again: back to the default (no overlay entry), the unit file gone, the node not stopped
        assert c.post("/api/nodes/remote/boot", json={"boot": False}).status_code == 200
        assert "remote" not in bootmod.load_overlay()
        assert not (unit_dir / "robot-node-remote.service").exists()
        assert ["systemctl", "--user", "disable", "--now", "robot-node-remote.service"] not in run.calls


def test_api_power_needs_force(xdg):
    c, _, unit_dir = boot_client(xdg)
    with c:
        r = c.post("/api/nodes/power/boot", json={"boot": False})
        assert r.status_code == 409 and "force" in r.json()["detail"]
        assert bootmod.load_overlay() == {}
        r = c.post("/api/nodes/power/boot", json={"boot": False, "force": True})
        assert r.status_code == 200 and bootmod.load_overlay() == {"power": False}
        assert c.post("/api/nodes/power/boot", json={"boot": True}).status_code == 200
        assert bootmod.load_overlay() == {}
        assert (unit_dir / "robot-node-power.service").exists()


def test_api_set_boot_refusals(xdg):
    c, _, _ = boot_client(xdg)
    with c:
        assert c.post("/api/nodes/ghost/boot", json={"boot": True}).status_code == 404
        assert c.post("/api/nodes/far/boot", json={"boot": True}).status_code == 400
        assert c.post("/api/nodes/remote/boot", json={"boot": "yes"}).status_code == 422
        assert c.post("/api/nodes/remote/boot", content=b"nope").status_code == 422
    assert not bootmod.overlay_path().exists()


def test_api_without_systemd_saves_only(xdg):
    c, run, unit_dir = boot_client(xdg, kind="subprocess")
    with c:
        body = c.post("/api/nodes/remote/boot", json={"boot": True}).json()
    assert body["did"][0].startswith("saved; not applied")
    assert bootmod.load_overlay() == {"remote": True} and run.calls == [] and not unit_dir.exists()


def test_status_of_a_running_unit_whose_file_was_removed():
    async def run(*argv, timeout=None):
        return 0, "LoadState=not-found\nActiveState=active\nMainPID=42\n", ""
    node = nodes({"name": "remote", "start": {"module": "m"}})[0]
    assert asyncio.run(SystemdRunner(run=run).status(node)).state == "running"

    async def gone(*argv, timeout=None):
        return 0, "LoadState=not-found\nActiveState=inactive\n", ""
    assert asyncio.run(SystemdRunner(run=gone).status(node)).state == "stopped"


def test_another_registrys_boot_units_are_kept(xdg):
    """install.sh syncs the packaged registry; the bench's boot nodes (remote, ik_wbc) are not in it: their units are
    kept (reported), never disabled."""
    from robot_utils.frontend.config import NodeEntry, StartRecipe
    udir = xdg / "systemd" / "user"
    udir.mkdir(parents=True)
    bench = NodeEntry(name="remote", kind="remote", start=StartRecipe(module="robot_utils.nodes.remote"), boot=True)
    (udir / "robot-node-remote.service").write_text(unit_text(bench, "/py", "/r"))
    packaged = [NodeEntry(name="power", kind="power", start=StartRecipe(module="robot_utils.nodes.power"), boot=True)]
    run = FakeSystemctl()
    did = sync(packaged, unit_dir=udir, python="/py", cwd="/r", run=run, env={})
    assert (udir / "robot-node-remote.service").exists()
    assert not any("robot-node-remote" in " ".join(c) for c in run.calls)
    assert any(d.startswith("keep robot-node-remote.service") for d in did)


def test_the_per_node_sync_removes_a_renamed_nodes_old_unit(xdg):
    """The landing page's per-node path (only={name}): turning ik_wbc on removes and stops ik_teleop's old unit (its
    module is gone), even with keep_running."""
    from pathlib import Path
    from robot_utils.frontend.config import NodeEntry, StartRecipe
    reg = load_config(Path(__file__).resolve().parents[1] / "deploy" / "openarm_bench" / "nodes.yaml")
    udir = xdg / "systemd" / "user"
    udir.mkdir(parents=True)
    old = NodeEntry(name="ik_teleop", kind="ik_teleop", start=StartRecipe(module="robot_utils.nodes.ik_teleop"),
                    boot=True)
    (udir / "robot-node-ik_teleop.service").write_text(unit_text(old, "/py", "/r"))
    eff = bootmod.apply_overlay(reg, {"ik_wbc": True})
    run = FakeSystemctl()
    sync(eff, unit_dir=udir, python="/py", cwd="/r", run=run, env={}, only={"ik_wbc"}, keep_running=True)
    flat = [" ".join(c) for c in run.calls]
    assert not (udir / "robot-node-ik_teleop.service").exists()
    assert "systemctl --user disable --now robot-node-ik_teleop.service" in flat
    assert (udir / "robot-node-ik_wbc.service").exists()
