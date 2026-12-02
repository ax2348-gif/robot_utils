"""python -m robot_utils.nodes.sim.stack [--port 8080] [--host 127.0.0.1] [--robot NAME] [--nodes a,b,...]
                                        [--runtime-dir DIR] [--robot-host botcore | --no-pull]
                                        [--wbc-udp-port N] [--quest-stream HOST[:PORT]]

The whole robot stack on the MuJoCo sim world, on this machine (docs/sim.md, "The sim stack"): the landing page
(``robot_utils.frontend``) with the sim registry (``stack_nodes.yaml``: every node in its sim mode), which then
starts the nodes itself, in order: the description node, the sim node, then arm, swerve, cameras, power,
estimator, pose_servo, wbc (``--nodes`` changes the list). So the landing page works as on the robot: tiles, pages,
Start / Stop. Open http://localhost:8080/ (the frontend's own /nodes/ proxy; no nginx needed).

Robot: ``--robot NAME`` (robots/; default $ROBOT_UTILS_ROBOT, else rebot) runs that robot: the registry is the
packaged one with the nodes that read the robot profile (description, sim, wbc, agent_interface)
given ``--robot NAME``, the ``arm`` instance replaced by one arm node instance per arm of the robot (``arm_left``,
``arm_right``, ...), and the instances the robot cannot run (its profile's ``stack.without``) left out
(``robot_registry``; written to <runtime dir>/robot/). The default robot keeps the packaged registry as is.
``--wbc-udp-port`` moves the WBC's target datagrams off 9410 (a second stack next to another); ``--quest-stream`` points
quest_teleop at another headset stream (e.g. ``tools/quest_teleop/fake_headset.py``) instead of the ssh host's; the
quest_teleop AR view follows ``--port``.

Camera mounts: at start it refreshes the robot's description snapshot (measured mounts, active calibrations) over
ssh into the sim description node's data dir when the robot answers (``--robot-host``, ``--no-pull``; snapshot.py),
else keeps the previous one, and says which one it uses, or that there is none and the mounts are nominal.

Ctrl-C (or SIGTERM) stops every node (in reverse order), then the landing page. Node logs: the landing page's
"logs" per tile, or ``GET /api/nodes/<name>/logs``. Never on the robot: it would start nodes on hardware names
in sim mode next to the real ones.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib import resources
from typing import Optional

DEFAULT_NODES = "description,sim,arm,swerve,camera,wrist_camera,power,estimator,pose_servo,wbc"
START_TIMEOUT = {"sim": 90.0, "description": 30.0}   # s until a node's socket answers (the sim loads meshes)


def registry_path() -> str:
    return str(resources.files(__package__).joinpath("stack_nodes.yaml"))


# their nodes take --robot (quest_teleop does not: it takes the robot from the WBC, docs/quest_teleop_node.md)
ROBOT_KINDS = ("description", "sim", "wbc", "agent_interface")


def _set_arg(args: list, flag: str, value: str) -> list:
    """``args`` with ``flag value`` replaced (or appended)."""
    args = list(args)
    if flag in args and args.index(flag) + 1 < len(args):
        args[args.index(flag) + 1] = value
    else:
        args += [flag, value]
    return args


def robot_registry(cfg: str, robot, out_dir, *, port: Optional[int] = None, wbc_udp_port: Optional[int] = None,
                   quest: Optional[str] = None) -> tuple[str, list]:
    """The registry ``cfg`` for a robot profile (robots.Profile): (path of the written registry, the instances that
    replace ``arm`` in the start list). ``port``: the landing page's (quest_teleop's AR view); ``wbc_udp_port``: the
    WBC's datagram port; ``quest``: quest_teleop's headset stream ``host[:port]``. See the module doc."""
    import yaml
    with open(cfg) as f:
        raw = yaml.safe_load(f) or {}
    without = set((robot.stack or {}).get("without") or [])
    arms = [a.name for a in robot.arms]
    nodes = []
    for n in raw.get("nodes") or []:
        if n["name"] in without:
            continue
        start = n.get("start")
        if n.get("kind") in ROBOT_KINDS + ("quest_teleop",) and start:
            args = list(start.get("args") or []) + (["--robot", robot.name] if n.get("kind") in ROBOT_KINDS else [])
            if n.get("kind") == "wbc" and wbc_udp_port:
                args = _set_arg(args, "--udp-port", str(wbc_udp_port))
            if n.get("kind") == "quest_teleop":
                if port and "--ar" in args:
                    args = _set_arg(args, "--ar", f":{port}")
                if quest:
                    host, _, qport = quest.partition(":")
                    args = _set_arg(args, "--quest", host)
                    if qport:
                        args = _set_arg(args, "--quest-port", qport)
            n = {**n, "start": {**start, "args": args}}
        if n.get("kind") == "arm" and n["name"] == "arm":
            for a in arms:
                args = list((start or {}).get("args") or []) + ["--robot", robot.name]
                nodes.append({**n, "name": a, "start": {**(start or {}), "args": args}})
            continue
        nodes.append(n)
    path = os.path.join(str(out_dir), f"stack_nodes.{robot.name}.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# generated by the sim stack for robot {robot.name!r} from {cfg}\n")
        yaml.safe_dump({**raw, "nodes": nodes}, f, sort_keys=False)
    return path, arms


def start_list(nodes: str, arms: list, without) -> str:
    """The start list with ``arm`` replaced by the robot's arms and its unsupported instances dropped."""
    out = []
    for n in (x.strip() for x in nodes.split(",") if x.strip()):
        if n in without:
            continue
        out += arms if n == "arm" else [n]
    return ",".join(out)


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Frontend:
    """The landing page's API: on its TCP port, or on its unix socket only (``uds``: --port 0, no TCP at all, e.g.
    for an agent that may reach the robot only through a filtering proxy: tools/agent_rings)."""

    def __init__(self, port: int, uds: Optional[str] = None):
        self.base = f"http://127.0.0.1:{port}"
        self.uds = uds

    def _uds_call(self, method: str, path: str, timeout: float):
        c = _UnixConnection(self.uds, timeout)
        try:
            c.request(method, path, body=b"" if method == "POST" else None)
            r = c.getresponse()
            data = r.read()
            try:
                body = json.loads(data or b"null")
            except ValueError:
                body = None
            if r.status >= 400:
                return r.status, {"detail": (body or {}).get("detail") if isinstance(body, dict) else str(data[:200])}
            return r.status, body
        finally:
            c.close()

    def call(self, method: str, path: str, timeout: float = 30.0):
        if self.uds:
            try:
                return self._uds_call(method, path, timeout)
            except OSError as e:
                raise urllib.error.URLError(e) from e
        req = urllib.request.Request(self.base + path, method=method, data=b"" if method == "POST" else None)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("detail")
            except Exception:  # noqa: BLE001
                detail = str(e)
            return e.code, {"detail": detail}

    def up(self) -> bool:
        try:
            return self.call("GET", "/api/health", timeout=1.0)[0] == 200
        except OSError:
            return False

    def managed(self, name: str) -> Optional[dict]:
        st, body = self.call("GET", "/api/managed", timeout=10.0)
        if st != 200:
            return None
        return next((n for n in body if n.get("name") == name), None) if isinstance(body, list) else \
            next((n for n in body.get("nodes", []) if n.get("name") == name), None)


def log(msg: str) -> None:
    print(f"[sim stack] {msg}", flush=True)


def start_node(fe: Frontend, name: str) -> bool:
    st, body = fe.call("POST", f"/api/nodes/{name}/start", timeout=40.0)
    if st != 200:
        log(f"{name}: start refused: {body.get('detail') if isinstance(body, dict) else body}")
        return False
    end = time.monotonic() + START_TIMEOUT.get(name, 30.0)
    while time.monotonic() < end:
        m = fe.managed(name) or {}
        if m.get("listening"):
            log(f"{name}: up")
            return True
        state = (m.get("managed") or {}).get("state")
        if state in ("failed", "stopped"):
            break
        time.sleep(0.3)
    st, lines = fe.call("GET", f"/api/nodes/{name}/logs?lines=15")
    tail = "\n    ".join(lines.get("lines", []) if isinstance(lines, dict) else lines or [])
    log(f"{name}: did not come up; last log lines:\n    {tail}")
    return False


def description_dir(cfg: str) -> Optional[str]:
    """The description node's --data-dir in the registry (where the robot's snapshot goes)."""
    from ...frontend.config import load_config
    for n in load_config(cfg):
        if n.node_kind == "description" and n.start is not None:
            args = list(n.start.args)
            if "--data-dir" in args and args.index("--data-dir") + 1 < len(args):
                return os.path.expanduser(args[args.index("--data-dir") + 1])
            from ..description.store import DEFAULT_DATA_DIR
            return DEFAULT_DATA_DIR
    return None


def snapshot_robot(cfg: str, host: str, refresh: bool) -> None:
    """Refresh the robot's description snapshot (short timeout), then say which one the sim uses."""
    from . import snapshot
    d = description_dir(cfg)
    if d is None:
        log("no description node in the registry: no robot snapshot")
        return
    from ..description.store import DEFAULT_DATA_DIR
    if os.path.abspath(d) == os.path.abspath(DEFAULT_DATA_DIR):
        log(f"the registry's description node uses the robot's own data dir {d}: not overwriting it with a snapshot")
    elif refresh:
        try:
            snapshot.pull(host, d, timeout=6.0)
            log(f"pulled the robot's description from {host}")
        except snapshot.SnapshotError as e:
            log(f"robot {host} not reachable ({str(e)[:160]}): keeping the previous snapshot")
    log(snapshot.describe(d))


def report_cameras(fe: Frontend) -> None:
    st, s = fe.call("GET", "/nodes/sim/state", timeout=10.0)
    if st != 200:
        return
    m = s.get("model") or {}
    for name, serial in (m.get("camera_serials") or {}).items():
        used = (m.get("camera_mounts") or {}).get(name)
        cal = [f"{k} {used[k]}" for k in ("ground", "yaw") if isinstance(used, dict) and used.get(k)]
        log(f"sim camera {name}: serial {serial}, mount " + (("calibrated: " + ", ".join(cal)) if cal else "NOMINAL"))


def ensure_sim_running(fe: Frontend) -> bool:
    """--quest: the sim runs after teleop's start reset. A paused sim (a reset that did not finish, the page's Pause,
    the teleop node's auto pause) freezes the robot and starves the estimator, so the WBC never enables: run it."""
    try:
        st, s = fe.call("GET", "/nodes/sim/state", timeout=10.0)
        if st != 200 or (s or {}).get("state") != "paused":
            return st == 200
        st, _ = fe.call("POST", "/nodes/sim/run", timeout=10.0)
    except OSError as e:
        log(f"could not check the sim's clock: {e}")
        return False
    log("the sim was paused after the start reset: running it" + ("" if st == 200 else f" failed ({st})"))
    return st == 200


QUEST_RETRY_S = 10.0          # --quest: quest up again this often while the headset does not answer
QUEST_TRIES = 30              # ... at most this many times (5 minutes)


def quest_bring_up(fe: Frontend, stopping: dict) -> bool:
    """--quest: the headset up with the AR view (the node's ``POST /quest/up``: ssh, update, telemetry, the stream),
    retried while the headset does not answer (asleep, offline); then ``POST /start`` (the WBC lease and enable).
    The operator then only puts the headset on and presses Y."""
    node = "/nodes/quest_teleop"
    last = None
    for attempt in range(1, QUEST_TRIES + 1):
        st, body = fe.call("POST", f"{node}/quest/up", timeout=20.0)
        if st not in (200, 409):
            log(f"quest up refused ({st}): {(body or {}).get('detail')}")
            return False
        end = time.monotonic() + 300
        ctl: dict = {}
        while time.monotonic() < end and not stopping["flag"]:
            time.sleep(1.0)
            st, state = fe.call("GET", f"{node}/state", timeout=10.0)
            ctl = (state or {}).get("ctl") or {} if st == 200 else {}
            if ctl and not ctl.get("busy"):
                break
        if stopping["flag"]:
            return False
        lines = [ln.get("line", "") if isinstance(ln, dict) else str(ln) for ln in ctl.get("lines") or []]
        if ctl.get("rc") == 0:
            for line in lines[-4:]:
                log(f"headset: {line}")
            break
        if lines != last:
            for line in lines[-6:]:
                log(f"headset: {line}")
            last = lines
        if attempt == 1:
            log("the headset is not up yet. Wake it (press its power button once), check that Tailscale is "
                f"Connected on it and on this machine; retrying every {QUEST_RETRY_S:.0f} s (Ctrl-C stops the stack; "
                "python3 tools/quest_teleop/quest_setup.py --check diagnoses the setup)")
        t = time.monotonic() + QUEST_RETRY_S
        while time.monotonic() < t and not stopping["flag"]:
            time.sleep(0.3)
        if stopping["flag"]:
            return False
    else:
        log("gave up on the headset; press Quest up on the teleop page once it is awake, then Start")
        return False
    st, body = fe.call("POST", f"{node}/start", timeout=40.0)
    running = st == 409 and "running" in str((body or {}).get("detail"))     # --autostart was first
    if st != 200 and not running:
        log(f"teleop start refused: {(body or {}).get('detail')} (press Start on the teleop page to retry)")
        ensure_sim_running(fe)
        return False
    ensure_sim_running(fe)
    log("teleop running: put the headset on (or around your neck), face the simulated robot, press Y (left "
        "controller) to arm, hold the right grip to move the arm; the sticks drive the base")
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m robot_utils.nodes.sim.stack", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8080, help="the landing page's TCP port (default 8080); 0 = no TCP at all, "
                                                         "its unix socket <runtime>/robot/frontend.sock only")
    p.add_argument("--host", default="127.0.0.1",
                   help="address for --port (default 127.0.0.1: this machine only; 0.0.0.0 for the LAN / a headset)")
    p.add_argument("--robot", default=None,
                   help="robot profile (robots/; default $ROBOT_UTILS_ROBOT, else rebot): which robot the stack runs")
    p.add_argument("--wbc-udp-port", type=int, default=None,
                   help="the WBC's target datagram port (default: the registry's, 9410)")
    p.add_argument("--quest-stream", default=None, metavar="HOST[:PORT]",
                   help="quest_teleop's headset stream (default: the ssh host's), e.g. a fake headset on this machine")
    p.add_argument("--nodes", default=DEFAULT_NODES, help=f"instances to start, in order (default {DEFAULT_NODES}); "
                                                          "the others in the registry get a Start button")
    p.add_argument("--config", default=None, help="node registry (default: the packaged stack_nodes.yaml)")
    p.add_argument("--runtime-dir", default=None,
                   help="run the stack under this XDG_RUNTIME_DIR (sockets in <dir>/robot/), e.g. to run two stacks; "
                        "keep it short: unix socket paths are limited to ~100 characters")
    p.add_argument("--robot-host", default=os.environ.get("ROBOT_SNAPSHOT_HOST", "botcore"),
                   help="ssh host of the robot whose description (measured mounts, active calibrations) the sim uses: "
                        "refreshed at start when it answers, else the previous snapshot (default botcore)")
    p.add_argument("--quest", action="store_true",
                   help="one-step Quest teleop: serve on every interface (unless --host is given), start the "
                        "quest_teleop node too, bring the headset up with the AR view (`ssh quest`, retried while it "
                        "sleeps) and start teleop; Ctrl-C also stops the headset's telemetry")
    p.add_argument("--no-pull", action="store_true", default=bool(os.environ.get("ROBOT_SNAPSHOT_NO_PULL")),
                   help="use the description snapshot as it is (python -m robot_utils.nodes.sim.snapshot refreshes it)")
    a = p.parse_args(argv)
    if a.quest:
        if "--host" not in (argv if argv is not None else sys.argv[1:]):
            a.host = "0.0.0.0"           # the headset fetches the AR view from this machine
        if "quest_teleop" not in [n.strip() for n in a.nodes.split(",")]:
            a.nodes += ",quest_teleop"
        if a.port != 8080:
            log(f"note: the registry's quest_teleop passes --ar :8080, so the headset's AR view looks for port 8080, "
                f"not {a.port}")

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if a.runtime_dir:
        env["XDG_RUNTIME_DIR"] = os.path.abspath(os.path.expanduser(a.runtime_dir))
        os.environ["XDG_RUNTIME_DIR"] = env["XDG_RUNTIME_DIR"]
    from ..common.serve import socket_dir
    sock_dir = socket_dir()
    if len(str(sock_dir / "sim" / "sim" / "camera-wrist_camera.sock")) > 103:
        p.error(f"socket directory {sock_dir} is too long for unix sockets; use a shorter --runtime-dir")

    fe = Frontend(a.port, uds=str(sock_dir / "frontend.sock") if a.port == 0 else None)
    if fe.up():
        p.error(f"something already answers on port {a.port} (another stack?); stop it or use --port")
    cfg = a.config or registry_path()
    from ...robots import DEFAULT, load as load_robot
    robot = load_robot(a.robot)
    if robot.name != DEFAULT or a.robot or a.wbc_udp_port or a.quest_stream:
        cfg, arms = robot_registry(cfg, robot, sock_dir, port=a.port, wbc_udp_port=a.wbc_udp_port, quest=a.quest_stream)
        a.nodes = start_list(a.nodes, arms, set((robot.stack or {}).get("without") or []))
        log(f"robot {robot.name}: arms {', '.join(arms) or 'none'}; registry {cfg}")
    snapshot_robot(cfg, a.robot_host, not a.no_pull)
    cmd = [sys.executable, "-m", "robot_utils.frontend", "--config", cfg, "--no-observe"]
    if a.port:                                     # --port 0: the unix socket only (no TCP listener)
        cmd += ["--port", str(a.port), "--host", a.host]
    log(f"landing page: {' '.join(cmd[1:])}")
    front = subprocess.Popen(cmd, env=env, start_new_session=True)

    stopping = {"flag": False}

    def on_signal(signum, frame):
        stopping["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    started: list[str] = []
    try:
        end = time.monotonic() + 20
        while not fe.up():
            if front.poll() is not None or time.monotonic() > end:
                log("the landing page did not start")
                return 1
            time.sleep(0.2)
        names = [n.strip() for n in a.nodes.split(",") if n.strip()]
        for name in names:
            if stopping["flag"]:
                break
            if start_node(fe, name):
                started.append(name)
                if name == "sim":
                    report_cameras(fe)
            elif name in ("description", "sim"):
                log("the world is needed by the other nodes: stopping")
                stopping["flag"] = True
        if not stopping["flag"]:
            shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0", "::") else a.host
            url = (os.environ.get("ROBOT_STACK_URL") or (f"http://{shown}:{a.port}/" if a.port
                                                          else f"unix:{fe.uds}")).rstrip("/")   # behind a proxy
            log(f"up: {', '.join(started)}")
            log(f"landing page  {url}/")
            log(f"sim world     {url}/nodes/sim/")
            log(f"sockets       {sock_dir}")
            log("Ctrl-C stops everything")
            if a.quest and "quest_teleop" in started:
                quest_bring_up(fe, stopping)
        while not stopping["flag"] and front.poll() is None:
            time.sleep(0.3)
        if front.poll() is not None and not stopping["flag"]:
            log(f"the landing page exited ({front.returncode}); its nodes went with it")
    finally:
        if front.poll() is None:
            # stop what the landing page runs (also what was started from its tiles), newest first
            st, body = fe.call("GET", "/api/managed", timeout=10.0) if fe.up() else (0, None)
            running = [n["name"] for n in (body if isinstance(body, list) else (body or {}).get("nodes", []))
                       if (n.get("managed") or {}).get("state") in ("running", "starting")]
            order = [n for n in reversed(started) if n in running] + [n for n in running if n not in started]
            if a.quest and "quest_teleop" in running:
                log("stopping the headset's telemetry (quest down)")
                fe.call("POST", "/nodes/quest_teleop/quest/down", timeout=10.0)
                end = time.monotonic() + 30
                while time.monotonic() < end:
                    st, state = fe.call("GET", "/nodes/quest_teleop/state", timeout=10.0)
                    if st != 200 or not ((state or {}).get("ctl") or {}).get("busy"):
                        break
                    time.sleep(0.5)
            for name in order:
                log(f"stopping {name}")
                fe.call("POST", f"/api/nodes/{name}/stop", timeout=30.0)
            front.terminate()
            try:
                front.wait(15)
            except subprocess.TimeoutExpired:
                front.kill()
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
