"""Node registry: which nodes the landing page shows (``nodes.yaml``)."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
from importlib import resources
from pathlib import Path

import yaml

DEFAULT_CONFIG = "nodes.yaml"  # packaged next to this module
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


class ConfigError(ValueError):
    pass


def validate_topology(needs: Mapping[str, Iterable[str]], hosts: Mapping[str, str],
                      links: Iterable[tuple[str, str]] = ()) -> None:
    """Edges point from consumer to provider. Grouping a DAG by host can create a cycle."""
    nodes, machines = TopologicalSorter(), TopologicalSorter()
    for name, providers in needs.items():
        for provider in providers:
            if provider not in needs:
                raise ConfigError(f"{name!r} needs unknown node {provider!r}")
            nodes.add(name, provider)
            if hosts[name] != hosts[provider]:
                machines.add(hosts[name], hosts[provider])
    for client, parent in links:
        if client != parent:
            machines.add(client, parent)
    for kind, graph in (("node", nodes), ("host", machines)):
        try:
            graph.prepare()
        except CycleError as exc:
            path = " -> ".join(reversed(exc.args[1]))
            raise ConfigError(f"{kind} dependency cycle: {path}") from exc


@dataclass(frozen=True)
class StartRecipe:
    """How the frontend may start a node: ``python -m <module> --name <instance> <args...>``
    (the frontend's own interpreter, i.e. the robot venv)."""
    module: str
    args: tuple[str, ...] = ()

    def argv(self, python: str, name: str) -> list[str]:
        return [python, "-m", self.module, "--name", name, *self.args]


@dataclass(frozen=True)
class NodeEntry:
    """One node instance. On this machine (no ``host``) it is reached over its unix socket
    ``<runtime dir>/robot/<name>.sock``; ``port`` is then optional (a debug TCP port the node was
    told to open, checked as "already up"). On another machine, ``host`` and ``port`` are needed."""
    name: str
    port: int | None = None
    host: str | None = None
    enabled: bool = True
    start: StartRecipe | None = None  # None: the frontend cannot start this node
    kind: str | None = None           # camera, swerve, estimator, ... (default: the name)
    boot: bool = False                # start at boot (a persistent user unit; frontend/boot.py); the
                                      # machine's boot.yaml overlay may change it (boot.apply_overlay)
    boot_required: bool = False       # ``boot: required``: the overlay may turn it off only with force
    needs: tuple[str, ...] = ()       # nodes it needs running (a boot node warns when they don't boot)

    @property
    def node_kind(self) -> str:
        return self.kind or self.name

    def as_dict(self) -> dict:
        d = asdict(self)
        d["start"] = None if self.start is None else {"module": self.start.module, "args": list(self.start.args)}
        d["needs"] = list(self.needs)
        return d

    @property
    def bootable(self) -> bool:
        """Can start at boot: a start recipe, enabled, on this machine."""
        return self.start is not None and self.enabled and self.host is None


def parse_config(data: object, source: str = "<config>") -> list[NodeEntry]:
    if data is None:
        return []
    if not isinstance(data, dict) or not isinstance(data.get("nodes", []), (list, type(None))):
        raise ConfigError(f"{source}: expected a mapping with a 'nodes:' list")
    nodes: list[NodeEntry] = []
    seen: set[str] = set()
    for i, raw in enumerate(data.get("nodes") or []):
        where = f"{source}: nodes[{i}]"
        if not isinstance(raw, dict):
            raise ConfigError(f"{where}: expected a mapping like {{name: swerve, kind: swerve}}")
        unknown = set(raw) - {"name", "kind", "port", "host", "enabled", "start", "boot", "needs"}
        if unknown:
            raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
        name = raw.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise ConfigError(f"{where}: 'name' must be a short identifier, got {name!r}")
        if name in seen:
            raise ConfigError(f"{where}: duplicate name {name!r}")
        kind = raw.get("kind")
        if kind is not None and (not isinstance(kind, str) or not _NAME.match(kind)):
            raise ConfigError(f"{where}: 'kind' must be a short identifier, got {kind!r}")
        port = raw.get("port")
        if port is not None and (isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535):
            raise ConfigError(f"{where}: 'port' must be an integer 1-65535, got {port!r}")
        host = raw.get("host")
        if host is not None and (not isinstance(host, str) or not host.strip()):
            raise ConfigError(f"{where}: 'host' must be a hostname or omitted, got {host!r}")
        if host is not None and port is None:
            raise ConfigError(f"{where}: a node on another machine ('host') needs a 'port'")
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(f"{where}: 'enabled' must be true or false, got {enabled!r}")
        start = _parse_start(raw.get("start"), where)
        if start is not None and host is not None:
            raise ConfigError(f"{where}: 'start' only works for nodes on this machine (no 'host')")
        boot = raw.get("boot", False)
        if not isinstance(boot, bool) and boot != "required":
            raise ConfigError(f"{where}: 'boot' must be true, false or required, got {boot!r}")
        if boot and (start is None or not enabled):
            raise ConfigError(f"{where}: 'boot: {boot}' needs a 'start' recipe and 'enabled' (it is how the node starts)")
        needs = raw.get("needs", [])
        if not isinstance(needs, list) or not all(isinstance(x, str) and _NAME.match(x) for x in needs):
            raise ConfigError(f"{where}: 'needs' must be a list of node names, got {needs!r}")
        if name in needs:
            raise ConfigError(f"{where}: a node cannot need itself")
        seen.add(name)
        nodes.append(NodeEntry(name, port, host.strip() if host else None, enabled, start, kind, bool(boot),
                               boot == "required", tuple(dict.fromkeys(needs))))
    for n in nodes:
        unknown = [x for x in n.needs if x not in seen]
        if unknown:
            raise ConfigError(f"{source}: node {n.name!r} needs {unknown}, which are not in the registry")
    validate_topology({n.name: n.needs for n in nodes}, {n.name: n.host or "robot" for n in nodes},
                      (("robot", n.host) for n in nodes if n.host))
    return nodes


def _parse_start(raw: object, where: str) -> StartRecipe | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"module", "args"}:
        raise ConfigError(f"{where}: 'start' must be {{module: robot_utils.nodes.x, args: [...]}}")
    module, args = raw.get("module"), raw.get("args", [])
    if not isinstance(module, str) or not _MODULE.match(module):
        raise ConfigError(f"{where}: 'start.module' must be a Python module path, got {module!r}")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ConfigError(f"{where}: 'start.args' must be a list of strings, got {args!r}")
    return StartRecipe(module, tuple(args))


def _load_yaml(path: str | Path | None) -> tuple[object, str]:
    if path is None:
        ref = resources.files(__package__).joinpath(DEFAULT_CONFIG)
        text, source = ref.read_text(encoding="utf-8"), f"(packaged) {DEFAULT_CONFIG}"
    else:
        p = Path(path).expanduser()
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as e:
            raise ConfigError(f"cannot read {p}: {e.strerror or e}") from e
        source = str(p)
    try:
        return yaml.safe_load(text), source
    except yaml.YAMLError as e:
        raise ConfigError(f"{source}: invalid YAML: {e}") from e


def load_config(path: str | Path | None = None) -> list[NodeEntry]:
    """Read the registry from ``path``, or the packaged default ``nodes.yaml``."""
    data, source = _load_yaml(path)
    return parse_config(data, source)


def parse_remote_proxies(data: object, source: str = "<config>") -> tuple[str, ...]:
    """``remote_proxies:``: addresses of remote-access proxies (deploy/erid/) whose forwarded client address and
    Tailscale identity the robot trusts. Literal IP addresses only."""
    raw = data.get("remote_proxies") if isinstance(data, dict) else None
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"{source}: 'remote_proxies' must be a list of IP addresses")
    out = []
    for ip in raw:
        try:
            out.append(str(ipaddress.ip_address(str(ip))))
        except ValueError:
            raise ConfigError(f"{source}: remote_proxies: {ip!r} is not an IP address") from None
    return tuple(out)


def load_remote_proxies(path: str | Path | None = None) -> tuple[str, ...]:
    data, source = _load_yaml(path)
    return parse_remote_proxies(data, source)
