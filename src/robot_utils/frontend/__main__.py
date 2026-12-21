"""python -m robot_utils.frontend [--config PATH] [--port 80]

Serves the landing page on the unix socket <runtime dir>/robot/frontend.sock, which the robot's
port-80 proxy (nginx, robot-proxy.service) maps to http://<robot>/. ``--port`` additionally
listens on TCP: for running without nginx (the frontend's own /nodes/ proxy then reaches the
nodes) or for debugging. install.sh runs it as robot-frontend.service (docs/frontend.md).
"""

from __future__ import annotations

import argparse
import sys

from ..nodes.common.serve import add_serve_args, serve
from .app import create_app
from .config import ConfigError, load_config, load_remote_proxies


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_utils.frontend", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", help="robot origin for a loopback-only client frontend (default port 8188)")
    ap.add_argument("--client-config", help="optional YAML of client extensions and page overrides")
    ap.add_argument("--config", help="node registry YAML (default: the packaged nodes.yaml)")
    ap.add_argument("--no-observe", action="store_true",
                    help="don't run the access-log / connections / uplink observer (frontend/observe.py)")
    add_serve_args(ap, "frontend")
    ap.set_defaults(host=None)
    args = ap.parse_args(argv)

    if args.upstream is not None:
        import httpx
        import uvicorn
        import yaml
        from .client import create_client, load_registry
        if args.config or args.uds or args.name != "frontend" or args.host not in (None, "127.0.0.1"):
            ap.error("client mode uses --client-config and loopback TCP only")
        port = args.port if args.port is not None else 8188
        if not 1 <= port <= 65535:
            ap.error("client port must be between 1 and 65535")
        try:
            registry = load_registry(args.client_config)
            app = create_client(args.upstream, registry, port=port)
        except (OSError, ValueError, yaml.YAMLError, httpx.InvalidURL) as e:
            print(f"invalid client configuration: {e}", file=sys.stderr)
            return 2
        # Bound shutdown with long-lived stream clients before closing owned services.
        options = {"timeout_graceful_shutdown": 3} if any(getattr(n, "managed", False) for n in registry.client_nodes) else {}
        uvicorn.run(app, host="127.0.0.1", port=port, proxy_headers=False, **options)
        return 0

    if args.client_config:
        ap.error("--client-config requires --upstream")
    if args.host is None:
        args.host = "0.0.0.0"

    try:
        nodes = load_config(args.config)
        remote_proxies = load_remote_proxies(args.config)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    enabled = [n.name for n in nodes if n.enabled]
    observer = None
    if not args.no_observe:
        from .observe import Observer
        observer = Observer(remote_proxies=remote_proxies)
    serve(create_app(nodes, observer=observer), args,
          banner=f"robot frontend -> nodes: {', '.join(enabled) or 'none configured'}", public_path="/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
