import argparse
import json
from pathlib import Path

from ..common.serve import add_serve_args, serve
from .server import Run, Runner, create_app


def main():
    p = argparse.ArgumentParser(description="Workstation LiDAR SLAM")
    add_serve_args(p, "lidar_slam", default_port=8196)
    p.set_defaults(host="127.0.0.1")
    p.add_argument("--root", type=Path, default=Path(".client"))
    p.add_argument("--proxy", default="http://127.0.0.1:8189")
    p.add_argument("--autostart", action="store_true", help="Track live against the preloaded core")
    p.add_argument("--replay")
    p.add_argument("--mode", choices=["new", "extend", "localize"], default="new")
    p.add_argument("--atlas")
    p.add_argument("--seed", type=float, nargs=3)
    args = p.parse_args()
    if args.replay:
        if args.replay == "live":
            p.error("Live operation uses the node page")
        node = Runner(args.root, args.proxy)
        node.start(Run(session=args.replay, mode=args.mode, atlas=args.atlas, seed=args.seed))
        node.thread.join()
        print(json.dumps(node.status))
        if node.status["state"] != "complete":
            raise SystemExit(1)
    else:
        serve(create_app(args.root, args.proxy, args.autostart), args, timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
