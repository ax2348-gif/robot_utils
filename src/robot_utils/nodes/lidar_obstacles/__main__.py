import argparse

from ..common.serve import add_serve_args, serve
from .server import create_app


def main():
    p = argparse.ArgumentParser(description="Read-only local obstacles")
    add_serve_args(p, "lidar_obstacles", default_port=8197)
    p.set_defaults(host="127.0.0.1")
    p.add_argument("--proxy", default="http://127.0.0.1:8189")
    args = p.parse_args()
    serve(create_app(args.proxy), args, timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
