import argparse
from pathlib import Path

from ..common.serve import add_serve_args, serve
from .node import Lidar
from .server import create_app


def main():
    p = argparse.ArgumentParser(description="Workstation ME450 receiver")
    add_serve_args(p, "lidar", default_port=8192)
    p.set_defaults(host="127.0.0.1")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--fake", action="store_true")
    source.add_argument("--replay", type=Path, help="Repeat a raw stream file instead of opening the sensor")
    p.add_argument(
        "--imu-hz", type=int, choices=(0, 25, 50, 100, 200), default=100, help="ME450 IMU sample rate, 0 disables"
    )
    args = p.parse_args()
    if args.replay and not args.replay.is_file():
        p.error("Missing recording")
    serve(create_app(Lidar(fake=args.fake, path=args.replay, imu_hz=args.imu_hz)), args, timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
