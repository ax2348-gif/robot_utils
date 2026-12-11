"""python -m robot_utils.nodes.remote [--name remote] [--device AtomRemote] [--drive-config FILE]

The remote node (docs/remote_node.md): holds a BLE HID remote's input device exclusively, shows its link and key
events, and lights its 5x5 grid. Serves on <runtime dir>/robot/<name>.sock = http://<robot>/nodes/<name>/. The
remote must be paired and trusted once (bluetoothctl); the node finds it by its HID name.
"""
import argparse
import logging

from ..common.serve import add_serve_args, serve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="AtomRemote", help="the remote's HID name (default %(default)s)")
    p.add_argument("--drive-config", default=None,
                   help="the auto-drive config file (default ~/.config/robot_utils/remote.yaml; set on the page)")
    add_serve_args(p, "remote")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    from .drive import CONFIG_FILE, Drive
    from .node import RemoteNode
    from .server import create_app
    node = RemoteNode(name=a.name, device=a.device)
    node.drive = Drive(a.drive_config or CONFIG_FILE, events=node.events)
    serve(create_app(node), a, banner=f"remote node {a.name!r} (device {a.device})")


if __name__ == "__main__":
    main()
