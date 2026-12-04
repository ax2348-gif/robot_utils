"""python -m robot_utils.nodes.ik_teleop [--name ik_teleop] [--model description|local|FILE.urdf] [--robot NAME]
[--arm NAME] [--swerve NAME|URL] [--estimator NAME|URL] [--empty SLOT,...] [--udp-host ADDR] [--udp-port N]
[--control process|thread]

Runs the split IK teleop node (docs/ik_teleop.md): the WBC's node and client contract with the IK controller in its
control loop. Serves on <runtime dir>/robot/<name>.sock = http://<robot>/nodes/<name>/; target datagrams on UDP
--udp-host:--udp-port (default 127.0.0.1:9411; the robot's LAN address on the robot, never 0.0.0.0) and
<runtime dir>/robot/<name>.target.sock. No tuning flags: the IK settings are `GET` / `POST /ik/settings` (the page),
persisted in ~/.local/share/robot_utils/ik_teleop/; the WBC's config keys are `/config`. On macOS the sim's lenient
stall limits apply (as the WBC's --timing auto).
"""
import argparse
import logging
import sys

from ..common.serve import add_serve_args, serve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="description",
                   help="robot model: a description node (instance name or URL), 'local', or a .urdf (base=planar)")
    p.add_argument("--robot", default=None,
                   help="robot profile (robots/; default $ROBOT_UTILS_ROBOT, else rebot): its arms are the end effectors")
    p.add_argument("--arm", default="arm", help="arm node instance of a one-arm robot (several arms: named as the "
                                                 "EEs); 'none' = off")
    p.add_argument("--swerve", default="swerve", help="swerve node: instance name or URL; 'none' = no base")
    p.add_argument("--estimator", default="estimator", help="estimator node: instance name or URL; 'none' = off")
    p.add_argument("--empty", default="", metavar="SLOT,...", help="slots that start empty (as the WBC's)")
    p.add_argument("--udp-host", default="127.0.0.1", help="address for target datagrams ('none' = UDP off)")
    p.add_argument("--udp-port", type=int, default=9411)
    p.add_argument("--control", choices=("process", "thread"), default="process",
                   help="where the control loop runs: its own process (default) or a thread of the server process")
    p.add_argument("-v", "--verbose", action="store_true")
    add_serve_args(p, "ik_teleop")
    a = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from ..wbc.__main__ import apply_timing
    from .server import create_app
    off = lambda v: None if v in (None, "", "none") else v   # noqa: E731
    kw = dict(model_source=a.model, arm=off(a.arm), swerve=off(a.swerve), estimator=off(a.estimator),
              config=apply_timing(None, "auto", sys.platform), udp_host=off(a.udp_host), udp_port=a.udp_port,
              name=a.name, robot=a.robot, empty=[x.strip() for x in a.empty.split(",") if x.strip()])
    if a.control == "process":
        from .node import IkProcNode
        node = IkProcNode(**kw, log_level=logging.DEBUG if a.verbose else logging.INFO)
    else:
        from .node import IkThreadNode
        node = IkThreadNode(**kw)
    serve(create_app(node), a, banner=f"ik_teleop node {a.name!r} (arm {a.arm}, swerve {a.swerve}, estimator "
                                      f"{a.estimator}, targets udp {a.udp_host}:{a.udp_port}; control loop: {a.control})")


if __name__ == "__main__":
    main()
