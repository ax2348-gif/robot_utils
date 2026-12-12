"""python -m robot_utils.nodes.arm [--name arm] [--robot NAME] [--profile soft|safe] [--channel PORT]
[--sim [world[=NAME|DIR]]] [--control process|thread] [--port 8106]

Runs the arm node (docs/arm.md): the 100 Hz control loop and its HTTP API, on the unix socket
<runtime dir>/robot/<name>.sock = http://<robot>/nodes/<name>/ through the robot's port-80 proxy.
The bus comes from the hardware yaml (rebot_ctl's format): the reBot's gain profile file (its serial bridge,
``serial_by_id``), or the arm's own (the robot profile's ``hw:``, e.g. the OpenArm's: SocketCAN ``can0``; its one
profile is ``safe``, the default there); ``--channel`` overrides it. ``--sim`` runs a simulated arm (no hardware); ``--sim world`` runs it on the
MuJoCo sim world (the sim node ``sim``; ``world=NAME`` another instance, ``world=DIR`` its socket directory;
docs/sim.md).
``--robot`` (robots/; default $ROBOT_UTILS_ROBOT, else rebot) says which arm of the robot this instance runs: the
arm named as the instance (``--name arm_left``; a one-arm robot's arm serves any name). It gives the arm's
kinematics (a mirrored arm's mirrored URDF), its description frame and, with ``--sim world``, its backend socket
(``<arm>.sock``). A sim-only robot, a mirrored arm or an arm of another type without a hardware file refuses hardware.
Nothing moves until a lease holder enables it; the first enable closes the gripper to check it.

The control loop and the bus run in their own process (``--control process``, the default: docs/arm.md "Processes"),
free of this process's GIL (HTTP, SSE, the stream clients, IK); ``--control thread`` runs them as a thread of this
process (the old structure, for comparison and debugging).
"""
import argparse
import functools
import logging
import sys

from ..common.serve import add_serve_args, serve, socket_path

DEBUG_PORT = 8106


def hardware_type(robot, arm, arm_type, sim: bool):
    """The arm type this process runs (``arm_type``; None: the reBot), checked for hardware: a sim-only robot and a
    mirrored arm refuse it (a mirrored arm needs a per-joint sign map in its driver: not built), and so does an arm of
    another type without a hardware file (``hw:``); with one, the type carries the resolved file (``hw_yaml``: then
    arm/config.py takes the gains and motor models from it). ValueError: refused."""
    if sim:
        return arm_type
    if robot.sim_only or arm.mirror:
        raise ValueError(f"robot {robot.name!r}, arm {arm.name!r}: sim only (a mirrored arm needs a per-joint sign "
                         "map in its driver: not built); use --sim")
    if arm_type is None:
        return None
    if not arm.hw:
        raise ValueError(f"arm {arm.name!r}: arm type {arm.type!r} has no hardware file (the robot profile's `hw:`) "
                         "here (sim only); use --sim")
    import dataclasses

    from ...robots.arm_types import hw_config, hw_profile_names
    profiles = {n: hw_config(arm.hw, n) for n in hw_profile_names(arm.hw)}
    return dataclasses.replace(arm_type, hw_yaml=profiles.get("soft", profiles["safe"]), hw_profiles=profiles)


def hardware_factory(hw_yaml: str, channel=None):
    """The bus factory on hardware (picklable: the control process builds the bus): rebot_ctl's RebotArm from the
    hardware yaml; ``channel`` overrides its bus (a /dev/ path: the Damiao serial bridge; else SocketCAN)."""
    from .bus import HardwareBus
    return functools.partial(HardwareBus, hw_yaml, channel=channel)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default=None, choices=["soft", "safe"],
                   help="gain profile at start (default soft; an arm with its own hardware file, the OpenArm: its "
                        "file's profiles, soft when it has one, else safe)")
    p.add_argument("--channel", default=None,
                   help="the bus: a serial bridge (/dev/...) or a SocketCAN interface (can0) (default: the hardware "
                        "yaml's serial_by_id / channel)")
    p.add_argument("--timing", choices=("auto", "strict", "lenient"), default="auto",
                   help="stall limits: strict = the robot's (a 50 ms reading gap or a 0.25 s silent control process "
                        "faults); lenient = 0.5 s / 2 s, for a simulated arm only; auto (default) = lenient for a "
                        "simulated arm on macOS (no real-time scheduling: it stalled that long under load)")
    p.add_argument("--sim", nargs="?", const="toy", default=None, metavar="world[=NAME|DIR]",
                   help="simulated arm (no hardware): alone, or on the sim world (--sim world; docs/sim.md)")
    p.add_argument("--control", choices=("process", "thread"), default="process",
                   help="where the control loop and the bus run: their own process (default) or a thread of the "
                        "server process")
    p.add_argument("--robot", default=None, help="robot profile (robots/; default $ROBOT_UTILS_ROBOT, else rebot)")
    p.add_argument("-v", "--verbose", action="store_true")
    add_serve_args(p, "arm")
    args = p.parse_args()
    if args.control == "thread":
        # Request threads (IK, planning) and the 100 Hz control thread share one interpreter: switch
        # more often (default 5 ms) so the control tick waits less behind them.
        sys.setswitchinterval(0.001)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    from ...robots import load as load_robot
    robot = load_robot(args.robot)
    arm = robot.arm(args.name)
    arm_type = arm.arm_type()                      # None: the reBot (rebot_ctl's config)
    try:
        arm_type = hardware_type(robot, arm, arm_type, bool(args.sim))
    except ValueError as e:
        p.error(str(e))
    if arm_type is not None:
        # another arm type (robots/arm_types.py): in the environment before arm/config.py is imported, so N, the gains
        # and the limits are its, here and in the control process (spawned: it inherits the environment)
        import json
        import os

        from ...robots.arm_types import ENV
        os.environ[ENV] = json.dumps(arm_type.public())
    from . import config as C
    from .server import create_app
    profile = args.profile or C.DEFAULT_PROFILE
    if profile not in C.PROFILES and not (args.sim and arm_type is not None):
        p.error(f"arm {arm.name!r}: gain profile {profile!r} not available on hardware (have {', '.join(C.PROFILES)})")

    if args.sim:
        if arm_type is None:
            from reBotArm_control_py.actuator.rebotarm import joint_limits, load_cfg
            limits = joint_limits(load_cfg(C.PROFILES[profile]))
        else:                                      # the arm's URDF limits (as its driver would enforce them)
            from ...robots.arm_types import joint_limits as urdf_limits
            limits = urdf_limits(arm_type.urdf, arm.joints)
        if args.sim == "toy":
            from .bus import SimBus
            factory = functools.partial(SimBus, limits=limits)    # picklable: built in the control process
        else:
            from ..sim.backends import world_socket
            from ..sim.backends.arm import WorldArmBus
            path = world_socket(args.sim, arm.name)    # ValueError: a bad --sim value
            factory = functools.partial(WorldArmBus, limits=limits, socket_path=path)
    else:
        factory = hardware_factory(C.PROFILES[profile], args.channel)
    try:
        base = C.arm_poses(C.NodeSettings(), arm.named_poses, arm.home_via, f"robot {robot.name}, arm {arm.name}",
                           arm.named_trajectories)
        settings = C.apply_timing(C.load_settings(base=base), args.timing, bool(args.sim), sys.platform)
    except ValueError as e:
        p.error(str(e))
    kw = dict(profile=profile, settings=settings,
              joint_socket=socket_path(args.name + ".joint"),   # internal joint channel (docs/arm.md)
              urdf=arm.urdf_path(), arm_frame=arm.frame, robot=robot.name)
    if args.control == "process":
        from .proc_node import ProcNode
        node = ProcNode(factory, **kw, log_level=logging.DEBUG if args.verbose else logging.INFO)
    else:
        from .node import ArmNode
        node = ArmNode(factory, **kw)
    node.events.add(f"timing {settings.timing}: a {settings.stale_on * 1e3:.0f} ms reading gap or a "
                    f"{settings.ctl_heartbeat:g} s silent control process faults")
    node.mirror = arm.mirror                       # GET /links says so (the pages mirror the arm's boxes)
    from ...robots.rest import rest_for
    from .config import N
    node.posture_rest = rest_for(arm.side, N)      # a redundant arm's servo moves bend the elbow as the IK teleop
    app = create_app(node, sim=bool(args.sim))
    kind = {None: "hardware", "toy": "sim"}.get(args.sim, f"sim {args.sim}")
    serve(app, args, banner=f"arm node {args.name!r} (robot {robot.name}, arm {arm.name}{' (mirrored)' if arm.mirror else ''}; "
                            f"{kind}, profile {profile}; control loop: {args.control})")


if __name__ == "__main__":
    main()
