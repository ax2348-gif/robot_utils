"""Chat commands for humans on the page: the same calls an agent makes, typed as one line.

    look [scale] [grid] [step=N] [values=x|y|z|range|xz|xyz]
    zoom [box u0 v0 u1 v1] [on <snapshot>] [step=N] [values=x|y|z|range|xz|xyz]
    region <shape> [exclude <shape>...] [on <snapshot>]      plane <shape> [exclude ...] [on <snapshot>]
    line u,v u,v [u,v ...] | line <shape>                    approach <query> [standoff]
    check <x> <y> [theta] [frame] [arm [<arm>] x,y,z[,roll,pitch,yaw] ...] [gap=MM]
    goal <x> <y> [theta] [frame] [key=value ...]
    geometry | geometry camera|arm dx dy dz [roll pitch yaw (deg)] | geometry reset
    robot                          stop | enable | disable | release | estop [reason]
    note <text>                    place <name> [x y theta [frame]]
    arms                           arm [<arm>] enable | disable | float | home | cancel | state
    arm [<arm>] servo x,y,z,r,p,y [tips] [key=value ...] | servo x,y,z tips | servo <named pose>
    arm [<arm>] run <named trajectory>                        (tuck, untuck: only from their start pose)
    arm [<arm>] move dx,dy,dz[,r,p,y] [tool] [tips] [key=value ...]
    arm [<arm>] grip <gap_mm> [force_N]                       arm [<arm>] wait [timeout_s]
    arm [<arm>] traj t:dx,dy,dz[,r,p,y] [t:...] [tool] [tips] [preview [on <snapshot>]]
    arm [<arm>] ik x,y,z,r,p,y                                arm [<arm>] geometry [x,y,z,r,p,y | q q1,...,qN] [gap=MM]
    help

Shapes: ``point u v`` | ``disk u v r`` | ``box u0 v0 u1 v1`` | ``poly u,v u,v u,v ...`` (colour
image pixels). Angles in degrees when written with a trailing ``d`` (``90d``), else radians.
Frames: local (default) | global | snapshot:<id> | place:<name>.
Arms: <arm> is a name from ``arms`` or a unique part of one (``left`` for arm_left); default the first.
Poses in the arm frame (m), of the TCP or, with ``tips``, of the fingertips. move/traj: offsets from the
pose now, in the arm frame's axes or, with ``tool``, the gripper's. servo/move key=value: lin_vel lin_acc
ang_vel ang_acc duration max_rot_deg. traj times in s from the start.
"""
from __future__ import annotations

import math

HELP = __doc__.split("\n\n", 1)[1].strip()
VALUES = ("x", "y", "z", "range", "xz", "xyz")


def _num(s: str) -> float:
    if s.endswith("d"):
        return math.radians(float(s[:-1]))
    return float(s)


def _shape(tok: list, i: int) -> tuple[dict, int]:
    k = tok[i]
    if k == "point":
        return {"point": [float(tok[i + 1]), float(tok[i + 2])]}, i + 3
    if k == "disk":
        return {"disk": [float(tok[i + 1]), float(tok[i + 2]), float(tok[i + 3])]}, i + 4
    if k == "box":
        return {"box": [float(x) for x in tok[i + 1:i + 5]]}, i + 5
    if k in ("poly", "polygon"):
        pts, j = [], i + 1
        while j < len(tok) and "," in tok[j]:
            u, v = tok[j].split(",")
            pts.append([float(u), float(v)])
            j += 1
        return {"polygon": pts}, j
    raise ValueError(f"unknown shape {k!r} (point | disk | box | poly)")


ARM_CMDS = ("enable", "disable", "float", "home", "cancel", "state", "servo", "run", "move", "grip", "wait", "traj", "ik", "geometry")
MOVE_OPTS = ("lin_vel", "lin_acc", "ang_vel", "ang_acc", "duration", "max_rot_deg")
ARM_USAGE = "arm [<arm>] enable|disable|float|home|cancel|state|servo|run|move|grip|wait|traj|ik|geometry ...; try 'help'"


def _arm_name(s: str, arms) -> str:
    """An arm by its name or a unique ``_``-separated part of one (``left`` for arm_left); ``arms`` None: as typed."""
    if arms is None or s in arms:
        return s
    hits = [n for n in arms if s in n.replace("-", "_").split("_")]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"{s!r} matches {', '.join(hits)}: name one" if hits
                     else f"no arm {s!r} (arms: {', '.join(arms) or 'none'})")


def _pose(s: str, usage: str, need_rpy: bool = True) -> dict:
    """``x,y,z[,r,p,y]`` -> {pos, rpy}: metres, then angles (``d``: degrees)."""
    v = s.split(",")
    if len(v) not in ((6,) if need_rpy else (3, 6)):
        raise ValueError(usage)
    out = {"pos": [float(x) for x in v[:3]]}
    if len(v) == 6:
        out["rpy"] = [_num(x) for x in v[3:]]
    return out


def _flags(a: list, allowed: tuple, opts: tuple, usage: str) -> tuple[set, dict]:
    """Bare words from ``allowed`` and key=value numbers from ``opts``; anything else is an error."""
    flags, kv = set(), {}
    for t in a:
        if "=" in t and t.split("=", 1)[0] in opts:
            k, v = t.split("=", 1)
            kv[k] = float(v)
        elif t in allowed:
            flags.add(t)
        else:
            raise ValueError(f"unexpected {t!r} ({usage})")
    return flags, kv


def _arm_cmd(a: list, arms) -> tuple[str, dict]:
    """``arm [<arm>] <cmd> ...`` -> (node method, kwargs); ``arm`` None = the first arm."""
    arm = None
    if a and a[0].lower() not in ARM_CMDS:
        arm, a = _arm_name(a[0], arms), a[1:]
    if not a:
        raise ValueError(ARM_USAGE)
    sub, a = a[0].lower(), a[1:]
    fwd = lambda kind, method, path, body=None, lease=True: ("arm_forward", {
        "kind": kind, "method": method, "path": path, "body": body, "lease": lease, "arm": arm})
    if sub in ("enable", "disable", "float", "home", "cancel", "state"):
        if a:
            raise ValueError(f"arm [<arm>] {sub} takes nothing more")
        if sub in ("enable", "disable"):
            return f"arm_{sub}", {"arm": arm}
        return fwd(f"arm_{sub}", "GET" if sub == "state" else "POST", f"/{sub}", lease=sub != "state")
    if sub == "servo":
        u = "arm [<arm>] servo x,y,z,r,p,y [tips] [key=value ...] | servo x,y,z tips | servo <named pose>"
        if not a:
            raise ValueError(u)
        flags, kv = _flags(a[1:], ("tips",), MOVE_OPTS, u)
        if "," in a[0]:
            pose = _pose(a[0], u, need_rpy="tips" not in flags)
            body = {"pose": pose, **({"point": "fingertips"} if "tips" in flags else {})}
        elif flags:
            raise ValueError("a named pose is a joint-space move: no tips")
        else:
            body = {"name": a[0]}
        return "arm_servo", {"arm": arm, "body": {**body, **kv}}
    if sub == "run":
        if len(a) != 1:
            raise ValueError("arm [<arm>] run <named trajectory> (e.g. tuck, untuck)")
        return "arm_servo", {"arm": arm, "body": {"trajectory": a[0]}}
    if sub == "move":
        u = "arm [<arm>] move dx,dy,dz[,r,p,y] [tool] [tips] [key=value ...]"
        if not a or "," not in a[0]:
            raise ValueError(u)
        flags, kv = _flags(a[1:], ("tool", "tips"), MOVE_OPTS, u)
        delta = {**_pose(a[0], u, need_rpy=False), "frame": "tool" if "tool" in flags else "arm"}
        return "arm_servo", {"arm": arm, "body": {"delta": delta, **({"point": "fingertips"} if "tips" in flags else {}),
                                                  **kv}}
    if sub == "grip":
        if len(a) not in (1, 2):
            raise ValueError("arm [<arm>] grip <gap_mm> [force_N]")
        body = {"gap_mm": float(a[0]), **({"max_force_n": float(a[1])} if len(a) > 1 else {})}
        return fwd("arm_gripper", "POST", "/gripper", body)
    if sub == "wait":
        t = float(a[0]) if a else 30.0
        if len(a) > 1 or not 0 < t <= 60:
            raise ValueError("arm [<arm>] wait [timeout_s (0, 60], default 30]")
        return "arm_wait", {"arm": arm, "timeout": t}
    if sub == "traj":
        u = "arm [<arm>] traj t:dx,dy,dz[,r,p,y] [t:...] [tool] [tips] [preview [on <snapshot>]]"
        wps, frame, point, preview, snap, i = [], "world", "tcp", False, None, 0
        while i < len(a):
            t = a[i]
            if ":" in t:
                ts, v = t.split(":", 1)
                wps.append({"t": float(ts), **_pose(v, u, need_rpy=False)})
            elif t == "tool":
                frame = "tool"
            elif t == "tips":
                point = "fingertips"
            elif t == "preview":
                preview = True
            elif t == "on" and i + 1 < len(a):
                snap, i = a[i + 1], i + 1
            else:
                raise ValueError(f"unexpected {t!r} ({u})")
            i += 1
        if not wps:
            raise ValueError(u)
        return "arm_trajectory", {"arm": arm, "waypoints": wps, "frame": frame, "point": point, "preview": preview,
                                  "snapshot": snap}
    if sub == "ik":
        if len(a) != 1:
            raise ValueError("arm [<arm>] ik x,y,z,r,p,y")
        return fwd("arm_ik", "POST", "/ik", {"pose": _pose(a[0], "arm [<arm>] ik x,y,z,r,p,y")}, lease=False)
    if sub == "geometry":
        u = "arm [<arm>] geometry [x,y,z,r,p,y | q q1,...,qN] [gap=MM]"
        body, rest = {}, list(a)
        if rest and rest[0] == "q":
            if len(rest) < 2:
                raise ValueError(u)
            body["q"], rest = [_num(x) for x in rest[1].split(",")], rest[2:]
        elif rest and "," in rest[0]:
            body["pose"], rest = _pose(rest[0], u), rest[1:]
        _, kv = _flags(rest, (), ("gap",), u)
        if "gap" in kv:
            body["gap_mm"] = kv["gap"]
        if not body:
            return fwd("arm_geometry", "GET", "/geometry", lease=False)
        return fwd("arm_geometry", "POST", "/geometry", body, lease=False)
    raise ValueError(ARM_USAGE)


def _grid_opts(a: list) -> dict:
    """The named grid options step=N and values=… of look / zoom (any other key=value is an error)."""
    out = {}
    for t in a:
        if "=" not in t:
            continue
        k, v = t.split("=", 1)
        if k == "step":
            out["step"] = int(v)
        elif k == "values":
            if v not in VALUES:
                raise ValueError(f"values= one of {', '.join(VALUES)}")
            out["values"] = v
        else:
            raise ValueError(f"unknown option {k!r} (step=N, values=…)")
    return out


def parse(text: str, arms: list | None = None) -> tuple[str, dict]:
    """One command line -> (node method, kwargs). Raises ValueError with a hint. ``arms``: the node's arm names (to
    resolve a short one like ``left``); None takes arm names as typed."""
    tok = text.strip().split()
    if not tok:
        raise ValueError("empty command; try 'help'")
    cmd, a = tok[0].lower(), tok[1:]
    if cmd == "help":
        return "help", {}
    if cmd == "robot":
        return "describe_robot", {}
    if cmd == "look":
        kw, g = {"grid": False, "scale": None}, _grid_opts(a)
        for t in a:
            if t == "grid":
                kw["grid"] = True
            elif "=" not in t:
                kw["scale"] = float(t)
        if g:
            kw["grid"] = g                # step= / values= imply the grid
        return "look", kw
    if cmd == "zoom":
        kw = {"snapshot": None, "box": None, "step": None, "values": None, **_grid_opts(a)}
        i = 0
        while i < len(a):
            if a[i] == "box":
                kw["box"], i = [float(x) for x in a[i + 1:i + 5]], i + 5
            elif a[i] == "on":
                kw["snapshot"], i = a[i + 1], i + 2
            elif "=" in a[i]:
                i += 1
            else:
                raise ValueError(f"unexpected {a[i]!r} (zoom [box u0 v0 u1 v1] [on sN] [step=N] [values=…])")
        return "zoom", kw
    if cmd == "geometry":
        if not a:
            return "session_geometry", {"log_turn": True}
        if a[0] == "reset":
            return "set_session_geometry", {"camera": {}, "arm": {}}
        if a[0] not in ("camera", "arm") or len(a) not in (4, 7):
            raise ValueError("geometry | geometry camera|arm dx dy dz [roll pitch yaw (deg)] | geometry reset")
        v = [float(x) for x in a[1:]]
        c = {"xyz": v[:3], "rpy_deg": v[3:6] if len(v) == 6 else [0.0, 0.0, 0.0]}
        return "set_session_geometry", {"camera": c if a[0] == "camera" else None, "arm": c if a[0] == "arm" else None}
    if cmd in ("region", "plane"):
        sel, i = _shape(a, 0)
        exclude, snap = [], None
        while i < len(a):
            if a[i] == "exclude":
                e, i = _shape(a, i + 1)
                exclude.append(e)
            elif a[i] == "on":
                snap, i = a[i + 1], i + 2
            else:
                raise ValueError(f"unexpected {a[i]!r}")
        return "query", {"kind": cmd, "snapshot": snap, "select": sel, "exclude": exclude}
    if cmd == "line":
        if a and a[0] in ("point", "disk", "box", "poly", "polygon"):
            sel, _ = _shape(a, 0)
            return "query", {"kind": "line", "snapshot": None, "select": sel, "exclude": []}
        pts = [[float(x) for x in t.split(",")] for t in a if "," in t]
        return "query", {"kind": "line", "snapshot": None, "select": None, "exclude": [], "points": pts}
    if cmd == "approach":
        return "plan_approach", {"query": a[0], "standoff": float(a[1]) if len(a) > 1 else 1.0, "face": True}
    if cmd in ("check", "goal"):
        nums, frame, opts, arm, named = [], "local", {}, None, {}
        while cmd == "check" and "arm" in a:
            i = a.index("arm")
            name = None
            if i + 1 < len(a) and "," not in a[i + 1]:
                name, a = _arm_name(a[i + 1], arms), a[:i + 1] + a[i + 2:]
            u = "arm [<arm>] x,y,z[,roll,pitch,yaw]: a TCP pose in the arm frame (m, rad)"
            if i + 1 >= len(a):
                raise ValueError(u)
            p = _pose(a[i + 1], u, need_rpy=False)
            at = {"pose": {"pos": p["pos"], "rpy": p.get("rpy", [0.0, 0.0, 0.0])}}
            if name is None:
                arm = at
            else:
                named[name] = at
            a = a[:i] + a[i + 2:]
        for t in a:
            if "=" in t:
                k, v = t.split("=", 1)
                try:
                    opts[k] = float(v)
                except ValueError:
                    opts[k] = v
            elif t in ("local", "global") or t.startswith(("snapshot:", "place:")):
                frame = t
            else:
                nums.append(_num(t))
        while len(nums) < 3:
            nums.append(0.0)
        x, y, th = nums[:3]
        if cmd == "check":
            if "gap" in opts:
                gap = float(opts.pop("gap"))
                if arm is not None or not named:
                    arm = {**(arm or {}), "gap_mm": gap}
                named = {n: {**v, "gap_mm": gap} for n, v in named.items()}
            if opts:
                raise ValueError(f"check takes arm [<arm>] x,y,z[,r,p,y] and gap=MM, not {', '.join(opts)}")
            return "plan_check", {"frame": frame, "x": x, "y": y, "theta": th, "arm": arm,
                                  **({"arms": named} if named else {})}
        return "goal", {"frame": frame, "x": x, "y": y, "theta": th, "options": opts}
    if cmd in ("stop", "enable", "disable", "release"):
        return cmd, {}
    if cmd == "arms":
        return "arms", {}
    if cmd == "arm":
        return _arm_cmd(a, arms)
    if cmd == "estop":
        return "estop", {"reason": " ".join(a)}
    if cmd == "note":
        return "note", {"text": " ".join(a)}
    if cmd == "place":
        if len(a) == 1:
            return "place", {"name": a[0], "frame": "local", "x": 0.0, "y": 0.0, "theta": 0.0}
        nums = [_num(t) for t in a[1:4]]
        frame = a[4] if len(a) > 4 else "local"
        return "place", {"name": a[0], "frame": frame, "x": nums[0], "y": nums[1],
                         "theta": nums[2] if len(nums) > 2 else None}
    raise ValueError(f"unknown command {cmd!r}; try 'help'")
