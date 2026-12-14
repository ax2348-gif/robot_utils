"""agent core: the agent <-> robot boundary (no web code).

Principles (docs/agent_interface.md):
- Perception and planning calls are READ-ONLY: they return data, proposals and overlay images.
- Motion happens only when the agent (or a human on the page) explicitly issues a goal / stop.
  No call ingests perception and moves the base on its own.
- Stopping is the only automatic action allowed: the stop reflex brakes (pose_servo /stop) when
  depth shows an obstacle inside the braking distance ahead of the motion.
- Every call is logged as a dialogue turn (caller -> robot reply), with an optional comment.

Peers (instance names or URLs): pose_servo (motion), 3d_perception (registered colour + depth),
estimator (pose stream, for the pose at each snapshot's capture time), arm (forwarded; this node holds
its lease for the session), swerve (read only: who holds its lease, for the base anomaly guard).

Events for the agent (`since_last_call` on its replies) are the robot turns of the transcript: goal
ends, reflex stops, arm jams, base movement anomalies.
"""
from __future__ import annotations

import base64
import bisect
import io
import json
import logging
import math
import os
import queue
import struct
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Optional

import numpy as np

from ..common.client import NodeClient, NodeError
from ..common.base_path import Curve
from ..common.lease import RequestError
from ..common.server import EventLog
from ..estimator.node import Upstream
from . import geometry as G

log = logging.getLogger("agent_interface")

DATA_DIR = os.path.expanduser("~/.local/share/robot_utils/agent_interface")
KEEP_SNAPSHOTS = 30          # full-resolution snapshots kept in memory (thumbnails are stored)
KEEP_IMAGES = 200            # rendered overlay images kept in memory
VIEW_TIMEOUT = 3.0           # s: POST /view's request to the camera node
CAMERAS = {"camera": "camera", "wrist_camera": "wrist_camera"}   # POST /view: name -> camera node instance / URL
KEEP_LOG = 1000              # dialogue turns kept in memory (all are in the session's log.jsonl)
POSE_HISTORY_S = 30.0
REFLEX_HZ = 6.0
REFLEX_STALE_S = 1.0     # armed and moving, but no completed reflex check for this long: stop the base (fail safe)
STATUS_FAILS_STOP = 3    # consecutive failed pose_servo polls while the base was last seen moving: stop it
REFLEX_POINTS = 25           # obstacle points ahead needed to trigger the reflex
REFLEX_LATENCY = 0.35        # s: depth age + reaction, added to the braking distance
REFLEX_MARGIN = 0.12         # m: default gap left in front of what stops the reflex (beyond braking + latency)
REFLEX_MARGIN_MAX = 1.0      # m: a goal may set its margin anywhere in (0, this]
ALIGN_DEADZONE_M = 0.02      # defensive alignment: horizontal arm travel under this changes nothing
ALIGN_HYSTERESIS_DEG = 15.0  # nor a direction within this of the current alignment (an axis: no sign)
ALIGN_WAIT_S = 1.0           # wait at most this for the wheels to align before the arm moves
# relative arm trajectories (POST /arm/trajectory): the human's limits (POST /trajectory/limits) within these caps
# min_tcp_past_front_m: every TCP sample at least this far ahead of the base's front edge (0: beyond the footprint),
# so the hands stay clear of the column and the camera mast
TRAJ_DEFAULTS = {"radius_m": 0.15, "max_speed": 0.10, "max_ang_speed": 0.5, "max_duration_s": 10.0,
                 "max_rotation_deg": 45.0, "min_tcp_past_front_m": 0.0}
TRAJ_CAPS = {"radius_m": 0.30, "max_speed": 0.20, "max_ang_speed": 1.0, "max_duration_s": 10.0,
             "max_rotation_deg": 90.0, "min_tcp_past_front_m": 0.30}
TRAJ_FLOORS = {"min_tcp_past_front_m": -0.30}    # the limits that may go below 0 (the others must be > 0)
TRAJ_DT = 0.02               # s between the poses sent to the arm (its chunk)
OWN_BOXES_MAX_AGE = 0.5      # s: the arm thread re-reads the arms' boxes (the reflex's self-mask) this often
OWN_BOXES_STALE = 2.0        # s: an older self-mask is not used (the arms' points count as obstacles: fail safe)
ALIGN_CANCEL = 0.25          # several arms: a mean horizontal velocity under this share of the fastest arm's is no
                             # direction (opposite moves cancel): the wheels stay as they are
ANOMALY_M = 0.01             # base anomaly: moved this far ...
ANOMALY_DEG = 1.0            # ... or turned this much from where an idle stretch began
ANOMALY_QUIET_S = 1.0        # an idle stretch starts this long after the last goal / stop (braking settles)
ANOMALY_SETTLE_S = 0.5       # a push ends (and is reported, once) when the base has been still this long
ANOMALY_STILL_M = 0.001      # still: under this between two checks (0.1 s) ...
ANOMALY_STILL_DEG = 0.1      # ... and under this
ARM_POLL_S = 0.25            # lease renewal and jam polling


def stopping_distance(v: float, accel: float, jerk: float, tick_s: float = 1.0 / REFLEX_HZ) -> float:
    """m travelled from the moment an obstacle enters the zone until the base stands still:
    detection (up to one reflex tick) + latency (depth age, reaction) at speed v, then pose_servo's
    jerk-limited braking (v²/2a, plus v·a/2j while the deceleration ramps up). The reflex margin
    is added on top of this, so a small margin still stops before what it sees."""
    return v * (tick_s + REFLEX_LATENCY) + v * v / (2 * accel) + v * accel / (2 * jerk)
MAX_AVATAR = 64 * 1024       # bytes (data URI)
STALE_MOVE_M = 0.10          # a snapshot is stale once the robot moved this far / turned this much since
STALE_TURN_RAD = 0.35
STALE_AGE_S = 300.0

# Safety profiles (server side). An agent may lower values, never raise them; the human picks the profile.
PROFILES = {
    "cautious": {"max_speed": 0.15, "max_omega": 0.5, "max_accel": 0.2, "max_alpha": 0.8, "max_jerk": 0.8,
                 "max_ang_jerk": 3.0, "max_distance": 2.0, "max_rotation": 3.2},
    "normal": {"max_speed": 0.3, "max_omega": 0.8, "max_accel": 0.5, "max_alpha": 1.5, "max_jerk": 2.0,
               "max_ang_jerk": 6.0, "max_distance": 3.0, "max_rotation": 3.2},
}
# Explicit operator selection. Long moves require a checked curve, including straight lines.
PROFILES["survey"] = {**PROFILES["cautious"], "max_speed": .08, "max_distance": 8.0}
GOAL_OPTIONS = ("mode", "pos_tol", "heading_tol", "on_reach", "hold_band", "speed", "omega", "accel", "alpha",
                "jerk", "ang_jerk", "min_wheel_speed", "stall_s", "curve")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Snapshot:
    sid: str
    t: float                     # capture time (colour), this host's clock
    pose: Optional[tuple]        # base pose in the world at capture (estimator, interpolated)
    reset_id: Optional[float]
    jpeg: bytes
    depth: np.ndarray
    cam: G.Camera
    T_bc: Optional[np.ndarray]
    mode: str
    moving: bool
    T_bc_desc: Optional[np.ndarray] = None      # the camera pose as described (T_bc: with the session's correction)
    own_boxes: Optional[list] = None             # the arms' boxes (base frame) at capture: their points are the robot
    _cloud: Optional[G.Cloud] = None

    @property
    def cloud(self) -> G.Cloud:
        if self._cloud is None:
            self._cloud = G.Cloud(self.depth, self.cam, self.T_bc, self.pose)
            if self.own_boxes and self._cloud.p_b is not None:
                self._cloud.own = G.own_mask(self._cloud.p_b, self.own_boxes)
        return self._cloud


@dataclass
class GoalRec:
    gid: int                     # pose_servo goal id
    request: dict
    resolved: dict
    check: dict
    issued_by: str
    t: float
    result: Optional[dict] = None
    done: threading.Event = field(default_factory=threading.Event)


@dataclass(frozen=True)
class Persona:
    label: str
    memory: Optional[str] = None
    avatar: str = "🤖"


# Resource names come only from this registry, never from an HTTP parameter.
_PERSONA_DIR = resources.files(__package__).joinpath("personas")
PERSONAS = {
    "fresh": Persona("Fresh"),
    "Codex_Ink": Persona("Codex_Ink", "Codex_Ink.md", "data:image/svg+xml;base64," +
                         base64.b64encode(_PERSONA_DIR.joinpath("Codex_Ink.svg").read_bytes()).decode("ascii")),
}


class AgentNav:
    def __init__(self, pose_servo: str = "pose_servo", perception: str = "3d_perception",
                 estimator: str = "estimator", data_dir: str = DATA_DIR, profile: str = "cautious",
                 require_imu: bool = True, description: Optional[str] = "description", arm: Optional[str] = "arm",
                 swerve: Optional[str] = "swerve", cameras: Optional[dict] = None, arms: Optional[list] = None):
        """``arm``: the one arm node; ``arms``: several (a bimanual robot: arm_left, arm_right), the first the primary
        one that ``/arm/*`` and ``enable`` mean; each is ``/arms/{name}/*`` with its own lease held here (a list of
        instance names, or {name: target}))."""
        self.cameras = dict(CAMERAS if cameras is None else cameras)
        arm_targets = dict(arms) if isinstance(arms, dict) else {a: a for a in (arms if arms is not None else [arm]) if a}
        self.arm_names = list(arm_targets)
        self.targets = {"pose_servo": pose_servo, "perception": perception, "estimator": estimator,
                        "description": description, "arm": arm_targets[self.arm_names[0]] if self.arm_names else None,
                        "swerve": swerve}
        for a, t in arm_targets.items():
            self.targets[f"arm:{a}"] = t
        self.data_dir = data_dir
        self._persona_path = Path(data_dir) / "persona.txt"
        try:
            selected = self._persona_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            selected = "Codex_Ink"
        except (OSError, UnicodeError) as exc:
            log.warning("Cannot read persona, using Fresh: %s", exc)
            selected = "fresh"
        self.persona = selected if selected in PERSONAS else "fresh"
        self.events = EventLog()
        self.lock = threading.RLock()
        self.on_change = None                   # set by the server: wakes /events subscribers
        self.stop_ev = threading.Event()
        self.q: queue.Queue = queue.Queue(maxsize=5000)
        self.est = Upstream("estimator", estimator, "/stream", self.q, self.events) if estimator else None
        self.poses: deque = deque()             # (t, x, y, theta, reset_id)
        self.profile = profile
        self.require_imu = require_imu          # passed to pose_servo (False only for simulation)
        self.session: Optional[dict] = None
        self.turns: deque = deque(maxlen=KEEP_LOG)
        self.n_turn = 0
        self.snapshots: OrderedDict[str, Snapshot] = OrderedDict()
        self.images: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self.queries: dict[str, dict] = {}
        self.goals: dict[int, GoalRec] = {}
        self.memory = {"notes": [], "places": {}}
        self.latch: Optional[dict] = None       # human disable / e-stop: the agent cannot re-enable
        self.enabled_by: Optional[str] = None
        self.enabled_at = 0.0                   # monotonic s when our last /enable returned (watcher ignores older polls)
        self.caps: Optional[dict] = None
        self.enabled_profile = None
        self.reflex = {"force": True, "armed": False, "last": None, "blind": None, "stops": 0,
                       "margin": REFLEX_MARGIN, "tick_errors": 0, "failsafe_stops": 0}
        self._reflex_ok_t = 0.0          # monotonic: the last completed reflex check (or the start of the motion)
        self._ps_moving_last = False     # the last successful pose_servo poll said moving / braking
        self._failsafe_episode = False   # a fail-safe stop was sent for the current motion
        self.alignment = {"force": False, "deadzone_m": ALIGN_DEADZONE_M, "hysteresis_deg": ALIGN_HYSTERESIS_DEG,
                          "last": None}
        self.arm_states = {a: {"token": None, "lease_id": None, "heartbeat": 1.0, "enabled": False, "jams_seen": None,
                               "error": None} for a in (self.arm_names or ["arm"])}
        self.traj_limits = dict(TRAJ_DEFAULTS)    # the human's (POST /trajectory/limits)
        self._own_cache = (-1e9, [], [])          # (monotonic s, arm boxes in base, arms unread): _own_boxes
        self._arm_rot: dict = {}                # arm name -> its frame's rotation in the base frame (alignment)
        self.anomaly = {"checking": False, "ref": None, "push": None, "count": 0, "last": None}
        self._base_busy_t = 0.0                 # monotonic s the base was last driven (goal, braking, holding, stop)
        self._swerve_lease = (0.0, None)        # (monotonic s read, holder or None)
        self._ev_seen = 0                       # the agent's events cursor (turn number at its last reply)
        self._reflex_tick_s = 1.0 / REFLEX_HZ      # measured interval between reflex checks (EMA)
        self.geom_corr = _zero_corr()           # session placement corrections (display / perception only)
        self._n_snap = self._n_img = self._n_q = 0
        self._ps_status = None
        self._threads = [threading.Thread(target=self._read_poses, name="poses", daemon=True),
                         threading.Thread(target=self._watch, name="watch", daemon=True),
                         threading.Thread(target=self._reflex_loop, name="reflex", daemon=True),
                         threading.Thread(target=self._arm_loop, name="arm", daemon=True)]

    # -- clients ------------------------------------------------------------------------------

    # -- the arms: one lease state per arm node; the primary (the first) under the one-arm names --------------

    @property
    def arm(self) -> dict:
        """The primary arm's lease state."""
        return self.arm_states[next(iter(self.arm_states))]

    def _arm_name(self, arm: Optional[str]) -> str:
        if arm is None:
            return next(iter(self.arm_states))
        if arm not in self.arm_states:
            raise RequestError(404, f"no arm {arm!r} (arms: {', '.join(self.arm_names) or 'none'})")
        return arm

    def _arm_key(self, arm: Optional[str]) -> str:
        """The targets key of an arm: ``arm`` for the primary, ``arm:<name>`` for the others."""
        name = self._arm_name(arm)
        return "arm" if name == next(iter(self.arm_states)) else f"arm:{name}"

    def _arm_label(self, arm: Optional[str]) -> str:
        """How replies name an arm: ``arm`` on a one-arm robot, else its name (the primary's too)."""
        return "arm" if len(self.arm_names) <= 1 else self._arm_name(arm)

    def _client(self, key: str, timeout: float = 5.0) -> NodeClient:
        t = self.targets.get(key)
        if not t:
            raise RequestError(503, f"no {key} node configured")
        return NodeClient(t, timeout=timeout)

    def _call(self, key: str, method: str, path: str, body=None, timeout: float = 5.0, **params):
        try:
            with self._client(key, timeout) as c:
                return c.get(path, **params) if method == "GET" else c.post(path, body if body is not None else {}, **params)
        except NodeError as e:
            raise RequestError(e.status if e.status < 500 else 502, f"{key}: {e.detail}")
        except RequestError:
            raise
        except Exception as e:
            raise RequestError(503, f"{key} unreachable: {type(e).__name__}: {e}")

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self):
        if self.est is not None:
            self.est.start()
        for t in self._threads:
            t.start()
        self.events.add("agent_interface started")

    def close(self):
        self.stop_ev.set()
        if self.est is not None:
            self.est.stop.set()

    # -- poses --------------------------------------------------------------------------------

    def _read_poses(self):
        while not self.stop_ev.is_set():
            try:
                _, rows, offset = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            names = rows.dtype.names
            with self.lock:
                for r in rows:
                    rid = float(r["reset_id"]) if "reset_id" in names else 0.0
                    if self.poses and self.poses[-1][4] != rid:
                        self.poses.clear()
                        self._robot_turn("estimator reset: the world frame moved; snapshot-relative goals and "
                                         "places from before are no longer valid", level="warn",
                                         source="estimator")
                    self.poses.append((float(r["t"]) - offset, float(r["x"]), float(r["y"]), float(r["theta"]), rid))
                while self.poses and self.poses[-1][0] - self.poses[0][0] > POSE_HISTORY_S:
                    self.poses.popleft()

    def pose_at(self, t: float) -> Optional[tuple]:
        """(x, y, theta, reset_id) interpolated at time t (None if not covered within 0.2 s)."""
        with self.lock:
            P = list(self.poses)
        if not P:
            return None
        ts = [p[0] for p in P]
        i = bisect.bisect_left(ts, t)
        if i == 0:
            return P[0][1:] if ts[0] - t < 0.2 else None
        if i == len(P):
            return P[-1][1:] if t - ts[-1] < 0.2 else None
        a, b = P[i - 1], P[i]
        f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
        return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]), b[4])

    def pose_now(self) -> Optional[tuple]:
        with self.lock:
            p = self.poses[-1] if self.poses else None
        if p is None or time.monotonic() - p[0] > 0.5:
            return None
        return p[1:]

    # -- dialogue log ---------------------------------------------------------------------------

    def _session_dir(self) -> Optional[str]:
        if self.session is None:
            return None
        d = os.path.join(self.data_dir, self.session["id"])
        os.makedirs(os.path.join(d, "thumbs"), exist_ok=True)
        return d

    def turn(self, actor: str, kind: str, request: dict, reply: dict, comment: str = "",
             images: Optional[list] = None, level: str = "info") -> dict:
        """Log one exchange (caller request + robot reply); thumbnails of its images are stored."""
        with self.lock:
            self.n_turn += 1
            t = {"n": self.n_turn, "session": (self.session or {}).get("id"), "t": time.monotonic(), "wall": time.time(),
                 "actor": actor, "kind": kind,
                 "request": request, "reply": reply, "comment": comment or "", "images": images or [],
                 "level": level}
            d = self._session_dir()
            if d:
                thumbs = []
                for name in t["images"]:
                    img = self.images.get(name)
                    if img is not None and img[1] == "image/jpeg" or (img is not None and img[1] == "image/png"):
                        fn = f"{self.n_turn:05d}_{name.split('.')[0]}.jpg"
                        try:
                            with open(os.path.join(d, "thumbs", fn), "wb") as f:
                                f.write(G.thumbnail(_as_jpeg(img), 320))
                            thumbs.append(fn)
                        except Exception as e:      # never let logging break a call
                            log.warning("thumbnail: %s", e)
                t["thumbs"] = thumbs
                with open(os.path.join(d, "log.jsonl"), "a") as f:
                    f.write(json.dumps(t, default=_json_default) + "\n")
            self.turns.append(t)
        if self.on_change:
            self.on_change()
        return t

    def _robot_turn(self, msg: str, level: str = "info", source: str = "agent_interface", **data):
        self.turn("robot", "event", {}, {"message": msg, "source": source, **data}, level=level)

    def since_last_call(self) -> list:
        """The robot's events (robot turns of this session) since the agent's previous reply, oldest first; moves the
        agent's cursor. Only agents' replies carry them (the page reads the transcript)."""
        with self.lock:
            sid = (self.session or {}).get("id")
            new = [t for t in self.turns if t["n"] > self._ev_seen and t["actor"] == "robot" and t.get("session") == sid]
            self._ev_seen = self.n_turn
        now = time.monotonic()
        out = []
        for t in new:
            r = dict(t["reply"])
            msg, src = r.pop("message", ""), r.pop("source", "agent_interface")
            out.append({"n": t["n"], "wall": round(t["wall"], 3), "age_s": round(now - t["t"], 2), "source": src,
                        "level": t["level"], "message": msg, "data": r})
        return out

    def store_image(self, data: bytes, kind: str, ext: str) -> str:
        with self.lock:
            self._n_img += 1
            name = f"{kind}-{self._n_img}.{ext}"
            self.images[name] = (data, "image/png" if ext == "png" else "image/jpeg")
            while len(self.images) > KEEP_IMAGES:
                self.images.popitem(last=False)
            return name

    # -- view: a camera's latest frame, as it is -----------------------------------------------------

    def view(self, actor: str = "agent", camera: str = "camera", comment: str = "") -> dict:
        """The selected camera node's latest colour frame, as the JPEG it serves (no capture, registration or
        overlay), base64 in the reply. Logged as a turn with the image."""
        target = self.cameras.get(camera)
        if target is None:
            raise RequestError(422, f"unknown camera {camera!r}; cameras: {', '.join(self.cameras) or 'none'}")
        try:
            with NodeClient(target, timeout=VIEW_TIMEOUT) as c:
                r = c.http.get("/snapshot/color", params={"format": "jpg"})
        except Exception as e:
            raise RequestError(503, f"{camera} unreachable: {type(e).__name__}: {e}")
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise RequestError(r.status_code if r.status_code < 500 else 502, f"{camera}: {detail}")
        h = json.loads(r.headers.get("x-frame-header") or "{}")
        t_cap = h.get("t_capture")
        age = time.monotonic() - t_cap if isinstance(t_cap, (int, float)) else None
        warnings = []
        if h.get("covered"):
            warnings.append("the camera is covered (a cover lock): the image is blank")
        name = self.store_image(r.content, f"view-{camera}", "jpg")
        meta = {"camera": camera, "media_type": "image/jpeg", "url": f"images/{name}",
                "image_size": [h.get("width"), h.get("height")], "seq": h.get("seq"),
                "age_s": round(age, 3) if age is not None and 0 <= age < 3600 else None,
                "covered": bool(h.get("covered")), "warnings": warnings}
        self.turn(actor, "view", {"camera": camera}, meta, comment, [name], level="warn" if warnings else "info")
        return {**meta, "image": base64.b64encode(r.content).decode("ascii")}

    # -- session / ownership ----------------------------------------------------------------------

    def persona_info(self) -> dict:
        name = self.persona
        selected = PERSONAS[name]
        return {"active": name, "choices": {k: p.label for k, p in PERSONAS.items()},
                "avatar": selected.avatar, "memory": "memory/persona.md" if selected.memory else None}

    def field_memory(self) -> Optional[str]:
        filename = PERSONAS[self.persona].memory
        return _PERSONA_DIR.joinpath(filename).read_text(encoding="utf-8") if filename else None

    def set_persona(self, name: str) -> dict:
        if name not in PERSONAS:
            raise RequestError(422, f"unknown persona, choose from {list(PERSONAS)}")
        with self.lock:
            self._persona_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._persona_path.with_suffix(".tmp")
            tmp.write_text(name + "\n", encoding="utf-8")
            tmp.replace(self._persona_path)
            self.persona = name
            info = self.persona_info()
            self.turn("human", "persona", {"name": name}, info)
            return info

    def open_session(self, agent: str, avatar: str = "", comment: str = "", actor: str = "agent") -> dict:
        if avatar.startswith("data:") and (not avatar.startswith("data:image/") or "," not in avatar):
            raise ValueError("avatar must be an image data URI")
        if avatar.startswith("data:") and len(avatar.encode("utf-8")) > MAX_AVATAR:
            raise ValueError(f"avatar data URI larger than {MAX_AVATAR} bytes")
        if not avatar.startswith("data:") and len(avatar) > 16:
            raise ValueError("avatar: an emoji / short text (<= 16 chars) or a data:image URI")
        with self.lock:
            if self.session is not None:
                self.close_session("replaced by a new session", actor)
            # Rapid trials must never append turns to an earlier session in the same second.
            stamp = sid = time.strftime("%Y%m%d-%H%M%S")
            suffix = 0
            while (Path(self.data_dir) / sid).exists():
                suffix += 1
                sid = f"{stamp}-{suffix:04d}"
            self.session = {"id": sid, "agent": agent or "agent", "avatar": avatar or PERSONAS[self.persona].avatar, "started": time.time(),
                            "profile": self.profile, "persona": self.persona}
            self.memory = {"notes": [], "places": {}}
            self.geom_corr = _zero_corr()
            self.goals.clear()
            self.snapshots.clear()          # snapshots and queries belong to one session: a new session's checks
            self.queries.clear()            # never use an earlier session's views (the arm may have moved since)
            self._n_snap = self._n_q = self._n_zoom = 0     # and its ids start again at s1, q1, z1
            d = self._session_dir()
            with open(os.path.join(d, "session.json"), "w") as f:
                json.dump(self.session, f)
        out = {"session": self.session, "profile": self.profile, "caps": PROFILES[self.profile],
               "guide": "guide.md", "robot": "GET robot (body, camera pose and field of view, blind zone, diagram)"}
        try:
            c = self.describe_robot(actor, log_turn=False)["camera"]
            out["camera_summary"] = (f"camera {c.get('height_m')} m up, pitched {c.get('pitch_down_deg')}° down, "
                                     f"fov {c.get('hfov_deg')}°x{c.get('vfov_deg')}°, nearest visible floor "
                                     f"{c.get('nearest_visible_floor_m')} m from the base centre")
        except Exception:
            pass
        self.turn(actor, "session", {"agent": agent, "avatar": avatar[:16]}, out, comment)
        return out

    def close_session(self, reason: str = "closed", actor: str = "agent", comment: str = "") -> dict:
        with self.lock:
            s = self.session
        if s is None:
            return {"closed": False}
        if self.enabled_by is not None:
            self.disable(actor, comment="session closed")
        self.turn(actor, "session_end", {"reason": reason}, {"closed": s["id"]}, comment)
        with self.lock:
            try:
                with open(os.path.join(self.data_dir, s["id"], "session.json"), "w") as f:
                    json.dump({**s, "ended": time.time(), "turns": sum(1 for t in self.turns if t.get("session") == s["id"])}, f)
            except OSError as e:
                log.warning("session.json: %s", e)
            self.session = None
            self.snapshots.clear()
            self.queries.clear()
        return {"closed": s["id"]}

    def _need_session(self, actor: str):
        if actor == "agent" and self.session is None:
            raise RequestError(409, "open a session first: POST /session {agent, avatar}")

    def enable(self, actor: str, caps: Optional[dict] = None, comment: str = "", base: bool = True,
               arm: bool = True) -> dict:
        """Enable the base (pose_servo + the swerve lease, with the caps) and the arm (this node takes its lease and
        enables it: it floats until a move engages it). `base` / `arm` false: leave that part as it is."""
        self._need_session(actor)
        if self.latch is not None and actor != "human":
            raise RequestError(423, f"held by the human operator ({self.latch['why']}); ask them to release it")
        if not (base or arm):
            raise ValueError("nothing to enable: base and arm both false")
        name = (self.session or {}).get("agent", "human") if actor == "agent" else "human"
        reply = {"enabled": True}
        if base:
            reply.update(self._enable_base(actor, caps, name))
        if arm:
            arms = {}
            for a in (self.arm_names[1:] if len(self.arm_names) > 1 else []):    # the others first, the primary last
                try:
                    out = self._arm_enable(name, a)
                    arms[a] = {"enabled": True, "state": out.get("state"), "lease_id": self.arm_states[a]["lease_id"]}
                except RequestError as e:
                    arms[a] = {"enabled": False, "error": str(e)}
            try:
                out = self._arm_enable(name)
                reply["arm"] = {"enabled": True, "state": out.get("state"), "lease_id": self.arm["lease_id"]}
            except RequestError as e:
                reply["arm"] = {"enabled": False, "error": str(e)}
            if arms:
                reply["arms"] = {self.arm_names[0]: reply["arm"], **arms}
        if actor == "human":
            with self.lock:
                self.latch = None
        level = "warn" if arm and not reply["arm"]["enabled"] else "info"
        self.turn(actor, "enable", {"caps": caps or {}, "base": base, "arm": arm}, reply, comment, level=level)
        return reply

    def _enable_base(self, actor: str, caps: Optional[dict], name: str) -> dict:
        profile = self.profile
        base = PROFILES[profile]
        cfg = dict(base)
        for k, v in (caps or {}).items():
            if k not in base:
                raise ValueError(f"unknown cap {k!r}; caps: {sorted(base)}")
            if v is None:
                continue
            if not (0 < float(v) <= base[k]):
                raise ValueError(f"{k} must be within (0, {base[k]}] (profile {self.profile!r}; only the human can raise it)")
            cfg[k] = float(v)
        ps = self._call("pose_servo", "GET", "/state")
        adopted = None
        if ps.get("enabled"):
            holder = ps.get("holder") or ""
            if not holder.startswith("agent_interface: "):
                raise RequestError(409, f"pose_servo is enabled by {holder!r} (not agent_interface): they must disable it first")
            if ps.get("status") not in ("idle", "holding"):
                raise RequestError(409, f"pose_servo is {ps.get('status')} under {holder!r}: stop it first")
            self._call("pose_servo", "POST", "/disable", {})     # idle: re-enable with this caller's caps
            adopted = holder
        out = self._call("pose_servo", "POST", "/enable", {"client": f"agent_interface: {name}",
                                                           "config": {**cfg, "require_imu": self.require_imu}}, timeout=8)
        with self.lock:
            self.enabled_by, self.caps, self.enabled_profile = actor, cfg, profile
            self.enabled_at = time.monotonic()
        reply = {"base": True, "profile": self.profile, "caps": cfg}
        if adopted:
            reply["adopted"] = f"pose_servo was already enabled by {adopted!r} (idle): re-enabled with these caps"
        reply["pose_servo"] = out.get("config")
        return reply

    def disable(self, actor: str, comment: str = "") -> dict:
        """Disable the base (pose_servo, no braking) and the arm (disabled, lease released)."""
        arm_err = None
        try:
            self._call("pose_servo", "POST", "/disable", {})
        finally:
            with self.lock:
                self.enabled_by = None
                if actor == "human":
                    self.latch = {"why": "disabled on the page", "t": time.time()}
            errs = {}
            for a in (self.arm_names or [None]):          # every arm (a bimanual robot: both)
                e = self._arm_release(a)
                if e:
                    errs[a] = e
            first = self.arm_names[0] if self.arm_names else None
            arm_err = errs.get(first) or next((f"{a}: {e}" for a, e in errs.items()), None)
        reply = {"enabled": False, "latched": self.latch is not None}
        if arm_err:
            reply["arm_error"] = arm_err
        if len(self.arm_names) > 1:                       # each arm's part: motors off, lease released
            reply["arms"] = {a: {"enabled": False, **({"error": errs[a]} if a in errs else {})} for a in self.arm_names}
        self.turn(actor, "disable", {}, reply, comment, level="warn" if arm_err else "info")
        return reply

    def release(self, comment: str = "") -> dict:
        with self.lock:
            was, self.latch = self.latch, None
        self.turn("human", "release", {}, {"released": was is not None}, comment)
        return {"released": was is not None}

    def stop(self, actor: str, comment: str = "") -> dict:
        self._base_busy_t = time.monotonic()
        out = self._call("pose_servo", "POST", "/stop", {})
        self.turn(actor, "stop", {}, out, comment)
        return out

    def estop(self, actor: str, reason: str = "", comment: str = "") -> dict:
        """Every target is e-stopped independently: one that is down or fails must not keep the e-stop from the
        others (pose_servo being down used to skip the arm). The base: through pose_servo (it forwards to the swerve
        and disables itself); if that did not reach the swerve, the swerve directly."""
        try:
            out = self._call("pose_servo", "POST", "/estop", {"reason": f"agent ({actor}): {reason}", "source": actor},
                             timeout=2)
        except RequestError as e:
            out = {"forwarded": False, "error": str(e)}
        if not out.get("forwarded"):
            try:
                self._call("swerve", "POST", "/estop", {"reason": f"agent_interface ({actor}): {reason}",
                                                        "source": actor}, timeout=1)
                out = {**out, "forwarded": True, "swerve_direct": True}
            except RequestError as e:
                out = {**out, "swerve_error": str(e)}
        with self.lock:
            self.enabled_by = None
            if actor == "human":
                self.latch = {"why": "e-stop from the page", "t": time.time()}
        for i, name in enumerate(self.arm_names):  # every arm (anyone may; it latches there until its holder clears it)
            try:
                a = self._arm_call("POST", "/estop", {"reason": f"agent_interface ({actor}): {reason}", "source": actor},
                                   timeout=2, arm=name)
                res = {"latched": bool(a.get("latched"))}
            except RequestError as e:
                res = {"latched": False, "error": str(e)}
            self._arm_forget(name)
            if i == 0:
                out = {**out, "arm": res}
            else:
                out = {**out, "arms": {**out.get("arms", {self.arm_names[0]: out["arm"]}), name: res}}
        self.turn(actor, "estop", {"reason": reason}, out, comment, level="warn")
        return out

    # -- robot description (read-only) --------------------------------------------------------------

    def describe_robot(self, actor: str = "agent", comment: str = "", log_turn: bool = True) -> dict:
        """The body, the camera (where it is, where it points, what it sees), frames and limits."""
        from ..swerve.constants import MODULES
        from ..pose_servo.planner import STEER_RATE_MAX, WHEEL_SPEED_MAX
        cal = self._call("perception", "GET", "/calibration")
        desc, desc_err = None, None
        try:
            desc = self._call("description", "GET", "/description", timeout=3)
        except RequestError as e:
            desc_err = str(e)
        wheels = (desc or {}).get("robot", {}).get("modules") or [{"name": m.name, "x": m.x, "y": m.y} for m in MODULES]
        T_bc = np.array(cal["base_to_color"]) if cal.get("base_to_color") else None
        camera = {"calibrated": T_bc is not None}
        img = None
        if T_bc is not None:
            cam = G.Camera.from_color(cal["color"], cal["color"]["width"] // 2, cal["color"]["height"] // 2)
            facts = G.camera_facts(cam, T_bc)
            img = self.store_image(G.robot_diagram(cam, T_bc, wheels, facts), "robot", "png")
            camera.update({k: v for k, v in facts.items() if not k.startswith("_")})
            camera["base_to_color"] = [[round(float(v), 6) for v in row] for row in T_bc]
        dc = ((desc or {}).get("cameras") or {}).get("camera") or {}
        if dc:
            camera["calibration"] = {"source": dc.get("from"), "serial": dc.get("serial")}
        caps = self.caps or PROFILES[self.profile]
        out = {
            "frames": {
                "base": "floor level at the centre of the wheels; x forward, y left, z up (m); angles CCW from x",
                "world": "the estimator's frame: the base pose at its last reset; drifts slowly (odometry + IMU heading)",
                "image": f"colour pixels (u right, v down), {cal['color']['width']}x{cal['color']['height']}, origin top left",
                "color_optical": "x right, y down, z forward (m), at the camera",
                "snapshot:<id>": "the base frame at that snapshot's capture time",
            },
            "body": {"footprint_m": [round(2 * G.HALF, 3), round(2 * G.HALF, 3)], "shape": "square, centred on the base origin",
                     "drive": "swerve (holonomic): it can translate in any direction while turning, and turn in place",
                     "wheels": [{"name": w["name"], "x": round(w["x"], 4), "y": round(w["y"], 4)} for w in wheels],
                     "turn_in_place_sweep_radius_m": round(math.hypot(G.HALF, G.HALF), 3),
                     "height_note": self._height_note()},
            "camera": camera,
            "limits": {"profile": self.profile, "caps": caps, "wheel_speed_max_m_s": WHEEL_SPEED_MAX,
                       "steer_rate_max_rad_s": round(STEER_RATE_MAX, 3)},
            "sensing_notes": [
                "only the forward camera: nothing beside or behind the robot is seen; turn to look",
                "depth is weak on glass, mirrors, black / shiny surfaces and thin legs or cables",
                "the stop reflex sees only what the camera sees, beyond the blind zone",
            ],
            "diagram": f"images/{img}" if img else None,
        }
        if desc_err:
            out["warnings"] = [f"description node unavailable ({desc_err}); body from built-in constants"]
        if log_turn:
            self.turn(actor, "robot", {}, {k: out[k] for k in ("body", "camera", "diagram")}, comment, [img] if img else [])
        return out

    def _height_note(self) -> str:
        if len(self.arm_names) > 1:
            return (f"low base (top surface 0.22 m) with {len(self.arm_names)} arms ({', '.join(self.arm_names)}) on "
                    "a raised mount; their grippers can reach past the front: GET /arms/{name}/geometry gives where "
                    "each is, and /plan/check draws them all")
        return ("low base (top surface 0.22 m) with a camera mast (the tallest part); the arm stands on the "
                "front-right corner and its gripper can reach past the front: the arm node's GET /geometry gives where "
                "it is, and /plan/check draws it")

    # -- perception (read-only) -------------------------------------------------------------------

    def look(self, actor: str, scale: Optional[float] = None, grid=False, settle: bool = False,
             comment: str = "", observe: bool = False) -> dict:
        """grid: False | True (100 px) | {"step": px, "values": x|y|z|range|xyz}."""
        gspec = None if not grid else ({} if grid is True else dict(grid))
        self._need_session(actor)
        if settle:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and self._servo_moving():
                time.sleep(0.1)
        cal = self._call("perception", "GET", "/calibration")
        restore = None
        if scale is not None:
            if not (0.25 <= scale <= 1.0):
                raise ValueError("scale must be within [0.25, 1.0] (1.0 = depth at 1280x720)")
            cur = self._call("perception", "GET", "/settings").get("scale")
            if cur is not None and abs(cur - scale) > 1e-6:
                self._call("perception", "POST", "/settings", {"scale": scale})
                restore = cur
        try:
            want_w = None if scale is None else int(round(cal["color"]["width"] * scale))
            h, payload = self._frame(cal, want_w=want_w, observe=observe)
        finally:
            if restore is not None:
                try:
                    self._call("perception", "POST", "/settings", {"scale": restore})
                except RequestError as e:
                    self.events.add(f"could not restore 3d_perception scale {restore}: {e}", "warn")
        c, d = h["color"], h["depth"]
        jpeg = payload[c["offset"]: c["offset"] + c["len"]]
        if d.get("offset") is None:
            raise RequestError(503, f"3d_perception gave no depth (mode {h.get('mode')})")
        depth = np.frombuffer(payload, "<u2", d["width"] * d["height"], d["offset"]).reshape(d["height"], d["width"]).copy()
        cam = G.Camera.from_color(cal["color"], d["width"], d["height"])
        T_desc = np.array(cal["base_to_color"]) if cal.get("base_to_color") else None
        T_bc = self.corrected("camera", T_desc)
        p = self.pose_at(h["t_color"])
        moving = self._servo_moving()
        own, own_missing = self._own_boxes(max_age=0.0)
        with self.lock:
            self._n_snap += 1
            sid = f"s{self._n_snap}"
            snap = Snapshot(sid, h["t_color"], p[:3] if p else None, p[3] if p else None, jpeg, depth, cam, T_bc,
                            h.get("mode", "?"), moving, T_desc, own)
            self.snapshots[sid] = snap
            while len(self.snapshots) > KEEP_SNAPSHOTS:
                self.snapshots.popitem(last=False)
        ginfo = None
        if gspec is not None:
            gj, ginfo = G.view_image(jpeg, step=gspec.get("step") or 100, values=gspec.get("values"), cloud=snap.cloud,
                                     label=sid)
            img = self.store_image(gj, sid, "jpg")
        else:
            img = self.store_image(jpeg, sid, "jpg")
        bev = self.store_image(G.bev_image(snap.cloud, label=f"{sid} BEV (base frame, 0.5 m grid)"), sid + "_bev", "png")
        warnings = []
        if T_bc is None:
            warnings.append("camera pose in base not calibrated: no base/world coordinates")
        if p is None:
            warnings.append("no estimator pose at capture: no world coordinates, no snapshot-frame goals")
        if moving:
            warnings.append("the robot was moving (motion-compensated registration; geometry less exact)")
        if self._corr_active("camera"):
            warnings.append("session camera correction active (GET /session/geometry): base/world coordinates use it")
        if own_missing:
            warnings.append(f"no geometry from {', '.join(own_missing)}: its points count as obstacles in checks")
        out = {"snapshot": sid, "image": f"images/{img}", "bev": f"images/{bev}",
               "image_size": [cam.color_w, cam.color_h], "depth_size": [cam.width, cam.height],
               "pose_world": None if p is None else [round(v, 4) for v in p[:3]], "mode": snap.mode,
               "depth_fraction": round(float((depth > 0).mean()), 3), "moving": moving, "warnings": warnings,
               "grid_image": f"images/{sid}/grid.jpg"}
        if observe:
            if "observations" in h:
                out["observations"] = h["observations"]
                if self._corr_active("camera"):
                    warnings.append("observations use description geometry without session camera correction")
            else:
                warnings.append("no observations returned by 3d_perception")
        if ginfo and ginfo.get("values"):
            out["grid"] = ginfo
        self.turn(actor, "look", {"scale": scale, "grid": grid, "settle": settle}, out, comment, [img, bev])
        return out

    def zoom(self, actor: str, snapshot: Optional[str], box: Optional[list], step: Optional[int] = None,
             values: Optional[str] = None, comment: str = "") -> dict:
        """A held snapshot (no new capture), or the crop ``box`` of it enlarged, with a grid labelled in the
        full image's pixels and optionally depth values (base frame) at its intersections."""
        self._need_session(actor)
        s = self.snapshot(snapshot)
        if box is not None and len(box) != 4:
            raise ValueError("box: [u0, v0, u1, v1] in colour pixels")
        with self.lock:
            self._n_zoom = getattr(self, "_n_zoom", 0) + 1
            zid = f"z{self._n_zoom}"
        jpg, info = G.view_image(s.jpeg, box=box, step=step, values=values, cloud=s.cloud,
                                 label=f"{zid} on {s.sid}" + (f" · {values} (m, base) at the dots" if values else ""))
        img = self.store_image(jpg, zid, "jpg")
        out = {"zoom": zid, "snapshot": s.sid, "image": f"images/{img}", **info,
               "note": "grid labels are the full image's pixel coordinates: use them as they are in queries on "
                       f"{s.sid}" + ("; samples: base-frame points (median of the depth around each intersection, "
                                     "null where there is none)" if values else "")
                       + ("; values use the session camera correction" if values and self._corr_active("camera") else "")}
        self.turn(actor, "zoom", {"snapshot": s.sid, "box": box, "step": step, "values": values},
                  {k: v for k, v in out.items() if k != "samples"}, comment, [img])
        return out

    def _frame(self, cal, want_w=None, observe=False):
        deadline = time.monotonic() + 6
        while True:
            try:
                with self._client("perception", 8) as c:
                    for h, payload, _ in c.records("/frame", max_age=0.3, timeout=3, observe=observe):
                        if h.get("type") == "fused":
                            if want_w is None or h["depth"]["width"] == want_w:
                                return h, payload
                            break
            except NodeError as e:
                raise RequestError(502, f"3d_perception: {e.detail}")
            except Exception as e:
                raise RequestError(503, f"3d_perception unreachable: {type(e).__name__}: {e}")
            if time.monotonic() > deadline:
                raise RequestError(504, "3d_perception did not deliver a frame at the requested scale")
            time.sleep(0.1)

    def snapshot(self, sid: Optional[str]) -> Snapshot:
        with self.lock:
            if sid is None:
                if not self.snapshots:
                    raise RequestError(409, "no snapshot in this session yet: POST /look")
                return next(reversed(self.snapshots.values()))
            s = self.snapshots.get(sid)
        if s is None:
            raise RequestError(404, f"snapshot {sid!r} unknown, expired (the last {KEEP_SNAPSHOTS} are kept) or from another session")
        return s

    def grid_image(self, sid: str) -> bytes:
        s = self.snapshot(sid)
        return G.view_image(s.jpeg, step=100, label=sid)[0]

    def query(self, actor: str, kind: str, snapshot: Optional[str], select: Optional[dict], exclude: list,
              comment: str = "", points: Optional[list] = None) -> dict:
        self._need_session(actor)
        s = self.snapshot(snapshot)
        if select is None and not (kind == "line" and points):
            raise ValueError("give a selection (or, for a line, 'points')")
        if select is not None:
            G.check_shape(select, s.cam)
        for e in exclude or []:
            G.check_shape(e, s.cam)
        mask = G.selection_mask(select, exclude, s.cam) if select is not None else None
        plane = line = None
        if kind == "region":
            res = G.region_stats(s.cloud, mask)
        elif kind == "plane":
            res = G.fit_plane(s.cloud, mask)
            plane = res
        elif kind == "line":
            res = G.fit_line(s.cloud, mask, points_px=points if select is None else None)
            line = res
        else:
            raise ValueError(kind)
        inl = res.pop("_inlier_mask", None)
        res.pop("_ends_base", None)
        with self.lock:
            self._n_q += 1
            qid = f"q{self._n_q}"
        shapes = ([(select, G.SEL_COLOR)] if select is not None else
                  [({"point": p}, G.SEL_COLOR) for p in points or []]) + [(e, G.WARN_COLOR) for e in exclude or []]
        ov = self.store_image(G.overlay_image(s.jpeg, shapes=shapes, plane=plane, cam=s.cam, T_bc=s.T_bc, line=line,
                                              label=f"{qid} {kind} on {s.sid}"), qid, "jpg")
        bev = self.store_image(G.bev_image(s.cloud, selection=mask, plane=plane, line=line,
                                           label=f"{qid} {kind}: selection outlined (magenta)"), qid + "_bev", "png")
        out = {"query": qid, "kind": kind, "snapshot": s.sid, **res, "overlay": f"images/{ov}", "bev": f"images/{bev}"}
        with self.lock:
            self.queries[qid] = {"snapshot": s.sid, "kind": kind, "select": select, "exclude": exclude, "result": res}
        self.turn(actor, f"query_{kind}", {"snapshot": s.sid, "select": select, "exclude": exclude,
                                            **({"points": points} if points else {})}, out, comment,
                  [ov, bev], level="warn" if (res.get("warning") or res.get("warnings")) else "info")
        return out

    # -- planning (read-only) ---------------------------------------------------------------------

    def resolve(self, frame: str, x: float, y: float, theta: float) -> dict:
        """A goal in some frame -> world pose + the literal turn from the current pose."""
        now = self.pose_now()
        if now is None:
            raise RequestError(503, "no current estimator pose")
        cx, cy, cth, crid = now
        if frame == "local":
            c, s = math.cos(cth), math.sin(cth)
            g = (cx + c * x - s * y, cy + s * x + c * y, cth + theta)
        elif frame == "global":
            g = (x, y, cth + wrap(theta - cth))
        elif frame.startswith("snapshot:"):
            snap = self.snapshot(frame.split(":", 1)[1])
            if snap.pose is None:
                raise RequestError(409, f"{snap.sid} has no pose (no estimator at capture)")
            if snap.reset_id != crid:
                raise RequestError(409, f"the estimator was reset since {snap.sid}: its frame is gone")
            px, py, pth = snap.pose
            c, s = math.cos(pth), math.sin(pth)
            g = (px + c * x - s * y, py + s * x + c * y, pth + theta)
        elif frame.startswith("place:"):
            name = frame.split(":", 1)[1]
            pl = self.memory["places"].get(name)
            if pl is None:
                raise RequestError(404, f"no place {name!r}")
            if pl["reset_id"] != crid:
                raise RequestError(409, f"place {name!r} was saved before an estimator reset")
            g = (pl["x"], pl["y"], cth + wrap(pl["theta"] - cth) if pl.get("theta") is not None else cth)
        else:
            raise ValueError("frame: local | global | snapshot:<id> | place:<name>")
        lc, ls = math.cos(cth), math.sin(cth)
        dx, dy = g[0] - cx, g[1] - cy
        local = (lc * dx + ls * dy, -ls * dx + lc * dy, g[2] - cth)
        return {"world": [round(v, 4) for v in g], "local": [round(v, 4) for v in local],
                "from_world": [round(v, 4) for v in (cx, cy, cth)], "distance": round(math.hypot(dx, dy), 4)}

    def _check(self, resolved: dict, snapshot: Optional[str],
                also_use: Optional[list] = None, curve=None) -> tuple[dict, Optional[Snapshot]]:
        """Path check against the given (or latest) snapshot alone, or combined with the snapshots
        ``also_use`` names (same world frame; coverage and obstacles from all of them). Never others by
        default: an older view may hold the arm, or the scene, where it no longer is. STALE only when the
        robot moved since that snapshot, or it is minutes old: agents take their time between a look and a
        goal."""
        try:
            s = self.snapshot(snapshot)
        except RequestError:
            return {"checked": False, "warnings": ["UNCHECKED: no snapshot to check the path against (POST /look)"]}, None
        recent = []
        if also_use:
            for sid in also_use:
                o = self.snapshot(sid)
                if o is s:
                    continue
                if o.pose is None or o.reset_id != s.reset_id:
                    raise RequestError(409, f"{sid} is not in {s.sid}'s world frame (no pose, or the estimator was "
                                            "reset since): it can't be combined")
                recent.append(o)
        chk = G.path_check(s.cloud, tuple(resolved["from_world"]), tuple(resolved["world"]),
                           others=[o.cloud for o in recent], curve=curve)
        chk["against_snapshot"] = s.sid
        chk["also_used"] = [o.sid for o in recent]
        by_cloud = {id(o.cloud): o for o in [s, *recent]}
        chk["_masks"] = [(by_cloud[id(c)], m) for c, m in chk.get("_masks", []) if id(c) in by_cloud]
        if chk.get("checked") and chk.get("obstacle_points_in_path"):
            chk["obstacles_by_snapshot"] = {o.sid: int(m.sum()) for o, m in chk["_masks"] if m.any()}
        age = time.monotonic() - s.t
        chk["snapshot_age_s"] = round(age, 1)
        now = self.pose_now()
        if s.pose is not None and now is not None:
            moved = math.hypot(now[0] - s.pose[0], now[1] - s.pose[1])
            turned = abs(now[2] - s.pose[2])
            chk["moved_since_snapshot"] = {"m": round(moved, 3), "rad": round(turned, 3)}
            if moved > STALE_MOVE_M or turned > STALE_TURN_RAD:
                chk.setdefault("warnings", []).append(
                    f"STALE: the robot moved {moved:.2f} m / {turned:.2f} rad since {s.sid}; look again before trusting it")
        if age > STALE_AGE_S:
            chk.setdefault("warnings", []).append(f"STALE: {s.sid} is {age / 60:.0f} min old; the scene may have changed")
        return chk, s

    def _check_images(self, chk: dict, s: Optional[Snapshot], resolved: dict, tag: str) -> list:
        if s is None or not chk.get("checked"):
            return []
        px, py, pth = s.pose
        gx, gy, gth = resolved["world"]
        c, sn = math.cos(pth), math.sin(pth)
        gb = (c * (gx - px) + sn * (gy - py), -sn * (gx - px) + c * (gy - py), gth - pth)
        bev = self.store_image(G.bev_image(s.cloud, path=chk, goal_base=gb,
                                           label=f"{tag}: path check on {s.sid} (green clear, red blocked, grey unseen)"),
                               tag + "_bev", "png")
        out = [bev]
        masks = {}
        for o, m in chk.get("_masks", []):
            if m.any():
                img = self.store_image(G.mask_image(o.jpeg, m, label=f"{tag}: {int(m.sum())} points of {o.sid} counted as "
                                                                       "obstacles in the path (red)"),
                                       f"{tag}_mask_{o.sid}", "jpg")
                masks[o.sid] = f"images/{img}"
                out.append(img)
        if masks:
            chk["obstacle_masks"] = masks
        chk.pop("_masks", None)                     # pixel masks: only for these images (they hold the snapshots)
        return out

    def plan_check(self, actor: str, frame: str, x: float, y: float, theta: float, snapshot: Optional[str] = None,
                   comment: str = "", arm: Optional[dict] = None, view: bool = True,
                   also_use: Optional[list] = None, arms: Optional[dict] = None, curve=None) -> dict:
        self._need_session(actor)
        r = self.resolve(frame, x, y, theta)
        path = self._curve(curve, frame, r)
        chk, s = self._check(r, snapshot, also_use, path)
        tag = f"check{self.n_turn + 1}"
        imgs = self._check_images(chk, s, r, tag)
        out = {"goal": r, "check": _public(chk), "bev": f"images/{imgs[0]}" if imgs else None}
        if view or arm is not None or arms:
            robot, vimg = self._robot_view(s, r, arm, tag, arms)
            out["robot"] = robot
            if vimg:
                imgs.append(vimg)
        req = {"frame": frame, "x": x, "y": y, "theta": theta, **({"arm": arm} if arm is not None else {}),
               **({"arms": arms} if arms else {}),
               **({"also_use": also_use} if also_use is not None else {})}
        self.turn(actor, "plan_check", req, out, comment, imgs,
                  level="warn" if chk.get("warnings") or (out.get("robot") or {}).get("warnings") else "info")
        return out

    # -- session geometry: placement corrections for display and perception (never motion) ----------

    def corrected(self, which: str, T: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """A frame's pose in base (4x4) with the session's correction: its origin moved by ``xyz`` (m, base
        axes) and turned by ``rpy_deg`` about that origin (base axes)."""
        if T is None or not self._corr_active(which):
            return T
        c = self.geom_corr[which]
        R = _rpy(*np.radians(c["rpy_deg"]))
        out = np.array(T, float).copy()
        out[:3, :3] = R @ out[:3, :3]
        out[:3, 3] = out[:3, 3] + np.asarray(c["xyz"], float)
        return out

    def _corr_active(self, which: str) -> bool:
        c = self.geom_corr[which]
        return any(abs(v) > 0 for v in c["xyz"]) or any(abs(v) > 0 for v in c["rpy_deg"])

    def session_geometry(self, actor: str = "agent", log_turn: bool = False, comment: str = "") -> dict:
        """The placements as described, the session's corrections, and the effective placements."""
        desc = {"camera": None, "arm": None}
        errs = []
        try:
            cal = self._call("perception", "GET", "/calibration", timeout=3)
            if cal.get("base_to_color"):
                desc["camera"] = np.array(cal["base_to_color"], float)
        except RequestError as e:
            errs.append(f"camera pose unavailable: {e}")
        try:
            desc["arm"] = np.array(self._call("arm", "GET", "/geometry", timeout=4)["frames"]["arm_in_base"]["matrix"], float)
        except RequestError as e:
            errs.append(f"arm mount unavailable: {e}")
        pose = lambda T: None if T is None else {"xyz": [round(float(v), 5) for v in T[:3, 3]],
                                                 "rpy_deg": [round(float(v), 3) for v in np.degrees(_matrix_rpy(T[:3, :3]))]}
        out = {
            "frames": {"camera": "the colour camera's optical frame (x right, y down, z out of the lens) in base",
                       "arm": "the arm frame (the arm's URDF base_link, axes parallel to base) in base"},
            "described": {k: pose(v) for k, v in desc.items()},
            "corrections": self.geom_corr,
            "effective": {k: pose(self.corrected(k, v)) for k, v in desc.items()},
            "limits": {"xyz_m": CORR_MAX_M, "rpy_deg": CORR_MAX_DEG},
            "applies_to": "look, zoom grid values, queries (base and world coordinates) and the robot drawn by "
                          "plan/check, for this session only",
            "never_applies_to": "the stop reflex, goals and arm commands (motion nodes use the description)",
        }
        if errs:
            out["warnings"] = errs
        if log_turn:
            self.turn(actor, "geometry", {}, out, comment)
        return out

    def set_session_geometry(self, actor: str, camera: Optional[dict], arm: Optional[dict], comment: str = "") -> dict:
        """Replace the session's placement corrections (each {xyz, rpy_deg}; omitted = unchanged; {} = none)."""
        self._need_session(actor)
        new = {k: dict(v) for k, v in self.geom_corr.items()}
        for name, c in (("camera", camera), ("arm", arm)):
            if c is None:
                continue
            xyz = [float(v) for v in c.get("xyz", [0, 0, 0])]
            rpy = [float(v) for v in c.get("rpy_deg", [0, 0, 0])]
            if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(v) for v in xyz + rpy):
                raise ValueError(f"{name}: xyz and rpy_deg are 3 finite numbers each")
            if max(abs(v) for v in xyz) > CORR_MAX_M or max(abs(v) for v in rpy) > CORR_MAX_DEG:
                raise ValueError(f"{name}: corrections are limited to {CORR_MAX_M} m and {CORR_MAX_DEG}° per axis "
                                 "(a larger error is a calibration for the operator)")
            new[name] = {"xyz": xyz, "rpy_deg": rpy}
        with self.lock:
            self.geom_corr = new
            for s in self.snapshots.values():          # held snapshots: re-derive their points with the correction
                s.T_bc = self.corrected("camera", s.T_bc_desc)
                s._cloud = None
            d = self._session_dir()
            if d:
                with open(os.path.join(d, "geometry.json"), "w") as f:
                    json.dump({"t": time.time(), "corrections": new}, f)
        out = self.session_geometry(actor)
        self.turn(actor, "geometry_set", {"camera": camera, "arm": arm}, out, comment, level="warn")
        return out

    def _own_boxes(self, max_age: float = OWN_BOXES_MAX_AGE) -> tuple[list, list]:
        """The arms' boxes now (base frame: center, axes, size) for masking the robot out of depth, read at most every
        ``max_age`` s; and the arms whose geometry could not be read (their points stay obstacles)."""
        t, boxes, missing = self._own_cache
        if time.monotonic() - t <= max_age:
            return boxes, missing
        boxes, missing = [], []
        for name in self.arm_names:
            try:
                geo = self._call(self._arm_key(name), "GET", "/geometry", timeout=1.0)
                T = self.corrected("arm", np.asarray(geo["frames"]["arm_in_base"]["matrix"], float))
                R_desc = np.asarray(geo["frames"]["arm_in_base"]["matrix"], float)[:3, :3]
                for b in geo["boxes"]:
                    axes_arm = R_desc.T @ np.array(b["axes_base"]).T
                    boxes.append({"center": T[:3, :3] @ np.asarray(b["center"]["arm"]) + T[:3, 3],
                                  "axes": T[:3, :3] @ axes_arm, "size": np.asarray(b["size_m"], float)})
            except (RequestError, KeyError, TypeError, ValueError):
                missing.append(self._arm_label(name))
        self._own_cache = (time.monotonic(), boxes, missing)
        return boxes, missing

    def _arm_geometry(self, arm: Optional[dict], name: Optional[str] = None) -> dict:
        """An arm node's geometry (``name``: which arm; None the primary): now (arm None) or at a TCP pose / joint
        angles (arm dict)."""
        key = self._arm_key(name) if self.arm_names else "arm"
        if arm is None:
            return self._call(key, "GET", "/geometry", timeout=5)
        body = {k: arm[k] for k in ("pose", "q", "gap_mm", "max_rot_deg") if arm.get(k) is not None}
        body["seed"] = "measured"
        return self._call(key, "POST", "/geometry", body, timeout=8)

    def _robot_view(self, s: Optional[Snapshot], resolved: dict, arm: Optional[dict], tag: str,
                    arms: Optional[dict] = None, paths: Optional[list] = None,
                    label: Optional[str] = None) -> tuple[dict, Optional[str]]:
        """The whole robot (base + arm) at the goal pose, drawn into the snapshot, with the fingertips
        and the depth points inside the arm's boxes. Imagination only: nothing moves."""
        out: dict = {"warnings": []}
        W = out["warnings"]
        if s is None or s.T_bc is None or s.pose is None:
            W.append("no calibrated snapshot with a pose: the robot is not drawn (POST /look)")
            return out, None
        px, py, pth = s.pose
        gx, gy, gth = resolved["world"]
        c, sn = math.cos(pth), math.sin(pth)
        gb = (c * (gx - px) + sn * (gy - py), -sn * (gx - px) + c * (gy - py), wrap(gth - pth))
        Rg = np.array([[math.cos(gb[2]), -math.sin(gb[2]), 0], [math.sin(gb[2]), math.cos(gb[2]), 0], [0, 0, 1.0]])
        tg = np.array([gb[0], gb[1], 0.0])
        out["goal_in_snapshot_base"] = [round(v, 4) for v in gb]
        boxes = [(G.place(b, Rg, tg), G.BODY_COLOR) for b in G.body_boxes()]
        pts = []
        names = self.arm_names or [None]
        several = len(names) > 1
        imagined = dict(arms or {})
        if arm is not None:
            imagined.setdefault(names[0], arm)
        unknown = [n for n in imagined if n not in names]
        if unknown:
            raise RequestError(404, f"no arm {unknown[0]!r} (arms: {', '.join(n for n in names if n) or 'none'})")
        wx = lambda p: list(s.cloud.base_to_world_xy(p[0], p[1])) + [p[2]]
        back = lambda p: Rg.T @ (np.asarray(p) - tg)                                   # snapshot base -> goal base
        P = s.cloud.p_b
        if P is not None:
            P = P.reshape(-1, 3)
            P = P[np.isfinite(P).all(1)]
        per_arm, all_hits = {}, []
        color_of = {n: G.ARM_COLORS[i % len(G.ARM_COLORS)] for i, n in enumerate(names)}
        for name in names:
            tag_arm = f"{name}: " if several else ""
            try:
                geo = self._arm_geometry(imagined.get(name), name)
            except RequestError as e:
                if e.status < 500:
                    raise                                   # a bad arm request: the agent's to fix
                W.append(f"{self._arm_label(name) if name else 'arm'} node unavailable ({e}): "
                         + ("not drawn" if several else "base only"))
                continue
            T_desc_ab = np.asarray(geo["frames"]["arm_in_base"]["matrix"], float)  # arm frame -> base (description)
            R_desc = T_desc_ab[:3, :3]
            T_ab = self.corrected("arm", T_desc_ab)                                # with the session's correction
            to_snap = lambda p_arm, T_ab=T_ab: Rg @ (T_ab[:3, :3] @ np.asarray(p_arm) + T_ab[:3, 3]) + tg
            arm_boxes = []
            for b in geo["boxes"]:
                axes_arm = R_desc.T @ np.array(b["axes_base"]).T                     # columns = box axes, arm frame
                bb = {"name": (f"{name}/" if several else "") + b["name"], "center": to_snap(b["center"]["arm"]),
                      "axes": Rg @ T_ab[:3, :3] @ axes_arm, "size": np.array(b["size_m"])}
                arm_boxes.append(bb)
                boxes.append((bb, color_of[name]))
            ft = geo["fingertips"]
            tips = {"left": ft["left"]["arm"], "right": ft["right"]["arm"], "center": ft["center"]["arm"]["pos"]}
            P_tips = {k: to_snap(v) for k, v in tips.items()}
            pre = f"{name.split('_')[-1]} " if several else ""           # "left L": the left arm's left jaw
            pts += [(P_tips["left"], pre + "L", G.TIP_COLOR), (P_tips["right"], pre + "R", G.TIP_COLOR)]
            one = {"arm": {"which": geo["which"], "q": geo["q"], "gap_mm": geo["gap_mm"], "ik": geo.get("ik"),
                           "arm_in_base": {**geo["frames"]["arm_in_base"],
                                           "effective": [[round(float(v), 6) for v in row] for row in T_ab],
                                           "session_correction": self.geom_corr["arm"] if self._corr_active("arm") else None}},
                   "fingertips": {k: {"base": [round(float(v), 4) for v in back(p)],
                                      "snapshot_base": [round(float(v), 4) for v in p],
                                      "world": [round(float(v), 4) for v in wx(p)]} for k, p in P_tips.items()},
                   "past_footprint_m": geo["extent_base"]["past_footprint_m"]}
            ik = geo.get("ik")
            if ik is not None and not ik.get("exact", ik.get("ok")):
                W.append(f"{tag_arm}the arm pose is not exactly reachable: drawn at the nearest reachable configuration "
                         "(`arm.ik`)")
            if P is not None:
                hits = [{"box": b["name"], "points": n} for b in arm_boxes if (n := G.points_in_box(P, b)) > 0]
                one["depth_points_in_arm"] = hits
                all_hits += hits
            per_arm[name] = one
        if per_arm and self._corr_active("arm"):
            W.append("session arm-mount correction active (GET /session/geometry): the arm is drawn with it; the arm "
                     "node's own replies (and every motion command) use the description"
                     + (" (applied to every arm)" if several else ""))
        if names[0] in per_arm:
            out.update(per_arm[names[0]])                       # the primary arm under the one-arm names
        if several and per_arm:
            out["arms"] = per_arm
            if P is not None:
                out["depth_points_in_arm"] = all_hits
        if all_hits:
            W.append("depth points inside the arm's boxes at this pose: an object would be in the way, or it is "
                     "the arm itself where it is now (" + ", ".join(f"{h['box']}: {h['points']}" for h in all_hits) + ")")
        snap_paths = [(np.asarray(P) @ Rg.T + tg, col, text) for P, col, text in (paths or [])]   # goal base -> snapshot
        jpg, info = G.robot_view_image(s.jpeg, s.cam, s.T_bc, boxes, pts, paths=snap_paths,
                                       label=label or (f"{tag}: the robot at the goal, drawn into {s.sid} (cyan base, "
                                             + (", ".join(f"{c} {n}" for c, n in zip(("orange", "violet"), names)) if len(names) > 1 else "orange arm") + ")"))
        out.update(info)
        if info["boxes_partly_out_of_view"]:
            W.append(f"{info['boxes_partly_out_of_view']} of {len(boxes)} parts are partly outside {s.sid}'s view")
        img = self.store_image(jpg, tag + "_robot", "jpg")
        out["view"] = f"images/{img}"
        return out, img

    def plan_approach(self, actor: str, query: Optional[str], standoff: float, face: bool = True,
                      comment: str = "") -> dict:
        """A proposed goal in front of a fitted plane (or a region's nearest point). Moves nothing."""
        self._need_session(actor)
        q = self.queries.get(query or "")
        if q is None:
            raise RequestError(404, f"query {query!r} unknown: run /query/plane or /query/region first")
        res = q["result"]
        s = self.snapshot(q["snapshot"])
        if s.pose is None:
            raise RequestError(409, f"{s.sid} has no pose")
        if q["kind"] == "plane":
            cx, cy, _ = res["base"]["centre"]
            nx, ny, _ = res["base"]["normal"]
            nn = math.hypot(nx, ny) or 1.0
            nx, ny = nx / nn, ny / nn
            gx, gy = cx + standoff * nx, cy + standoff * ny
            gth = math.atan2(-ny, -nx) if face else 0.0
        else:
            if "base" not in res:
                raise RequestError(409, "the region has no base-frame points")
            tx, ty, _ = res["base"]["nearest_xy"]
            d = math.hypot(tx, ty)
            if d > standoff:
                gx, gy = tx * (1 - standoff / d), ty * (1 - standoff / d)
            else:
                gx = gy = 0.0
            gth = math.atan2(ty, tx) if face else 0.0
        r = self.resolve(f"snapshot:{s.sid}", gx, gy, gth)
        chk, s2 = self._check(r, s.sid)
        imgs = self._check_images(chk, s2, r, f"approach{self.n_turn + 1}")
        warnings = list(chk.get("warnings", []))
        if res.get("warning"):
            warnings.insert(0, "the source query warned: " + res["warning"])
        out = {"proposal": {"frame": f"snapshot:{s.sid}", "x": round(gx, 4), "y": round(gy, 4),
                            "theta": round(gth, 4)}, "goal": r, "check": _public(chk), "warnings": warnings,
               "bev": f"images/{imgs[0]}" if imgs else None,
               "note": "a proposal only: nothing moves until you POST /goal"}
        self.turn(actor, "plan_approach", {"query": query, "standoff": standoff, "face": face}, out, comment, imgs,
                  level="warn" if warnings else "info")
        return out

    # -- motion (explicit only) ---------------------------------------------------------------------

    def _curve(self, curve, frame, resolved):
        if curve is None:
            return None
        if frame != "global":
            raise ValueError("a curve requires a global goal")
        now = self.pose_now()
        if now is None:
            raise RequestError(503, "no estimator pose")
        cap = (self.caps or PROFILES[self.profile])["max_distance"]
        return Curve.model_validate(curve).reference(resolved["from_world"], resolved["world"], now[3], cap)

    def goal(self, actor: str, frame: str, x: float, y: float, theta: float, options: dict,
             snapshot: Optional[str] = None, comment: str = "", also_use: Optional[list] = None) -> dict:
        self._need_session(actor)
        if self.latch is not None and actor != "human":
            raise RequestError(423, f"held by the human operator ({self.latch['why']})")
        options = dict(options)
        margin = options.pop("reflex_margin_m", None)          # agent's own (the reflex); not pose_servo's
        if margin is not None and not (0 < float(margin) <= REFLEX_MARGIN_MAX):
            raise ValueError(f"reflex_margin_m must be > 0 and <= {REFLEX_MARGIN_MAX:g} m")
        margin = REFLEX_MARGIN if margin is None else float(margin)
        if self.arm_names:
            self._own_boxes(max_age=0.0)                       # the reflex's self-mask, fresh for the start
        want = options.pop("reflex", None)                     # the agent's opt-in (the operator may force it on)
        reflex_on = bool(self.reflex["force"] or want)
        reflex_why = ("forced on by the operator" + (" (your reflex: false is overridden)" if want is False else "")
                      if self.reflex["force"] else "on: requested" if want else "off: not requested (reflex: true turns it on)")
        bad = set(options) - set(GOAL_OPTIONS)
        if bad:
            raise ValueError(f"unknown goal options {sorted(bad)}")
        r = self.resolve(frame, x, y, theta)
        path = self._curve(options.get("curve"), frame, r)
        chk, s = self._check(r, snapshot, also_use, path)
        if self.enabled_profile == "survey" and not path and math.hypot(*r["local"][:2]) > PROFILES["cautious"]["max_distance"]:
            raise RequestError(409, "long survey moves require a curve")
        if path and (not reflex_on or not chk.get("checked") or chk.get("obstacle_points_in_path")
                     or chk.get("snapshot_age_s", math.inf) >= 2
                     or any("STALE" in warning for warning in chk.get("warnings", []))):
            raise RequestError(409, "curve requires reflex and a fresh, clear snapshot check")
        lx, ly, lth = r["local"]
        body = {"frame": "local", "x": lx, "y": ly, "theta": lth, **{k: v for k, v in options.items() if v is not None}}
        if path:
            body.update(frame="global", x=x, y=y, theta=theta)
        self._base_busy_t = time.monotonic()
        ps = self._call("pose_servo", "POST", "/goal", body)
        rec = GoalRec(ps["goal_id"], {"frame": frame, "x": x, "y": y, "theta": theta, **options,
                                      "reflex": want, "reflex_margin_m": margin}, r, chk, actor, time.monotonic())
        with self.lock:
            self.goals[rec.gid] = rec
            self.reflex["armed"] = reflex_on
            self.reflex["margin"] = margin                     # for this goal (and until the next one)
        imgs = self._check_images(chk, s, r, f"goal{rec.gid}")
        out = {"goal_id": rec.gid, "status": "moving", "goal": r, "check": _public(chk),
               "warnings": chk.get("warnings", []), "bev": f"images/{imgs[0]}" if imgs else None,
               "wait": f"goals/{rec.gid}/wait", "reflex_margin_m": margin,
               "reflex": {"on": reflex_on, "why": reflex_why}}
        self.turn(actor, "goal", rec.request, out, comment, imgs, level="warn" if chk.get("warnings") else "info")
        return out

    def goal_state(self, gid: int) -> dict:
        rec = self.goals.get(gid)
        if rec is None:
            raise RequestError(404, f"goal {gid} unknown in this session")
        st = self._ps_status or {}
        out = {"goal_id": gid, "done": rec.done.is_set(), "result": rec.result, "goal": rec.resolved,
               "issued_by": rec.issued_by, "age_s": round(time.monotonic() - rec.t, 2)}
        if not rec.done.is_set():
            out["progress"] = {k: st.get("latest", {}).get(k) for k in ("err_pos", "err_theta", "vx", "vy", "omega")}
        return out

    def _servo_moving(self) -> bool:
        st = self._ps_status
        return bool(st and st.get("status") in ("moving", "braking"))

    # -- watcher: goal results, external changes ------------------------------------------------------

    def _watch(self):
        last_status = None
        c = None        # one client for this thread's 10 Hz poll (a fresh one per poll cost ~30% of a core on the Pi);
        while not self.stop_ev.is_set():        # dropped after any failure, so the next poll reconnects from scratch
            time.sleep(0.1)
            if not self.targets.get("pose_servo"):
                continue
            t_poll = time.monotonic()
            try:
                if c is None:
                    c = self._client("pose_servo", 2)
                st = c.get("/state")
            except Exception:
                st = None
                if c is not None:
                    c.close()
                    c = None
            self._ps_status = st
            self._failsafe_check(st)
            if st is None:
                continue
            g = st.get("goal") or {}
            rec = self.goals.get(g.get("goal_id"))
            if rec is not None and not rec.done.is_set() and g.get("result") is not None:
                rec.result = {"result": g["result"], "reason": g.get("reason"),
                              "pose_world": [st["latest"].get(k) for k in ("x", "y", "theta")] if st.get("latest") else None,
                              "err_pos": (st.get("latest") or {}).get("err_pos"),
                              "duration_s": round(time.monotonic() - rec.t, 2)}
                rec.done.set()
                self._robot_turn(f"goal {rec.gid} {g['result']}" + (f": {g.get('reason')}" if g.get("reason") else ""),
                                 level="info" if g["result"] == "reached" else "warn", source="base", goal_id=rec.gid,
                                 **rec.result)
            # a poll that started before our latest enable returned may still say "disabled": not an outside disable
            if (self.enabled_by is not None and st.get("status") == "disabled" and last_status not in (None, "disabled")
                    and t_poll > self.enabled_at):
                why = st.get("disabled_reason")
                with self.lock:
                    self.enabled_by = None
                self._robot_turn(f"pose_servo disabled outside agent_interface: {why}", level="warn", source="base")
                for rec in self.goals.values():
                    if not rec.done.is_set():
                        rec.result = {"result": "aborted", "reason": f"pose_servo disabled: {why}"}
                        rec.done.set()
            last_status = st.get("status")
            try:
                self._anomaly_check(st)
            except Exception as e:          # the watcher must keep running
                self.anomaly["checking"] = False
                log.warning("anomaly check: %s", e)
        if c is not None:
            c.close()

    def _failsafe_check(self, st) -> None:
        """Watcher thread, every poll: the reflex must not fail open. While the base is moving (or was, when the
        poll fails) with the reflex armed, stop it when the reflex has not completed a check for REFLEX_STALE_S
        (hung frame fetch, repeated errors) or when STATUS_FAILS_STOP polls in a row failed (status unknown)."""
        now = time.monotonic()
        if st is not None:
            self._status_fails = 0
            was = self._ps_moving_last
            self._ps_moving_last = st.get("status") in ("moving", "braking")
            if not self._ps_moving_last:
                self._failsafe_episode = False
            elif not was:                 # a motion starts: count from now, not from the last motion's last check
                self._reflex_ok_t = max(self._reflex_ok_t, now)
        else:
            self._status_fails = getattr(self, "_status_fails", 0) + 1
        if not (self.reflex["armed"] and self._ps_moving_last) or self._failsafe_episode:
            return
        why = None
        if st is None and self._status_fails >= STATUS_FAILS_STOP:
            why = f"pose_servo status unknown ({self._status_fails} polls failed)"
        elif st is not None and now - self._reflex_ok_t > REFLEX_STALE_S:
            why = f"no completed reflex check for {now - self._reflex_ok_t:.1f} s"
        if why is None:
            return
        self._failsafe_episode = True
        self.reflex["failsafe_stops"] += 1
        try:
            self._call("pose_servo", "POST", "/stop", {}, timeout=1)
            sent = "stopped the base"
        except Exception as e:  # noqa: BLE001 - reported
            sent = f"could not stop the base: {e}"
        self._robot_turn(f"Reflex fail-safe: {why}; {sent}. The goal has ended; a new goal continues.",
                         level="warn", source="reflex")

    # -- the stop reflex (the only automatic action: it can only stop) ------------------------------------

    def _reflex_loop(self):
        prev = None
        while not self.stop_ev.is_set():
            time.sleep(1 / REFLEX_HZ)
            if not (self._servo_moving() and self.reflex["armed"]):
                prev = None
                continue
            now = time.monotonic()
            if prev is None:              # a motion starts: the fail-safe counts from here
                self._reflex_ok_t = now
            if prev is not None:      # the real interval between checks (sleep + the last check's own time)
                self._reflex_tick_s = max(1.0 / REFLEX_HZ, 0.7 * self._reflex_tick_s + 0.3 * (now - prev))
            prev = now
            try:
                self._reflex_tick()
                self._reflex_ok_t = time.monotonic()
            except Exception as e:
                self.reflex["last"] = f"error: {type(e).__name__}: {e}"
                self.reflex["tick_errors"] += 1

    def _reflex_tick(self):
        st = self._ps_status or {}
        L = st.get("latest") or {}
        vx, vy = L.get("vx") or 0.0, L.get("vy") or 0.0
        v = math.hypot(vx, vy)
        if v < 0.03:
            return
        caps = self.caps or PROFILES[self.profile]
        margin = self.reflex.get("margin", REFLEX_MARGIN)   # per goal (POST /goal reflex_margin_m)
        tick = self._reflex_tick_s
        dist = stopping_distance(v, caps["max_accel"], caps["max_jerk"], tick) + margin
        ang = math.atan2(vy, vx)
        if abs(wrap(ang)) > math.radians(40):
            self.reflex["blind"] = f"moving at {math.degrees(ang):.0f}° (outside the camera's view): reflex blind"
            return
        self.reflex["blind"] = None
        cal = self._call("perception", "GET", "/calibration", timeout=2)
        h, payload = self._frame(cal)
        d = h["depth"]
        depth = np.frombuffer(payload, "<u2", d["width"] * d["height"], d["offset"]).reshape(d["height"], d["width"])
        cam = G.Camera.from_color(cal["color"], d["width"], d["height"])
        if not cal.get("base_to_color"):
            return
        cl = G.Cloud(depth, cam, np.array(cal["base_to_color"]), None)
        P = cl.p_b                                     # (H, W, 3); NaN where there is no depth
        t_own, own_boxes, _ = self._own_cache          # refreshed by the arm thread; never fetched here
        own = G.own_mask(P, own_boxes) if time.monotonic() - t_own < OWN_BOXES_STALE else None   # stale: no mask
        with np.errstate(invalid="ignore"):
            c, s = math.cos(ang), math.sin(ang)
            a = c * P[..., 0] + s * P[..., 1]          # along the motion
            b = -s * P[..., 0] + c * P[..., 1]
            h_ = G.HALF + 0.03
            hit = ((P[..., 2] > G.OBST_Z[0]) & (P[..., 2] < G.OBST_Z[1])
                   & (a > G.HALF) & (a < G.HALF + dist) & (np.abs(b) < h_))   # (H, W) on the depth grid
            if own is not None:
                hit &= ~own
        n = int(hit.sum())
        self.reflex["last"] = {"t": time.time(), "v": round(v, 3), "lookahead_m": round(dist, 3),
                               "margin_m": round(margin, 3), "tick_s": round(tick, 3), "points": n}
        if n >= REFLEX_POINTS:
            near = float(a[hit].min() - G.HALF)
            try:
                self._call("pose_servo", "POST", "/stop", {})
            finally:
                self.reflex["stops"] += 1
                self.reflex["armed"] = False          # re-armed by the next goal
                self._reflex_event(n, near, dist, v, margin, hit, P, h, payload)

    def _reflex_event(self, n, near, dist, v, margin, hit, P, h, payload):
        """Log a reflex stop (after the stop was sent): what the reflex counted, and its mask."""
        H = P[hit]
        pct = lambda k: [round(float(q), 3) for q in np.percentile(H[:, k], [5, 50, 95])]
        reply = {"source": "reflex", "message": f"Reflex stop: {n} depth points in the stopping zone ({dist:.2f} m ahead at {v:.2f} m/s, "
                            f"margin {margin:.2f} m), nearest {near:.2f} m ahead of the base. They may include false "
                            "positives; see the mask. The goal has ended; a new goal continues.",
                 "points": n, "distance_m": round(near, 3), "lookahead_m": round(dist, 3), "margin_m": round(margin, 3),
                 "speed_m_s": round(v, 3), "tick_s": self.reflex["last"]["tick_s"],
                 "tick_errors": self.reflex["tick_errors"],
                 "points_base": {"x": pct(0), "y": pct(1), "z": pct(2)}}
        imgs = []
        try:
            c = h["color"]
            jpeg = payload[c["offset"]: c["offset"] + c["len"]]
            name = self.store_image(G.mask_image(jpeg, hit, label=f"reflex: {n} points in the stopping zone"),
                                    "reflex", "jpg")
            reply["mask"] = f"images/{name}"
            imgs = [name]
        except Exception as e:      # the stop is already sent; a missing image must not hide the event
            reply["mask_error"] = f"{type(e).__name__}: {e}"
        self.turn("robot", "event", {}, reply, images=imgs, level="warn")

    # -- the arm (forwarded to the arm node; this node holds its lease for the session) -------------------

    def _arm_call(self, method: str, path: str, body=None, timeout: float = 5.0, lease: bool = False,
                  client: Optional[NodeClient] = None, arm: Optional[str] = None):
        """One arm node request. A refusal keeps the arm's status and its machine-readable fields (`code`, `retry`,
        `nearest`, ...); `lease`: with this node's arm lease token (409 if the arm isn't enabled through here);
        `client`: a kept arm client to send it on (the arm loop's), else a fresh one for this call; `arm`: which
        arm (None: the primary)."""
        headers = {}
        st, key = self.arm_states[self._arm_name(arm)], self._arm_key(arm)
        label = self._arm_label(arm)
        if lease:
            tok = st["token"]
            if tok is None:
                raise RequestError(409, f"{label} is not enabled through agent_interface: POST /enable (or "
                                        f"{'/arm' if key == 'arm' else '/arms/' + label}/enable)")
            headers["X-Lease-Token"] = tok
        try:
            if client is not None:
                r = client.http.request(method, path, json=body if method == "POST" else None, headers=headers,
                                        timeout=timeout)
            else:
                with self._client(key, timeout) as c:
                    r = c.http.request(method, path, json=body if method == "POST" else None, headers=headers)
        except RequestError:
            raise
        except Exception as e:
            raise RequestError(503, f"{label} unreachable: {type(e).__name__}: {e}")
        try:
            data = r.json() if r.content else None
        except ValueError:
            data = r.text
        if r.status_code >= 400:
            d = data if isinstance(data, dict) else {"detail": data}
            detail = d.get("detail", "")
            extra = {k: v for k, v in d.items() if k != "detail"}
            if not isinstance(detail, str):          # FastAPI validation errors: a list
                extra["errors"], detail = detail, "invalid request"
            raise RequestError(r.status_code if r.status_code < 500 else 502, f"{label}: {detail}", extra)
        return data

    def _arm_enable(self, name: str, arm: Optional[str] = None) -> dict:
        st = self.arm_states[self._arm_name(arm)]
        if st["token"] is None:
            got = self._arm_call("POST", "/lease", {"client": f"agent_interface: {name}"}, arm=arm)
            with self.lock:
                st.update(token=got["token"], lease_id=got["lease_id"], heartbeat=float(got.get("heartbeat") or 1.0),
                          error=None, jams_seen=None)
        out = self._arm_call("POST", "/enable", lease=True, timeout=40, arm=arm)   # the first: the gripper check (s)
        with self.lock:
            st["enabled"] = True
        return out

    def _arm_forget(self, arm: Optional[str] = None) -> None:
        with self.lock:
            self.arm_states[self._arm_name(arm)].update(token=None, lease_id=None, enabled=False, jams_seen=None)

    def _arm_release(self, arm: Optional[str] = None) -> Optional[str]:
        """Disable an arm and release its lease (None, or why it failed; the lease is forgotten either way)."""
        if self.arm_states[self._arm_name(arm)]["token"] is None:
            return None
        err = None
        for path, method in (("/disable", "POST"), ("/lease", "DELETE")):
            try:
                self._arm_call(method, path, lease=True, arm=arm)
            except RequestError as e:
                err = err or str(e)
        self._arm_forget(arm)
        return err

    def _arm_loop(self):
        """Keep each arm's lease while it is held here; report new arm jams as robot turns (`since_last_call`)."""
        last_renew = {a: 0.0 for a in self.arm_states}
        clients: dict = {}  # one client per arm for this thread's polls; dropped when that arm is unreachable (503)
        while not self.stop_ev.is_set():
            time.sleep(ARM_POLL_S)
            if self.arm_names and self._servo_moving():
                self._own_boxes()                       # the reflex's self-mask while the base moves
            for a, st in self.arm_states.items():
                key = self._arm_key(a)
                label = self._arm_label(a)
                if not self.targets.get(key) or st["token"] is None:
                    continue
                c = clients.get(a)
                if c is None:
                    try:
                        c = clients[a] = self._client(key, 2)
                    except RequestError:
                        continue
                now = time.monotonic()
                if now - last_renew[a] >= st["heartbeat"] / 3:
                    try:
                        self._arm_call("POST", "/lease/renew", lease=True, timeout=2, client=c, arm=a)
                        last_renew[a] = now
                    except RequestError as e:
                        if e.status == 503:
                            c.close()
                            c = clients[a] = None
                        if e.status in (401, 403, 409):
                            self._arm_forget(a)
                            st["error"] = str(e)
                            route = "/arm" if key == "arm" else f"/arms/{a}"
                            self._robot_turn(f"{label} lease lost ({e}): the {label} is no longer enabled through "
                                             f"agent_interface; POST {route}/enable to take it again", level="warn",
                                             source="arm")
                            continue
                try:
                    self._jam_events(self._arm_call("GET", "/jam", timeout=2, client=c, arm=a), a)
                except RequestError as e:
                    if e.status == 503 and c is not None:
                        c.close()
                        clients[a] = None
        for c in clients.values():
            if c is not None:
                c.close()

    def _jam_events(self, j: dict, arm: Optional[str] = None) -> None:
        st = self.arm_states[self._arm_name(arm)]
        label = self._arm_label(arm)
        count = int(j.get("count") or 0)
        seen = st["jams_seen"]
        st["jams_seen"] = count
        if seen is None or count <= seen:
            return                                   # the first read is the baseline: jams from before aren't ours
        for jam in (j.get("recent") or []):
            if jam.get("count", 0) <= seen:
                continue
            what = (f"{label} jam: joint{jam['joint']} residual {jam['residual_nm']:+.1f} Nm (band {jam['band_nm']:g}) "
                    f"for {jam['held_s']:.1f} s while static")
            if jam.get("response") == "hold":
                what += (": the arm stopped pushing and holds where it is (its move ended `jammed`). Back off along "
                         "the opposite direction; don't retry into it.")
            else:
                what += " (reported only: the arm keeps its command)."
            self._robot_turn(what, level="warn", source="arm", jam=jam)

    def _need_arm_motion(self, actor: str) -> None:
        self._need_session(actor)
        if self.latch is not None and actor != "human":
            raise RequestError(423, f"held by the human operator ({self.latch['why']})")

    def _with_arm(self, req: dict, arm: Optional[str]) -> dict:
        """A transcript request, naming the arm when it is not the primary one."""
        return req if arm is None or self._arm_key(arm) == "arm" else {**req, "arm": arm}

    def arm_enable(self, actor: str, comment: str = "", arm: Optional[str] = None) -> dict:
        self._need_arm_motion(actor)
        name = (self.session or {}).get("agent", "human") if actor == "agent" else "human"
        out = self._arm_enable(name, arm)
        self.turn(actor, "arm_enable", self._with_arm({}, arm), out, comment)
        return out

    def arm_disable(self, actor: str, comment: str = "", arm: Optional[str] = None) -> dict:
        err = self._arm_release(arm)
        reply = {"enabled": False}
        if err:
            reply["error"] = err
        self.turn(actor, "arm_disable", self._with_arm({}, arm), reply, comment, level="warn" if err else "info")
        return reply

    def arm_forward(self, actor: str, kind: str, method: str, path: str, body: Optional[dict] = None,
                    comment: str = "", lease: bool = True, timeout: float = 15.0, arm: Optional[str] = None) -> dict:
        """A forwarded arm call as a transcript turn; the reply is the arm node's, unchanged (``arm``: which arm;
        None the primary)."""
        if lease:
            self._need_arm_motion(actor)
        req = self._with_arm(body or {}, arm)
        try:
            out = self._arm_call(method, path, body, lease=lease, timeout=timeout, arm=arm)
        except RequestError as e:
            self.turn(actor, kind, req, {"error": str(e), "status": e.status, **e.extra}, comment, level="warn")
            e.logged = True
            raise
        self.turn(actor, kind, req, out if isinstance(out, dict) else {"reply": out}, comment)
        return out

    def arm_servo(self, actor: str, body: dict, align_wheels: bool = True, comment: str = "",
                  arm: Optional[str] = None) -> dict:
        """POST /arm/servo: defensive wheel alignment first (unless off and not forced), then the arm's planned move.
        ``delta`` / ``point`` are resolved here into the TCP pose the arm node takes."""
        self._need_arm_motion(actor)
        asked = dict(body)
        body = dict(body)
        target = None
        if body.get("delta") is not None or body.get("point", "tcp") != "tcp":
            body["pose"], target = self._resolve_target(body.get("delta"), body.get("pose"),
                                                        body.get("point", "tcp"), arm)
        body.pop("delta", None)
        body.pop("point", None)
        if self.arm_states[self._arm_name(arm)]["token"] is None:
            route = "/arm" if self._arm_key(arm) == "arm" else f"/arms/{self._arm_name(arm)}"
            raise RequestError(409, f"{self._arm_label(arm)} is not enabled through agent_interface: POST /enable (or "
                                    f"{route}/enable)")
        align = self._defend(body.get("pose"), align_wheels, arm, body)
        req = self._with_arm({**asked, "align_wheels": align_wheels}, arm)
        try:
            out = self._arm_call("POST", "/servo", body, lease=True, timeout=15, arm=arm)
        except RequestError as e:
            self.turn(actor, "arm_servo", req, {"error": str(e), "status": e.status, **e.extra, "align": align},
                      comment, level="warn")
            e.logged = True
            raise
        reply = {"align": align, **({"target": target} if target else {}), **out}
        self.turn(actor, "arm_servo", req, reply, comment)
        return reply

    def _resolve_target(self, delta: Optional[dict], pose: Optional[dict], point: str, arm: Optional[str]) -> tuple:
        """The TCP pose (arm frame) for a pose of ``point`` or a ``delta`` from where the arm is now (measured), and
        what it was resolved from. The fingertips (end_link) and the TCP share their orientation; the TCP is
        ``tcp.offset_in_end_link`` from end_link in its axes."""
        geo = self._arm_call("GET", "/geometry", timeout=5, arm=arm)
        off = np.asarray(geo["tcp"].get("offset_in_end_link") or [0.0, 0.0, 0.0], float)
        if point == "fingertips":
            c = geo["fingertips"]["center"]["arm"]
            p_now, R_now = np.asarray(c["pos"], float), _quat_R(c["quat"])
        else:
            t = geo["tcp"]["arm"]
            p_now, R_now = np.asarray(t["pos"], float), _quat_R(t["quat"])
        if delta is not None:
            d = np.asarray(delta.get("pos") or [0.0, 0.0, 0.0], float)
            Rd = _rpy(*delta["rpy"]) if delta.get("rpy") else np.eye(3)
            if delta.get("frame", "arm") == "tool":
                p, R = p_now + R_now @ d, R_now @ Rd
            else:
                p, R = p_now + d, Rd @ R_now
        else:
            p = np.asarray(pose["pos"], float)
            R = _quat_R(pose["quat"]) if pose.get("quat") is not None else (
                _rpy(*pose["rpy"]) if pose.get("rpy") is not None else R_now)
        p_tcp = p + R @ off if point == "fingertips" else p      # fingertips -> TCP
        tcp = {"pos": [round(float(v), 5) for v in p_tcp], "quat": [round(float(v), 6) for v in _R_quat(R)]}
        res = {"tcp": tcp, "point": point, "from_measured": {"pos": [round(float(v), 5) for v in p_now],
                                                             "quat": [round(float(v), 6) for v in _R_quat(R_now)]}}
        if point == "fingertips":
            res["fingertips"] = {"pos": [round(float(v), 5) for v in p], "quat": tcp["quat"]}
        return tcp, res

    def set_traj_limits(self, limits: dict) -> dict:
        """The human's trajectory limits (each within TRAJ_CAPS)."""
        for k, v in limits.items():
            if k not in TRAJ_CAPS:
                raise ValueError(f"unknown limit {k!r} (have {', '.join(TRAJ_CAPS)})")
            lo = TRAJ_FLOORS.get(k)
            ok = math.isfinite(float(v)) and float(v) <= TRAJ_CAPS[k] and (float(v) >= lo if lo is not None else float(v) > 0)
            if not ok:
                raise ValueError(f"{k} must be within " + (f"[{lo:g}, {TRAJ_CAPS[k]:g}]" if lo is not None
                                                          else f"(0, {TRAJ_CAPS[k]:g}]"))
        self.traj_limits.update({k: float(v) for k, v in limits.items()})
        self.turn("human", "trajectory_limits", limits, dict(self.traj_limits))
        return {"limits": dict(self.traj_limits), "caps": dict(TRAJ_CAPS), "floors": dict(TRAJ_FLOORS)}

    def arm_trajectory(self, actor: str, waypoints: list, frame: str = "world", point: str = "tcp",
                       align_wheels: bool = True, comment: str = "", arm: Optional[str] = None,
                       preview: bool = False, snapshot: Optional[str] = None) -> dict:
        """A short trajectory relative to where the arm is now: ``waypoints`` [{t, pos, rpy?}] offsets from the start
        pose of ``point``, in the start pose's own axes (``tool``) or the arm frame's at the start point (``world``:
        as the teleop clutch). Interpolated (cubic, at rest at both ends), checked against the human's limits (inside
        a sphere around the start, under the speeds, the duration and the rotation), then sent as one chunk."""
        if preview:
            self._need_session(actor)
        else:
            self._need_arm_motion(actor)
        req = self._with_arm({"waypoints": waypoints, "frame": frame, "point": point, "align_wheels": align_wheels,
                              **({"preview": True} if preview else {}), **({"snapshot": snapshot} if snapshot else {})}, arm)
        try:
            if not preview and self.arm_states[self._arm_name(arm)]["token"] is None:
                route = "/arm" if self._arm_key(arm) == "arm" else f"/arms/{self._arm_name(arm)}"
                raise RequestError(409, f"{self._arm_label(arm)} is not enabled through agent_interface: POST /enable "
                                        f"(or {route}/enable)")
            lim = dict(self.traj_limits)
            t, P, Rv = _traj_samples(waypoints, lim)            # offsets: (n,), (n, 3), (n, 3) rotation vectors
            tu = np.arange(0.0, t[-1] + 1e-9, TRAJ_DT)          # the arm's chunk: uniform samples (its last at the end)
            if tu[-1] < t[-1] - 1e-9:
                tu = np.append(tu, tu[-1] + TRAJ_DT)
            tq = np.minimum(tu, t[-1])
            P = np.column_stack([np.interp(tq, t, P[:, k]) for k in range(3)])
            Rv = np.column_stack([np.interp(tq, t, Rv[:, k]) for k in range(3)])
            t = tu
            geo = self._arm_call("GET", "/geometry", timeout=5, arm=arm)
            off = np.asarray(geo["tcp"].get("offset_in_end_link") or [0.0, 0.0, 0.0], float)
            src = geo["fingertips"]["center"]["arm"] if point == "fingertips" else geo["tcp"]["arm"]
            p0, R0 = np.asarray(src["pos"], float), _quat_R(src["quat"])
            poses, tcp_pos, tip_pos = [], [], []
            for d, rv in zip(P, Rv):
                Rd = _rotvec_R(rv)
                p, R = (p0 + R0 @ d, R0 @ Rd) if frame == "tool" else (p0 + d, Rd @ R0)
                pt = p + R @ off if point == "fingertips" else p
                tcp_pos.append(pt)
                tip_pos.append(pt - R @ off)                         # the fingertips' centre (end_link)
                poses.append({"pos": [round(float(v), 6) for v in pt], "quat": [round(float(v), 7) for v in _R_quat(R)]})
            summary = _traj_summary(t, P, Rv, lim)
            T_ab = self.corrected("arm", np.asarray(geo["frames"]["arm_in_base"]["matrix"], float))
            to_base = lambda X: np.asarray(X) @ T_ab[:3, :3].T + T_ab[:3, 3]
            tcp_b, tip_b = to_base(tcp_pos), to_base(tip_pos)
            front = G.HALF + lim["min_tcp_past_front_m"]          # base x the TCP must stay ahead of
            behind = np.flatnonzero(tcp_b[:, 0] < front)
            summary["tcp_min_x_base"] = round(float(tcp_b[:, 0].min()), 4)
            summary["front_line_x_base"] = round(float(front), 4)
            footprint_why = None
            if len(behind):
                i = int(behind[0])
                footprint_why = (f"the TCP is at base x {tcp_b[i, 0]:.4f} m at t {t[i]:.2f} s, behind {front:.4f} m (the "
                                 f"front edge {G.HALF:.3f} m + {lim['min_tcp_past_front_m']:g} m, the limit): "
                                 "move the hand further out first (a servo), then run it")
                summary["allowed"] = False
            step = max(1, len(t) // 50)
            summary["paths_base"] = {k: [[round(float(v), 4) for v in X[i]] for i in list(range(0, len(X), step)) + [len(X) - 1]]
                                     for k, X in (("tcp", tcp_b), ("fingertips", tip_b))}
            if preview:
                s = self.snapshot(snapshot) if snapshot else (next(reversed(self.snapshots.values()))
                                                              if self.snapshots else None)
                tag = f"traj{self.n_turn + 1}"
                label = (f"{tag}: {self._arm_label(arm)} trajectory, {summary['duration_s']:g} s (yellow TCP, magenta "
                         f"fingertips), drawn into {s.sid if s else '-'}")
                robot, vimg = self._robot_view(s, self.resolve("local", 0.0, 0.0, 0.0), None, tag,
                                               paths=[(tcp_b, G.TCP_PATH_COLOR, "TCP end"),
                                                      (tip_b, G.TIP_COLOR, "tips end")], label=label)
                reply = {"preview": True, "trajectory": {**summary, "allowed": footprint_why is None},
                         "view": robot.get("view"),
                         "warnings": ([f"NOT ALLOWED: {footprint_why}"] if footprint_why else []) + robot.get("warnings", []),
                         **({"snapshot": s.sid} if s else {})}
                if s is not None and self.pose_now() is not None and s.pose is not None:
                    pn = self.pose_now()
                    if math.hypot(pn[0] - s.pose[0], pn[1] - s.pose[1]) > 0.02 or abs(wrap(pn[2] - s.pose[2])) > 0.02:
                        reply["warnings"].append(f"{s.sid} was taken elsewhere: the paths are drawn from where the "
                                                 "robot is now into that older view")
                self.turn(actor, "arm_trajectory", req, reply, comment, [vimg] if vimg else [])
                return reply
            if footprint_why:
                raise TrajectoryRefused(footprint_why, "inside_footprint", front_line_x_base=summary["front_line_x_base"])
            # defensive alignment along the trajectory's main horizontal direction (an axis), over its duration
            tp = np.asarray(tcp_pos)
            h = tp[:, :2] - tp[0, :2]
            pose_for_align = None
            if len(h) > 2 and np.abs(h).max() > 0:
                u = np.linalg.svd(h - h.mean(0), full_matrices=False)[2][0]
                ext = float(np.ptp(h @ u))
                pose_for_align = {"pos": [float(tp[0, 0] + u[0] * ext), float(tp[0, 1] + u[1] * ext), float(tp[0, 2])],
                                  "quat": poses[0]["quat"]}
            align = self._defend(pose_for_align, align_wheels, arm, {"duration": float(t[-1])}) if pose_for_align else \
                {"requested": align_wheels, "forced": False, "done": False, "why": "no horizontal motion"}
            # relative: the arm plans it in full, then runs it from its first sample (planning never eats into it)
            out = self._arm_call("POST", "/chunk", {"poses": poses[1:], "dt": TRAJ_DT, "relative": True, "blend_s": 0.1},
                                 lease=True, timeout=30, arm=arm)
        except RequestError as e:
            status = e.status
            self.turn(actor, "arm_trajectory", req, {"error": str(e), "status": status, **getattr(e, "extra", {})},
                      comment, level="warn")
            e.logged = True
            raise
        summary["starts"] = "now: the arm has planned it in full (it replies then) and runs it from its first sample"
        reply = {"align": align, "trajectory": summary, **out}
        self.turn(actor, "arm_trajectory", req, reply, comment)
        return reply

    def arm_wait(self, actor: str, timeout: float = 30.0, arm: Optional[str] = None) -> dict:
        """Wait until the arm's move ends (its motion phase is no longer executing or settling), or ``timeout``."""
        t0 = time.monotonic()
        while True:
            st = self._arm_call("GET", "/state", timeout=3, arm=arm) or {}
            m = st.get("motion") or {}
            done = m.get("phase") not in ("executing", "settling")
            waited = time.monotonic() - t0
            if done or waited >= timeout:
                return {"done": done, "waited_s": round(waited, 2), "motion": m or None, "state": st.get("state"),
                        "gripper": st.get("gripper")}
            time.sleep(0.1)

    # -- defensive wheel alignment ------------------------------------------------------------------------

    def _defend(self, pose: Optional[dict], requested: bool, arm: Optional[str] = None,
                body: Optional[dict] = None) -> dict:
        """Set the wheels (drives coasting) along the grippers' mean horizontal velocity, so a push from the arms rolls
        the base instead of dragging the tyres sideways: this move's (its target from the TCP now, over its expected
        duration) and every other arm's move still executing (its goal from the TCP now, over its remaining time), in
        the base frame. Skipped (and said) when it can't or needn't."""
        a = self.alignment
        res = {"requested": requested, "forced": bool(a["force"] and not requested), "done": False}

        def skip(why):
            res["why"] = why
            a["last"] = {"t": time.time(), **res}
            return res
        if not (requested or a["force"]):
            return skip("off: align_wheels false (the operator doesn't force it)")
        if pose is None:
            return skip("a named pose or trajectory: no target position to align for")
        if self.enabled_by is None:
            return skip("the base is not enabled through agent_interface (POST /enable with base)")
        ps = self._call("pose_servo", "GET", "/state", timeout=2)
        if ps.get("status") != "idle":
            return skip(f"the base is {ps.get('status')}: only an idle base is aligned")
        name = self._arm_name(arm)
        moves = {name: self._move_velocity(name, pose, body or {})}
        for other in self.arm_names:
            if other != name:
                mv = self._other_move(other)
                if mv is not None:
                    moves[other] = mv
        res["travel_m"] = moves[name]["travel_m"]
        if len(self.arm_names) > 1:
            res["arms"] = {k: {kk: v[kk] for kk in ("travel_m", "v_xy", "duration_s")} for k, v in moves.items()}
        if all(m["travel_m"] < a["deadzone_m"] for m in moves.values()):
            return skip(f"horizontal travel {res['travel_m']:.3f} m < the deadzone {a['deadzone_m']:g} m (mostly "
                        "vertical)" + (" for every moving arm" if len(moves) > 1 else ""))
        vs = np.array([m["v_xy"] for m in moves.values() if m["travel_m"] >= a["deadzone_m"]])
        mean = vs.mean(axis=0)
        res["mean_v_xy"] = [round(float(v), 4) for v in mean]
        if np.linalg.norm(mean) < ALIGN_CANCEL * np.linalg.norm(vs, axis=1).max():
            return skip("the arms' horizontal motions cancel (mean velocity under "
                        f"{ALIGN_CANCEL:g} of the fastest arm's): no direction to align for, the wheels stay as they are")
        axis = round(math.degrees(math.atan2(mean[1], mean[0])) % 180.0, 1) % 180.0   # an axis: 179.95 is 0
        res["axis_deg"] = axis
        cur = (ps.get("align") or {}).get("twist")
        if cur is not None and abs(cur[2]) < 1e-6:
            cur_axis = math.degrees(math.atan2(cur[1], cur[0])) % 180.0
            diff = abs(axis - cur_axis) % 180.0
            diff = min(diff, 180.0 - diff)
            if diff < a["hysteresis_deg"]:
                res.update(done=True, kept=True, axis_deg=round(cur_axis, 1), aligned=bool(ps["align"].get("aligned")),
                           why=f"within {a['hysteresis_deg']:g}° of the current alignment: kept")
                a["last"] = {"t": time.time(), **res}
                return res
        th = math.radians(axis)
        self._call("pose_servo", "POST", "/align", {"twist": [math.cos(th), math.sin(th), 0.0]}, timeout=2)
        t0 = time.monotonic()
        st = {}
        while time.monotonic() - t0 < ALIGN_WAIT_S:
            st = self._call("pose_servo", "GET", "/state", timeout=2).get("align") or {}
            if st.get("aligned"):
                break
            time.sleep(0.05)
        res.update(done=True, aligned=bool(st.get("aligned")), wait_s=round(time.monotonic() - t0, 2),
                   steer_err_deg=st.get("steer_err_deg"))
        if not res["aligned"]:
            res["why"] = f"not aligned within {ALIGN_WAIT_S:g} s: the arm moves anyway"
        a["last"] = {"t": time.time(), **res}
        return res

    def _arm_rotation(self, name: str) -> np.ndarray:
        """The arm frame's rotation in the base frame (the description's, as the arm's own motion uses; cached)."""
        R = self._arm_rot.get(name)
        if R is None:
            try:
                geo = self._arm_call("GET", "/geometry", timeout=5, arm=name)
                R = self._arm_rot[name] = np.asarray(geo["frames"]["arm_in_base"]["matrix"], float)[:3, :3]
            except (RequestError, KeyError, TypeError, ValueError):
                return np.eye(3)                        # unknown (not cached): the arm frame's axes as the base's
        return R

    def _move_velocity(self, name: str, pose: dict, body: dict) -> dict:
        """The commanded move's mean horizontal TCP velocity in the base frame: its travel over the duration the arm
        will plan for it (the requested one, else the arm's soft TCP speed and acceleration limits with min-jerk
        peaks, as its planner; the rotation's share included)."""
        k = self._arm_call("GET", "/kinematics", timeout=3, arm=name)["tcp"]
        d_arm = np.asarray(pose["pos"], float) - np.asarray(k["pos"], float)
        try:
            lim = (self._arm_call("GET", "/limits", timeout=3, arm=name) or {}).get("soft") or {}
        except RequestError:
            lim = {}                                    # the defaults below
        lv, la = body.get("lin_vel") or lim.get("lin_vel") or 0.1, body.get("lin_acc") or lim.get("lin_acc") or 0.5
        av, aa = body.get("ang_vel") or lim.get("ang_vel") or 1.0, body.get("ang_acc") or lim.get("ang_acc") or 3.0
        d = float(np.linalg.norm(d_arm))
        th = _rot_angle(k, pose)
        T = max(1.875 * d / lv, math.sqrt(5.7735 * d / la), 1.875 * th / av, math.sqrt(5.7735 * th / aa), 1e-3)
        if body.get("duration"):
            T = max(T, float(body["duration"]))
        return self._velocity(name, d_arm, T)

    def _other_move(self, name: str) -> Optional[dict]:
        """Another arm's move still executing: its mean horizontal velocity over what is left (its goal from the TCP
        now, over the rest of its planned duration); None if it isn't moving (or can't be read)."""
        try:
            st = self._arm_call("GET", "/state", timeout=2, arm=name) or {}
            m = st.get("motion") or {}
            if m.get("phase") != "executing" or not m.get("goal"):
                return None
            left = (1.0 - float(m.get("progress") or 0.0)) * float(m.get("duration") or 0.0)
            if left < 0.05:
                return None
            k = self._arm_call("GET", "/kinematics", timeout=2, arm=name)["tcp"]
        except RequestError:
            return None
        return self._velocity(name, np.asarray(m["goal"]["pos"], float) - np.asarray(k["pos"], float), left)

    def _velocity(self, name: str, d_arm: np.ndarray, T: float) -> dict:
        d_b = self._arm_rotation(name) @ d_arm
        travel = float(math.hypot(d_b[0], d_b[1]))
        return {"travel_m": round(travel, 3), "duration_s": round(T, 2),
                "v_xy": [round(float(d_b[0] / T), 4), round(float(d_b[1] / T), 4)]}

    # -- base movement anomalies (something moved the base while nothing drove it) ----------------------

    def _swerve_holder(self) -> tuple[bool, Optional[str]]:
        """(known, holder) of the swerve lease; read at most once a second."""
        t, h = self._swerve_lease
        if time.monotonic() - t < 1.0:
            return h
        try:
            info = self._call("swerve", "GET", "/lease", timeout=1)
            h = (True, None if info is None else info.get("client"))
        except RequestError:
            h = (False, None)
        self._swerve_lease = (time.monotonic(), h)
        return h

    def _anomaly_check(self, st: dict) -> None:
        """Watcher (10 Hz). Guarded so it can't fire while the base is driven: a session is open, no goal runs,
        pose_servo isn't moving / braking / holding, >= ANOMALY_QUIET_S since that, and the swerve lease is
        pose_servo's or nobody's. Each idle stretch has its own reference pose. A push is reported once: when the
        pose leaves the reference by ANOMALY_M / ANOMALY_DEG it is a push; when the base has been still for
        ANOMALY_SETTLE_S (or the stretch ends) one event gives the whole displacement, and where it came to rest is
        the next reference."""
        a = self.anomaly
        now = time.monotonic()
        status = st.get("status")
        running = any(not g.done.is_set() for g in self.goals.values())
        if running or status in ("moving", "braking", "holding"):
            self._base_busy_t = now
        quiet = self.session is not None and not running and now - self._base_busy_t >= ANOMALY_QUIET_S
        if quiet and not st.get("enabled"):          # pose_servo off: someone else may drive (teleop)
            known, holder = self._swerve_holder()
            quiet = known and holder is None
        pose = self.pose_now() if quiet else None
        push = a.get("push")
        if pose is None:
            if push is not None:                      # the stretch ended mid-push: report what was seen
                self._report_push(push, push["last_pose"], st, "the base was driven again before it came to rest")
            a["checking"], a["ref"], a["push"] = False, None, None
            return
        a["checking"] = True
        ref = a["ref"]
        if ref is None or ref[3] != pose[3]:          # a new idle stretch (or an estimator reset): a new reference
            a["ref"], a["push"] = pose, None
            return
        if push is not None:
            lp = push["last_pose"]
            if (math.hypot(pose[0] - lp[0], pose[1] - lp[1]) > ANOMALY_STILL_M
                    or abs(math.degrees(wrap(pose[2] - lp[2]))) > ANOMALY_STILL_DEG):
                push["last_move"] = now
            push["last_pose"] = pose
            if now - push["last_move"] >= ANOMALY_SETTLE_S:
                self._report_push(push, pose, st, None)
                a["ref"], a["push"] = pose, None
            return
        d = math.hypot(pose[0] - ref[0], pose[1] - ref[1])
        dth = math.degrees(wrap(pose[2] - ref[2]))
        if d >= ANOMALY_M or abs(dth) >= ANOMALY_DEG:
            a["push"] = {"t0": now, "wall0": time.time(), "from": ref, "last_pose": pose, "last_move": now,
                         "aligned": bool((st.get("align") or {}).get("twist")), "status": status}

    def _report_push(self, push: dict, pose: tuple, st: dict, cut: Optional[str]) -> None:
        a, ref = self.anomaly, push["from"]
        d = math.hypot(pose[0] - ref[0], pose[1] - ref[1])
        dth = math.degrees(wrap(pose[2] - ref[2]))
        dur = time.monotonic() - push["t0"]
        a["count"] += 1
        a["last"] = {"t": time.time(), "moved_m": round(d, 4), "turned_deg": round(dth, 2), "duration_s": round(dur, 1)}
        self._robot_turn(
            f"base moved {d * 100:.1f} cm / {dth:+.1f}° while nothing drove it (pose_servo {push['status']}"
            + (", wheels aligned for the arm, drives coasting" if push["aligned"] else "")
            + f", over {dur:.1f} s"
            + (f"; {cut}" if cut else ", now at rest")
            + "): something pushed it (the arm against an obstacle?). Earlier coordinates are off by that much.",
            level="warn", source="base", moved_m=round(d, 4), turned_deg=round(dth, 2), duration_s=round(dur, 1),
            settled=cut is None, from_world=[round(v, 4) for v in ref[:3]], to_world=[round(v, 4) for v in pose[:3]])

    # -- memory ---------------------------------------------------------------------------------

    def note(self, actor: str, text: str, comment: str = "") -> dict:
        with self.lock:
            self.memory["notes"].append({"t": time.time(), "by": actor, "text": text})
        self.turn(actor, "note", {"text": text}, {"notes": len(self.memory["notes"])}, comment)
        return {"notes": len(self.memory["notes"])}

    def place(self, actor: str, name: str, frame: str, x: float, y: float, theta: Optional[float],
              comment: str = "") -> dict:
        r = self.resolve(frame, x, y, theta or 0.0)
        now = self.pose_now()
        p = {"x": r["world"][0], "y": r["world"][1], "theta": r["world"][2] if theta is not None else None,
             "reset_id": now[3] if now else None, "t": time.time()}
        with self.lock:
            self.memory["places"][name] = p
        self.turn(actor, "place", {"name": name, "frame": frame, "x": x, "y": y, "theta": theta}, {"place": name, **p}, comment)
        return {"place": name, **p}

    # -- stored sessions ---------------------------------------------------------------------------

    def _sdir(self, sid: str) -> str:
        if not sid or "/" in sid or sid.startswith("."):
            raise RequestError(404, "no such session")
        d = os.path.join(self.data_dir, sid)
        if not os.path.isfile(os.path.join(d, "session.json")):
            raise RequestError(404, f"no session {sid!r}")
        return d

    def list_sessions(self) -> list:
        out = []
        if os.path.isdir(self.data_dir):
            for sid in sorted(os.listdir(self.data_dir), reverse=True):
                f = os.path.join(self.data_dir, sid, "session.json")
                if not os.path.isfile(f):
                    continue
                try:
                    with open(f) as fh:
                        s = json.load(fh)
                except (OSError, ValueError):
                    continue
                lf = os.path.join(self.data_dir, sid, "log.jsonl")
                s["bytes"] = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(os.path.join(self.data_dir, sid)) for fn in fns)
                if "turns" not in s and os.path.isfile(lf):
                    with open(lf) as fh:
                        s["turns"] = sum(1 for _ in fh)
                s["live"] = self.session is not None and self.session["id"] == sid
                out.append(s)
        return out

    def read_session(self, sid: str) -> dict:
        d = self._sdir(sid)
        with open(os.path.join(d, "session.json")) as f:
            s = json.load(f)
        turns = []
        lf = os.path.join(d, "log.jsonl")
        if os.path.isfile(lf):
            with open(lf) as f:
                for line in f:
                    try:
                        turns.append(json.loads(line))
                    except ValueError:
                        pass
        return {"session": s, "turns": turns}

    def export_session(self, sid: str) -> bytes:
        """A zip: session.json, log.jsonl, thumbs/*.jpg (the stored transcript)."""
        import zipfile
        d = self._sdir(sid)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            for dp, _, fns in os.walk(d):
                for fn in sorted(fns):
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.join(f"agent_{sid}", os.path.relpath(p, d)))
        return b.getvalue()

    def delete_session(self, sid: str) -> dict:
        import shutil
        d = self._sdir(sid)
        if self.session is not None and self.session["id"] == sid:
            raise RequestError(409, "end the live session before deleting it")
        shutil.rmtree(d)
        self.events.add(f"session {sid} deleted")
        return {"deleted": sid}

    # -- state ------------------------------------------------------------------------------------

    def safety(self) -> dict:
        """Locks that apply (chocks on the base, a camera cover) and the swerve's e-stop, for pages."""
        from ..common.locks import LockStore, lock_state
        if not hasattr(self, "_locks"):
            self._locks = LockStore()
        sw = (self._ps_status or {}).get("swerve") or {}
        return {**lock_state(self._locks, chock={"swerve", "pose_servo", "arm", "agent_interface"}, cover={"camera"}),
                "estop": {"latched": bool(sw.get("estop")), "source": "swerve" if sw.get("estop") else None, "reason": None}}

    def state(self) -> dict:
        now = self.pose_now()
        st = self._ps_status or {}
        safety = self.safety()
        with self.lock:
            return {
                **safety,
                "session": self.session, "profile": self.profile, "profiles": PROFILES,
                "enabled_by": self.enabled_by, "caps": self.caps, "latch": self.latch,
                "pose_world": None if now is None else [round(v, 4) for v in now[:3]],
                "reset_id": None if now is None else now[3],
                "pose_servo": {k: st.get(k) for k in ("status", "enabled", "holder", "disabled_reason", "goal")} if st else None,
                "reflex": dict(self.reflex),
                "alignment": dict(self.alignment),
                "persona": self.persona_info(),
                "trajectory_limits": dict(self.traj_limits),
                "arm": {"held": self.arm["token"] is not None, "lease_id": self.arm["lease_id"],
                        "enabled": self.arm["enabled"], "jams_seen": self.arm["jams_seen"], "error": self.arm["error"]},
                **({"arms": {a: {"held": s["token"] is not None, "lease_id": s["lease_id"], "enabled": s["enabled"],
                                 "jams_seen": s["jams_seen"], "error": s["error"]} for a, s in self.arm_states.items()}}
                   if len(self.arm_states) > 1 else {}),
                "anomaly": {"checking": self.anomaly["checking"], "pushing": self.anomaly["push"] is not None,
                            "count": self.anomaly["count"], "last": self.anomaly["last"]},
                "snapshots": list(self.snapshots.keys())[-10:],
                "goals": {g.gid: {"done": g.done.is_set(), "result": g.result and g.result.get("result")}
                          for g in list(self.goals.values())[-10:]},
                "memory": self.memory, "turns": self.n_turn,
                "inputs": {"estimator": self.est.status() if self.est else None},
                "events": self.events.list()[-20:],
            }

    def set_profile(self, name: str) -> dict:
        if name not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}")
        with self.lock:
            self.profile = name
        self.turn("human", "profile", {"profile": name}, {"profile": name, "caps": PROFILES[name],
                  "note": "applies at the next enable"})
        return {"profile": name, "caps": PROFILES[name]}


CORR_MAX_M = 0.05          # m per axis: session placement corrections
CORR_MAX_DEG = 3.0         # degrees per axis


def _quat_R(q) -> np.ndarray:
    """[x, y, z, w] -> rotation matrix."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> [x, y, z, w] (w >= 0)."""
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q = np.asarray(q, float)
    return -q if q[3] < 0 else q


def _rotvec_R(v) -> np.ndarray:
    """Rotation vector (axis * angle, rad) -> matrix (Rodrigues)."""
    v = np.asarray(v, float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _R_rotvec(R: np.ndarray) -> np.ndarray:
    """Matrix -> rotation vector (angles below pi)."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


class TrajectoryRefused(RequestError):
    """A trajectory outside the human's limits (422 with ``code`` and where; nothing moves)."""

    def __init__(self, msg: str, code: str, **extra):
        super().__init__(422, f"not run (nothing moved): {msg}", {"code": code, **extra})


def _traj_samples(waypoints: list, lim: dict) -> tuple:
    """Waypoints [{t, pos, rpy?}] (offsets from the start, t > 0 increasing) -> samples every TRAJ_DT: times, position
    offsets and rotation vectors, straight between the waypoints at constant speed (exactly the agent's path and
    timing; no smoothing and no acceleration limit: the speed limit alone bounds every step, so uniform samples that
    start and stop at full speed are fine at these speeds); refused (TrajectoryRefused) if they leave the human's
    limits anywhere along the way."""
    if not waypoints:
        raise TrajectoryRefused("give at least one waypoint", "invalid_input")
    T = [0.0] + [float(w["t"]) for w in waypoints]
    if any(b <= a for a, b in zip(T, T[1:])):
        raise TrajectoryRefused("waypoint times must be > 0 and increasing", "invalid_input")
    if T[-1] > lim["max_duration_s"] + 1e-9:
        raise TrajectoryRefused(f"lasts {T[-1]:g} s > {lim['max_duration_s']:g} s (the limit)", "too_long",
                                limit_s=lim["max_duration_s"])
    P = np.array([[0.0, 0.0, 0.0]] + [list(map(float, w.get("pos") or [0, 0, 0])) for w in waypoints])
    V = np.array([np.zeros(3)] + [_R_rotvec(_rpy(*w["rpy"])) if w.get("rpy") else np.zeros(3) for w in waypoints])
    T = np.asarray(T)

    t = np.union1d(np.arange(0.0, T[-1] + 1e-9, TRAJ_DT), T)     # every TRAJ_DT, and every waypoint exactly
    t = t[np.concatenate([[True], np.diff(t) > 1e-6])]
    Ps = np.column_stack([np.interp(t, T, P[:, k]) for k in range(3)])
    Vs = np.column_stack([np.interp(t, T, V[:, k]) for k in range(3)])
    r = np.linalg.norm(Ps, axis=1)
    if r.max() > lim["radius_m"] + 1e-9:
        i = int(np.argmax(r))
        raise TrajectoryRefused(f"leaves the allowed sphere: {r[i]:.3f} m from the start at t {t[i]:.2f} s > "
                                f"{lim['radius_m']:g} m (the limit)", "out_of_bounds", t=round(float(t[i]), 2),
                                radius_m=lim["radius_m"])
    ang = np.degrees(np.linalg.norm(Vs, axis=1))
    if ang.max() > lim["max_rotation_deg"] + 1e-9:
        i = int(np.argmax(ang))
        raise TrajectoryRefused(f"turns {ang[i]:.1f}° from the start at t {t[i]:.2f} s > {lim['max_rotation_deg']:g}° "
                                "(the limit)", "too_much_rotation", t=round(float(t[i]), 2))
    dt = np.diff(t)
    v = np.linalg.norm(np.diff(Ps, axis=0), axis=1) / dt
    w = np.array([np.linalg.norm(_R_rotvec(_rotvec_R(b) @ _rotvec_R(a).T)) for a, b in zip(Vs[:-1], Vs[1:])]) / dt
    for x, cap, what, code in ((v, lim["max_speed"], "m/s", "too_fast"), (w, lim["max_ang_speed"], "rad/s", "too_fast")):
        if len(x) and x.max() > cap + 1e-9:
            i = int(np.argmax(x))
            k = float(x.max() / cap)
            raise TrajectoryRefused(f"moves at {x[i]:.3f} {what} at t {t[i]:.2f} s > {cap:g} {what} (the limit): stretch "
                                    f"the times by {k:.2f}x" + ("" if T[-1] * k <= lim["max_duration_s"] else
                                                                ", or shorten the path (it would not fit the duration)"),
                                    code, t=round(float(t[i]), 2), scale_times=round(math.ceil(k * 100 - 1e-6) / 100, 2))
    return t, Ps, Vs


def _traj_summary(t, P, V, lim) -> dict:
    dt = np.diff(t)
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / dt if len(dt) else np.zeros(1)
    return {"samples": int(len(t)), "duration_s": round(float(t[-1]), 3), "dt": TRAJ_DT,
            "peak_speed": round(float(v.max()), 4), "max_radius_m": round(float(np.linalg.norm(P, axis=1).max()), 4),
            "max_rotation_deg": round(float(np.degrees(np.linalg.norm(V, axis=1)).max()), 2),
            "end_offset": [round(float(x), 4) for x in P[-1]], "limits": dict(lim)}


def _rot_angle(tcp: dict, pose: dict) -> float:
    """Rotation angle (rad) from a TCP pose (``quat`` x, y, z, w) to a pose given by ``quat`` or ``rpy`` (0 if neither)."""
    def mat(p):
        if p.get("quat") is not None:
            x, y, z, w = p["quat"]
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        if p.get("rpy") is not None:
            return _rpy(*p["rpy"])
        return None
    A, B = mat(tcp), mat(pose)
    if A is None or B is None:
        return 0.0
    return float(math.acos(max(-1.0, min(1.0, (np.trace(A.T @ B) - 1.0) / 2.0))))


def _zero_corr() -> dict:
    return {"camera": {"xyz": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]},
            "arm": {"xyz": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]}}


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    """R = Rz(y) Ry(p) Rx(r) (fixed axes X, Y, Z, as URDF)."""
    from ..description.frames import rpy_to_matrix
    return rpy_to_matrix(r, p, y)


def _matrix_rpy(R: np.ndarray):
    from ..description.frames import matrix_to_rpy
    return matrix_to_rpy(R)


def _public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _as_jpeg(img: tuple) -> bytes:
    data, mime = img
    if mime == "image/jpeg":
        return data
    from PIL import Image
    b = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(b, "JPEG", quality=80)
    return b.getvalue()
