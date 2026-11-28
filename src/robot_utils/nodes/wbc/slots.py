"""The WBC's component slots (docs/wbc.md "Slots"): one per arm of the robot profile (named as its EE) and ``base``.

An arm slot holds an arm node instance (its HTTP and ``<instance>.joint.sock``) or is **empty**: its EE is left out of
the model (``WbcModel`` from the active EEs only), so its joints are locked at their neutral posture (q = 0), out of the
QP, the commands, the leases and the proximity cost. The ``base`` slot holds the swerve and the estimator instances, or
is empty: the base twist fixed at zero (the controller's "no base"), the base pose at the origin. Slots change only
while the WBC is disabled; the node then rebuilds its model, controller and buffers (and the control process its own).

``Slots`` is plain picklable data (it travels to the control process). Every slot filled per the profile = the WBC as
it always was. One more state, for tests and headless runs: an arm slot filled with no node (``--arm none``) keeps its
EE in the QP, integrated open loop (as before slots).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Optional

BASE = "base"


def _name_ok(v) -> str:
    """An instance name (``common.serve.check_name``) or a URL; ValueError otherwise."""
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"a node must be an instance name or a URL, not {v!r}")
    v = v.strip()
    if "://" in v:
        return v
    from ..common.serve import check_name
    try:
        return check_name(v)
    except Exception as e:  # noqa: BLE001 - its own message
        raise ValueError(f"{v!r}: {e}") from None


@dataclass(frozen=True)
class Slots:
    ees: tuple                                   # every arm slot (the profile's EEs), in order
    arms: dict = field(default_factory=dict)      # EE -> the arm node (instance or URL); None: no node (open loop)
    empty: frozenset = frozenset()                # the empty slots (EE names and / or "base")
    swerve: Optional[str] = None                  # the base slot's nodes (kept while it is empty: refilled with them)
    estimator: Optional[str] = None
    defaults: dict = field(default_factory=dict)  # EE -> the profile's own instance; "base" -> (swerve, estimator)
    dofs: dict = field(default_factory=dict)      # EE -> its joint count
    types: dict = field(default_factory=dict)     # EE -> its arm type (None: the reBot)
    sides: dict = field(default_factory=dict)     # EE -> its side, left | right (the profile's; None: no side)
    sockets: dict = field(default_factory=dict)   # EE -> a joint socket override (tests), for its initial instance only

    # -- construction -------------------------------------------------------------------------------------------

    @classmethod
    def build(cls, specs, arm: Optional[str] = "arm", arms: Optional[dict] = None, arm_socket: Optional[str] = None,
              arm_sockets: Optional[dict] = None, swerve: Optional[str] = "swerve",
              estimator: Optional[str] = "estimator", empty: Iterable[str] = ()) -> "Slots":
        """From the profile's EESpecs and the node's arguments (``node.resolve_arms``: ``arms`` as is, else ``arm``
        drives the one EE of a one-arm profile, and with several each EE's arm node is named as the EE)."""
        from .node import resolve_arms
        ees = tuple(s.name for s in specs)
        empty = frozenset(x.strip() for x in (empty or ()) if x and x.strip())
        bad = empty - set(ees) - {BASE}
        if bad:
            raise ValueError(f"no slot {sorted(bad)} (have {', '.join(ees + (BASE,))})")
        if ees and set(ees) <= empty:
            raise ValueError("at least one arm slot must be filled")
        if not (swerve or estimator):            # no swerve, no estimator (--swerve none --estimator none): no base
            empty |= {BASE}
        targets, socks = resolve_arms(ees, arm, arms, arm_socket, arm_sockets)
        conv = {e: (arm or "arm") if len(ees) == 1 else e for e in ees}
        defaults = {e: targets.get(e) or conv[e] for e in ees}
        defaults[BASE] = (swerve, estimator) if (swerve or estimator) else ("swerve", "estimator")
        over = {e: s for e, s in socks.items() if s and ((arm_sockets or {}).get(e) or s == arm_socket)}
        return cls(ees=ees, arms={e: targets.get(e) for e in ees}, empty=empty, swerve=swerve, estimator=estimator,
                   defaults=defaults, dofs={s.name: len(s.joints) for s in specs},
                   types={s.name: s.arm_type for s in specs},
                   sides={s.name: getattr(s, "side", None) for s in specs}, sockets=over)

    # -- what is in force ---------------------------------------------------------------------------------------

    @property
    def active(self) -> list:
        """The EEs in the model (the arm slots not empty), in profile order."""
        return [e for e in self.ees if e not in self.empty]

    @property
    def base_empty(self) -> bool:
        return BASE in self.empty

    @property
    def swerve_target(self) -> Optional[str]:
        return None if self.base_empty else self.swerve

    @property
    def estimator_target(self) -> Optional[str]:
        return None if self.base_empty else self.estimator

    def arm_targets(self) -> dict:
        """EE -> arm node of the active EEs that have one."""
        return {e: self.arms[e] for e in self.active if self.arms.get(e)}

    def arm_sockets(self) -> dict:
        """EE -> its joint channel socket (None for a URL target)."""
        from .arm_channel import joint_socket_path
        out = {}
        for e, t in self.arm_targets().items():
            out[e] = self.sockets.get(e) or (str(joint_socket_path(t)) if "://" not in t else None)
        return out

    def active_specs(self, specs) -> tuple:
        return tuple(s for s in specs if s.name not in self.empty)

    def label(self, slot: str) -> str:
        """``arm_left=arm_left``, ``arm_right=empty``, ``base=swerve+estimator``."""
        if slot == BASE:
            return "base=" + ("empty" if self.base_empty else
                              "+".join(x for x in (self.swerve, self.estimator) if x) or "none")
        return f"{slot}=" + ("empty" if slot in self.empty else (self.arms.get(slot) or "no node (open loop)"))

    def describe(self) -> str:
        return ", ".join(self.label(s) for s in self.ees + (BASE,))

    # -- changes ------------------------------------------------------------------------------------------------

    def changed(self, doc: dict) -> "Slots":
        """A copy with ``doc`` applied (``POST /slots``): ``{<ee>: instance | URL | null, "base": {"swerve": ...,
        "estimator": ...} | null}``; absent slots keep theirs, null empties a slot. ValueError with the reason."""
        if not isinstance(doc, dict):
            raise ValueError("slots must be an object {slot: node | null}")
        bad = set(doc) - set(self.ees) - {BASE}
        if bad:
            raise ValueError(f"no slot {sorted(bad)} (have {', '.join(self.ees + (BASE,))})")
        arms, empty, sockets = dict(self.arms), set(self.empty), dict(self.sockets)
        swerve, estimator = self.swerve, self.estimator
        for slot, v in doc.items():
            if slot == BASE:
                if v is None:
                    empty.add(BASE)
                    continue
                if not isinstance(v, dict) or set(v) - {"swerve", "estimator"}:
                    raise ValueError("base must be null (empty) or {swerve: node | null, estimator: node | null}")
                sw = None if v.get("swerve") is None else _name_ok(v["swerve"])
                est = None if v.get("estimator") is None else _name_ok(v["estimator"])
                if sw is None and est is None:
                    empty.add(BASE)
                else:
                    empty.discard(BASE)
                    swerve, estimator = sw, est
                continue
            if v is None:
                empty.add(slot)
                continue
            t = _name_ok(v)
            if t != self.arms.get(slot):
                sockets.pop(slot, None)          # an override belongs to the initial instance only
            arms[slot] = t
            empty.discard(slot)
        if self.ees and set(self.ees) <= empty:
            raise ValueError("at least one arm slot must be filled (the WBC needs an end effector)")
        return replace(self, arms=arms, empty=frozenset(empty), swerve=swerve, estimator=estimator, sockets=sockets)

    # -- the GET /slots document --------------------------------------------------------------------------------

    def doc(self, present: Optional[Callable[[str], Optional[bool]]] = None, extra_arms: Iterable[str] = ()) -> dict:
        """``GET /slots``: per slot its node(s) in force (null: empty), the profile's default, the candidates (the
        default, the current one and ``extra_arms``: other arm node instances found here) with ``present`` (its
        socket exists on this machine; null for a URL)."""
        present = present or socket_present
        others = set(self.defaults.get(e) for e in self.ees)
        out = {}
        for e in self.ees:
            names = [self.defaults.get(e), self.arms.get(e)] + [a for a in extra_arms if a not in others]
            seen, cands = set(), []
            for n in names:
                if n and n not in seen:
                    seen.add(n)
                    cands.append({"name": n, "present": present(n)})
            out[e] = {"kind": "arm", "node": None if e in self.empty else self.arms.get(e),
                      "empty": e in self.empty, "default": self.defaults.get(e), "dof": self.dofs.get(e),
                      "arm_type": self.types.get(e) or "rebot", "side": self.sides.get(e),
                      "candidates": cands}
        dsw, dest = self.defaults.get(BASE, ("swerve", "estimator"))
        cand = lambda *ns: [{"name": n, "present": present(n)} for n in dict.fromkeys(x for x in ns if x)]  # noqa: E731
        out[BASE] = {"kind": "base", "empty": self.base_empty,
                     "swerve": self.swerve_target, "estimator": self.estimator_target,
                     "default": {"swerve": dsw, "estimator": dest},
                     "candidates": {"swerve": cand(dsw, self.swerve), "estimator": cand(dest, self.estimator)}}
        return {"slots": out, "active": self.active, "base": not self.base_empty and self.swerve is not None}


def socket_present(target: str) -> Optional[bool]:
    """Whether a node instance's socket exists on this machine (None for a URL)."""
    if "://" in target:
        return None
    from ..common.serve import socket_dir
    return (socket_dir() / f"{target}.sock").exists()


def arm_instances_here() -> list:
    """Arm node instances running on this machine: their joint channel sockets (``<instance>.joint.sock``)."""
    from ..common.serve import socket_dir
    try:
        return sorted(p.name[:-len(".joint.sock")] for p in socket_dir().iterdir() if p.name.endswith(".joint.sock"))
    except OSError:
        return []


def check_dof(limits: Optional[dict], n: int, label: str) -> None:
    """An arm node's joint count (its welcome's ``lo``) against the slot's arm: RequestError 409 on a mismatch (an arm
    of another type in the slot)."""
    lo = (limits or {}).get("lo")
    if lo is not None and len(lo) != n:
        from ..common.lease import RequestError
        raise RequestError(409, f"{label}: the arm node has {len(lo)} joints, the slot's arm {n} (another arm type?)")
