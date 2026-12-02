"""Which hand drives which arm: derived from the WBC at each teleop Start (docs/quest_teleop_node.md "Hands and arms").

The teleop knows no robot. The WBC's ``/state`` names its arm slots (``slots``: per arm slot its node, ``side``,
``empty``; docs/wbc.md "Slots"), its base slot and its robot profile; ``Layout.from_state`` reads them and ``derive``
maps the hands:

- the active arms (slots not empty) by side: an arm's ``side`` (left / right) from the profile; a lone arm without one
  is a right arm; two without: the first left, the last right (one side given: the other the opposite);
- one active arm: the hand on its side drives it (one-hand teleop); two: two-hand teleop, each hand its side's arm;
- mirror pairing only with two hands: one active arm forces it off (whatever was configured: a note says so);
- an override (``--hand`` / ``--ee`` / ``--hands``) replaces the derived mapping; an EE it names that the WBC does not
  have active is refused (``MappingError``), not "hand invalid" on every grip.

A WBC without slots in ``/state`` (before slots): ``Layout.from_state`` gives None and the caller keeps its configured
mapping (``teleop.fit_hands``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SIDES = ("left", "right")


class MappingError(ValueError):
    """The requested hand mapping does not fit the WBC's active arms (the reason in the message)."""


@dataclass
class Layout:
    """The WBC's parts as the teleop uses them: active arms in profile order (EE, side, arm node), empty arm slots,
    the base slot, the robot profile."""
    arms: list = field(default_factory=list)       # [(ee, side or None, node or None)], the active arm slots
    empty: list = field(default_factory=list)      # the empty arm slots' EEs
    base: bool = True                              # the base slot is filled (a swerve to drive)
    swerve: Optional[str] = None                   # the base slot's swerve node (None: empty or none)
    robot: Optional[str] = None                    # the WBC's robot profile name

    @classmethod
    def from_state(cls, state: Optional[dict]) -> Optional["Layout"]:
        """From the WBC's ``/state`` (or ``GET /slots``'s document): None without slots (an older WBC)."""
        if not isinstance(state, dict):
            return None
        doc = state.get("slots") if isinstance(state.get("slots"), dict) and "slots" in state["slots"] else state
        slots = doc.get("slots") if isinstance(doc, dict) else None
        if not isinstance(slots, dict):
            return None
        arms, empty = [], []
        for name, s in slots.items():
            if not isinstance(s, dict) or s.get("kind") != "arm":
                continue
            if s.get("empty"):
                empty.append(str(name))
            else:
                side = s.get("side")
                arms.append((str(name), side if side in SIDES else None, s.get("node")))
        b = slots.get("base") if isinstance(slots.get("base"), dict) else {}
        base = not b.get("empty", True)
        return cls(arms=arms, empty=empty, base=base, swerve=b.get("swerve") if base else None,
                   robot=state.get("robot") or doc.get("robot"))

    @property
    def active(self) -> list:
        return [e for e, _, _ in self.arms]

    @property
    def ee_nodes(self) -> dict:
        """EE -> its arm node (the active arms that have one)."""
        return {e: n for e, _, n in self.arms if n}

    def sides(self) -> dict:
        """side -> EE of the active arms (module doc: the side rules)."""
        arms = self.arms
        if len(arms) == 1:
            e, s, _ = arms[0]
            return {s or "right": e}
        given = {}
        for e, s, _ in arms:
            if s in SIDES and s not in given:
                given[s] = e
        if len(arms) == 2:
            (e0, s0, _), (e1, s1, _) = arms
            if len(given) == 2:
                return given
            if len(given) == 1:
                (s, e), = given.items()
                other = e1 if e == e0 else e0
                return {s: e, ("right" if s == "left" else "left"): other}
            return {"left": e0, "right": e1}
        return given                                # more than two arms: only those with a side


@dataclass
class Mapping:
    hand: str
    ee: str
    hands: Optional[dict]                          # two hands: {hand: ee}; None: one hand
    mirror: str                                    # in force (off unless two hands)
    source: str                                    # "wbc" (derived) | "override"
    notes: list = field(default_factory=list)      # what to tell the operator (one event each, once per Start)
    mirror_forced_off: Optional[str] = None        # why mirror is off although configured on

    def doc(self) -> dict:
        return {"source": self.source, "hands": dict(self.hands) if self.hands else {self.hand: self.ee},
                "mirror": self.mirror, "mirror_forced_off": self.mirror_forced_off}


def parse_override(hand: Optional[str] = None, ee: Optional[str] = None, hands: Optional[str] = None) -> Optional[dict]:
    """The CLI's ``--hand`` / ``--ee`` / ``--hands left=EE,right=EE`` as an override (None: derive). ValueError for a
    malformed ``--hands``."""
    hd = None
    if hands:
        try:
            hd = dict(kv.split("=", 1) for kv in hands.split(","))
        except ValueError:
            raise ValueError(f"--hands {hands!r}: expected left=EE,right=EE") from None
        hd = {k.strip(): v.strip() for k, v in hd.items()}
        if not hd or set(hd) - set(SIDES) or not all(hd.values()):
            raise ValueError(f"--hands {hands!r}: expected left=EE,right=EE (hands left / right)")
    if hand is not None and hand not in SIDES:
        raise ValueError(f"--hand must be left or right, not {hand!r}")
    if hd is None and hand is None and not ee:
        return None
    return {"hand": hand, "ee": ee or None, "hands": hd}


def fallback(override: Optional[dict]) -> tuple:
    """(hand, ee, hands) for a WBC without slots (no sides to map from): the override's, else the right hand on
    ``arm`` (the one-arm robot)."""
    o = override or {}
    hands = o.get("hands")
    hand = o.get("hand") or ("right" if not hands or "right" in hands else next(iter(hands)))
    return hand, (hands or {}).get(hand) or o.get("ee") or "arm", (dict(hands) if hands else None)


def _refuse(what: str, ees, layout: Layout) -> MappingError:
    act = ", ".join(layout.active) or "none"
    emp = f"; empty slots: {', '.join(layout.empty)}" if layout.empty else ""
    return MappingError(f"{what} names {', '.join(ees)}: not an active arm of the WBC (active: {act}{emp})")


def derive(layout: Layout, override: Optional[dict] = None, mirror: str = "off") -> Mapping:
    """The hand mapping for the WBC's ``layout`` (module doc), ``override`` (``parse_override``) on top; ``mirror``:
    the configured pairing mode. MappingError when nothing can be mapped or the override names an inactive EE."""
    act = layout.active
    if not act:
        raise MappingError("the WBC has no active arm")
    by_side = layout.sides()
    side_of = {e: s for s, e in by_side.items()}
    if override:
        hd, h, e = override.get("hands"), override.get("hand"), override.get("ee")
        if hd:
            bad = [x for x in hd.values() if x not in act]
            if bad:
                raise _refuse("--hands", bad, layout)
            if len(hd) == 1:
                (h1, e1), = hd.items()
                m = Mapping(h1, e1, None, "off", "override")
            else:
                h1 = h if h in hd else ("right" if "right" in hd else next(iter(hd)))
                m = Mapping(h1, hd[h1], dict(hd), mirror, "override")
        elif e:
            if e not in act:
                raise _refuse("--ee", [e], layout)
            m = Mapping(h or side_of.get(e) or "right", e, None, "off", "override")
        else:
            e = act[0] if len(act) == 1 else by_side.get(h)
            if e is None:
                raise MappingError(f"--hand {h}: the WBC has no {h} arm (active: {', '.join(act)})")
            m = Mapping(h, e, None, "off", "override")
    elif len(by_side) >= 2:
        m = Mapping("right", by_side["right"], {"left": by_side["left"], "right": by_side["right"]}, mirror, "wbc")
    elif by_side:
        (h1, e1), = by_side.items()
        m = Mapping(h1, e1, None, "off", "wbc")
    else:
        raise MappingError(f"the WBC's active arms have no side to map a hand to ({', '.join(act)})")
    if m.hands is None and mirror != "off":
        m.mirror_forced_off = "one arm"
        m.notes.append(f"mirror pairing {mirror} forced off: one arm ({m.hand} hand -> {m.ee})")
    return m
