"""Wrist-offset calibration (tools/quest_teleop/wrist.py: the methods, the math, the thresholds), live in the node or
offline from a recorded session; the result is saved as an operator profile (operators.py).

Live (the node's page, ``POST /calibrate``): ``Calibration`` collects the next ``seconds`` of headset frames (every
frame the node receives, teleop running or not) per hand and solves when the window ends; ``POST /calibrate/save``
stores the result under a name. Offline::

    python -m robot_utils.nodes.quest_teleop.wrist_calib ~/data/sim/20261126-004212 --method body
    python -m robot_utils.nodes.quest_teleop.wrist_calib SESSION --t0 30 --t1 42 --method pivot --hand right --save alice

reads the session's operator stream (``quest_teleop.oplog.*.bin``), ``--t0`` / ``--t1`` in seconds from its first
record (default: all of it), and prints per hand the offset and its metrics (or why it was refused). ``--save NAME``
writes the profile (a hand not calibrated keeps NAME's existing offset, else the default's; said in its source).
"""
from __future__ import annotations

import argparse
import datetime
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import operators as OP
from .client import WR

METHODS = tuple(WR.SOLVERS)
MIN_SECONDS, MAX_SECONDS, DEFAULT_SECONDS = 2.0, 60.0, 10.0


def hands_of(hand: str) -> tuple:
    if hand == "both":
        return WR.HANDS
    if hand not in WR.HANDS:
        raise ValueError(f"hand must be left, right or both, not {hand!r}")
    return (hand,)


def solve_hands(method: str, samples: dict) -> dict:
    """Per hand ``{"ok": True, **solution}`` or ``{"ok": False, "error": why, "frames": n}``."""
    out = {}
    for h, ss in samples.items():
        try:
            out[h] = {"ok": True, **WR.solve(method, ss)}
        except WR.CalibError as e:
            out[h] = {"ok": False, "error": str(e), "frames": len(ss)}
    return out


def describe(method: str, h: str, res: dict) -> str:
    """One line per hand (the profile's source and the CLI's output)."""
    if not res.get("ok"):
        return f"{h}: refused: {res.get('error')}"
    r = [round(x * 1e3, 1) for x in res["r"]]
    if method == "pivot":
        sp = ", ".join(f"{x * 57.29578:.0f}" for x in res["spread_rad"])
        return (f"{h}: r {r} mm, residual {res['residual_rms_m'] * 1e3:.1f} mm RMS, rotation spread {sp} deg, "
                f"{res['n']} frames")
    return f"{h}: r {r} mm, spread {res['spread_m'] * 1e3:.1f} mm, {res['n']} of {res['frames']} frames tracked"


def save_result(name: str, method: str, results: dict, origin: str, file: Optional[Path] = None) -> dict:
    """Save the hands that solved as profile ``name``; a hand that did not keeps ``name``'s offset if it exists,
    else the default's. ValueError when no hand solved (or the name is invalid / built in)."""
    OP.check_name(name)
    if name in OP.BUILTIN:
        raise ValueError(f"{name!r} is built in: choose another name")
    ok = {h: r for h, r in results.items() if r.get("ok")}
    if not ok:
        raise ValueError("nothing to save: no hand was calibrated")
    try:
        base = OP.get(name, file)
        base_name = name
    except KeyError:
        base, base_name = OP.get("default", file), "default"
    off, parts = {}, [f"{method}, {origin}"]
    for h in WR.HANDS:
        if h in ok:
            off[h] = ok[h]["r"]
            parts.append(describe(method, h, ok[h]))
        else:
            off[h] = base[h]
            parts.append(f"{h}: kept from {base_name!r}")
    return OP.save(name, off["left"], off["right"], "; ".join(parts), file=file)


class Calibration:
    """The live calibration (one at a time): ``start`` -> ``on_frame`` for every headset frame -> solved when the
    window ends (or when ``info`` sees it ended without frames) -> ``save``. Thread-safe."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, file: Optional[Path] = None):
        self.clock, self.file = clock, file
        self._lock = threading.Lock()
        self.state = "idle"                 # idle | collecting | done
        self.method: Optional[str] = None
        self.hands: tuple = ()
        self.seconds = DEFAULT_SECONDS
        self.t_start: Optional[float] = None
        self.t_end: Optional[float] = None
        self.frames = 0
        self.samples: dict = {}
        self.results: Optional[dict] = None
        self.saved: Optional[str] = None

    def start(self, method: str, hand: str = "both", seconds: float = DEFAULT_SECONDS) -> dict:
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}")
        hands = hands_of(hand)
        seconds = float(seconds)
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(f"seconds must be within {MIN_SECONDS:g} .. {MAX_SECONDS:g}")
        now = self.clock()
        with self._lock:
            self.state, self.method, self.hands, self.seconds = "collecting", method, hands, seconds
            self.t_start, self.t_end, self.frames = now, now + seconds, 0
            self.samples = {h: [] for h in hands}
            self.results, self.saved = None, None
        return self.info()

    def cancel(self) -> dict:
        with self._lock:
            if self.state == "collecting":
                self.state, self.results = "idle", None
        return self.info()

    def on_frame(self, t_rx: float, frame: dict) -> None:
        if self.state != "collecting" or not isinstance(frame, dict):
            return
        with self._lock:
            if self.state != "collecting":
                return
            if t_rx >= self.t_end:
                self._finish()
                return
            self.frames += 1
            body = None
            if self.method == "body":
                try:
                    body = WR.B.parse_body(frame)
                except WR.B.BodyError:
                    body = None
            for h in self.hands:
                s = WR.sample(frame, h, body if body is not None else _NO_BODY, t_rx)
                if s is not None:
                    self.samples[h].append(s)

    def _finish(self) -> None:
        self.results = solve_hands(self.method, self.samples)
        self.state = "done"
        self.samples = {h: [] for h in self.hands}       # the samples are not kept (memory)

    def info(self) -> dict:
        now = self.clock()
        with self._lock:
            if self.state == "collecting" and now >= self.t_end:
                self._finish()
            res = self.results
            return {"state": self.state, "method": self.method, "hands": list(self.hands), "seconds": self.seconds,
                    "t_left": None if self.state != "collecting" else round(max(0.0, self.t_end - now), 2),
                    "frames": self.frames,
                    "samples": {h: len(v) for h, v in self.samples.items()} if self.state == "collecting" else None,
                    "results": res, "lines": [describe(self.method, h, r) for h, r in (res or {}).items()],
                    "saveable": bool(res and any(r.get("ok") for r in res.values())), "saved": self.saved}

    def save(self, name: str) -> dict:
        with self._lock:
            if self.state != "done" or not self.results:
                raise ValueError("no calibration result to save (calibrate first)")
            method, results = self.method, dict(self.results)
        prof = save_result(name, method, results, f"live {datetime.date.today().isoformat()}", self.file)
        with self._lock:
            self.saved = name
        return prof


class _NoBody:
    """``sample``'s body argument when the method ignores the body (skips parsing)."""
    available = False
    active = False


_NO_BODY = _NoBody()


# -- offline ---------------------------------------------------------------------------------------------------


def session_samples(session: Path, hands: Sequence[str], t0: Optional[float] = None,
                    t1: Optional[float] = None) -> tuple[dict, dict]:
    """``({hand: [Sample]}, info)`` from a recorded session's operator stream, the window ``[t0, t1]`` seconds from
    its first record."""
    from ...collect.browse.index import StreamIndex
    from ...collect.streams import rotated_files
    files = rotated_files(Path(session), "quest_teleop.oplog")
    if not files:
        raise FileNotFoundError(f"{session}: no quest_teleop.oplog.*.bin (not a sim teleop recording?)")
    idx = StreamIndex.open("quest_teleop.oplog", files)
    a, b = idx.t_range
    lo = a + (t0 or 0.0)
    hi = b if t1 is None else a + t1
    out = {h: [] for h in hands}
    n = 0
    for i in idx.window(lo, hi, kind="headset"):
        hdr = idx.header(int(i))
        fr = hdr.get("frame")
        if not isinstance(fr, dict):
            continue
        n += 1
        try:
            body = WR.B.parse_body(fr)
        except WR.B.BodyError:
            body = None
        for h in hands:
            s = WR.sample(fr, h, body if body is not None else _NO_BODY, float(hdr.get("t_rx", 0.0)))
            if s is not None:
                out[h].append(s)
    return out, {"frames": n, "t0": round(lo - a, 3), "t1": round(hi - a, 3), "duration": round(b - a, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="a recorded session directory (e.g. ~/data/sim/20261126-004212)")
    ap.add_argument("--t0", type=float, default=None, help="s from the stream's first record (default: its start)")
    ap.add_argument("--t1", type=float, default=None, help="s from the stream's first record (default: its end)")
    ap.add_argument("--method", choices=METHODS, default="body")
    ap.add_argument("--hand", choices=("left", "right", "both"), default="both")
    ap.add_argument("--save", metavar="NAME", default=None, help="save as this operator profile (the admin file)")
    a = ap.parse_args(argv)
    try:
        samples, info = session_samples(a.session.expanduser(), hands_of(a.hand), a.t0, a.t1)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"{a.session.name}: {info['frames']} headset frames in {info['t0']:g} .. {info['t1']:g} s "
          f"(of {info['duration']:g} s); method {a.method}")
    res = solve_hands(a.method, samples)
    for h, r in res.items():
        print("  " + describe(a.method, h, r))
    if a.save:
        try:
            prof = save_result(a.save, a.method, res, f"offline {a.session.name} {info['t0']:g}..{info['t1']:g} s")
        except ValueError as e:
            print(f"not saved: {e}", file=sys.stderr)
            return 1
        print(f"saved {a.save!r} to {OP.path()}: left {prof['left']}, right {prof['right']}")
    return 0 if any(r["ok"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
