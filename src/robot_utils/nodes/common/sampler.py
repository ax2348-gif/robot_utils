"""On-demand stack sampler for a running node (standard library only): which code each thread is in.

``GET /debug/profile?seconds=20&hz=100`` (every node, added by ``serve``) samples every Python thread's stack
``hz`` times a second for ``seconds`` from a worker thread (the event loop keeps serving), and reports (the
intervals are jittered, 0.5-1.5 periods, so a periodic control loop is not always caught at the same phase):

- per Python thread (by its ``threading`` name, with the OS thread id): CPU % and run-queue wait % over the
  window (``/proc/self/task/<tid>/schedstat``), and the fraction of samples it was runnable (OS state R:
  on a core or waiting for one) vs sleeping (S/D: blocked in a call, or waiting for the GIL);
- the stacks it was in, separately for runnable and sleeping samples (innermost frame last, ``file:func:line``);
  the runnable stacks are where its CPU goes; ``functions`` / ``runnable_functions``: the share of (all /
  runnable) samples each ``file:func`` was anywhere in the stack (inclusive: a tick's step and what it calls;
  those in every sample, the thread's entry down to its loop, left out);
- the OS threads that are not Python threads (e.g. a camera SDK's), with their CPU and run-queue wait; those
  named with ``name_native`` (the arm's motorbridge bus reader) always, with that name;
- ``sampler_late_ms``: how late the sampler woke for each sample. Waking needs a core and then the GIL, so
  this is the delay any Python thread in the node sees before it can run: a GIL held for 50 ms shows up here.
  For samples later than ``LATE_MS`` the stacks of the threads that were runnable then are kept as suspects;
- ``sample_ms``: how long each sample took (about how long it held the GIL: its cost to the other threads), and
  ``aggregate_ms``: building the report at the end (once); ``process`` and ``hz``.

``process=control`` samples a proc node's control process instead (the arm's and the WBC's / ik_teleop's process
mode; their ``create_app`` sets ``app.state.control_profile``; any other node: 404): the server sends a
``profile`` command on the port; there ``ControlSampler`` runs the window in its own thread (``profile-sampler``:
the control loop never waits for it), writes the report to a shared slot and replies; the HTTP request waits up
to ``seconds`` + ``CONTROL_GRACE_S`` (then 503). The control loop thread is named ``arm-control`` /
``wbc-control`` there, as in thread mode. Every sample holds the GIL a SCHED_FIFO loop may want, so ``hz`` there
defaults to ``CONTROL_HZ`` and is capped at ``CONTROL_MAX_HZ`` (400 above). The sampler needs the GIL to look, and
a loop computing for less than the switch interval (Python's: 5 ms) between blocking calls would be seen only at
those calls; so for the window the switch interval is ``CONTROL_SWITCH_S`` (0.1 ms; restored after) and the
sampler thread is SCHED_FIFO 1 if the loop is real time (woken at once when the loop yields, never ahead of another
real-time thread). A tick that wakes during a sample waits for it (``sample_ms``); the report's ``control`` says
how the window ran.

Costs while it runs: the sampler holds the GIL for each sample (about 0.1-0.5 ms with ~10 threads; a control
process's 1-3 threads: p50 0.05 ms, p99 0.3-0.6 ms on the Mac) and reads one small /proc file per thread; nothing
otherwise. One window at a time per process.
"""
from __future__ import annotations

import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from typing import Optional

MAX_SECONDS = 120.0
MAX_HZ = 500.0
SERVER_HZ = 100.0           # default hz, a server process
CONTROL_HZ = 50.0           # default hz, a control process (SCHED_FIFO: each sample holds the GIL its loop wants)
CONTROL_MAX_HZ = 100.0
CONTROL_GRACE_S = 10.0      # s past the window a server waits for its control process's report
CONTROL_SWITCH_S = 1e-4     # s: the GIL switch interval in a control process during a window (Python's: 5 ms)
PROCESSES = ("server", "control")
MAX_DEPTH = 48
LATE_MS = 20.0
TOP = 12

_busy = threading.Lock()
_native_names: dict[int, str] = {}


def name_native(tid: int, name: str) -> None:
    """Name a native (non-Python) thread of this process for the report (``other_os_threads``)."""
    _native_names[int(tid)] = name


def _os_state(tid: int) -> Optional[str]:
    try:
        with open(f"/proc/self/task/{tid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[0].decode()
    except OSError:
        return None


def _schedstat() -> dict[int, tuple[int, int, str]]:
    out = {}
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for t in tids:
        try:
            run, wait, _ = map(int, open(f"/proc/self/task/{t}/schedstat").read().split())
            comm = open(f"/proc/self/task/{t}/comm").read().strip()
            out[int(t)] = (run, wait, comm)
        except (OSError, ValueError):
            pass
    return out


def _stack(frame) -> tuple:
    out = []
    while frame is not None and len(out) < MAX_DEPTH:
        c = frame.f_code
        out.append((c.co_filename, c.co_name, frame.f_lineno))
        frame = frame.f_back
    out.reverse()
    return tuple(out)


def _short(fn: str) -> str:
    p = fn.replace("\\", "/")
    for marker in ("/site-packages/", "/robot_utils/", "/lib/python3"):
        if marker in p:
            p = p.rsplit(marker, 1)[1]              # the last: a checkout in .../robot_utils/src/robot_utils/
            if marker == "/lib/python3":
                p = p.split("/", 1)[-1]             # ".12/threading.py" -> "threading.py"
            break
    return p


def _fmt(stack: tuple) -> str:
    return ";".join(f"{_short(fn)}:{func}:{line}" for fn, func, line in stack)


def _functions(stacks: Counter, tot: int) -> list:
    """Inclusive share of samples per function (``file:func``, any line, anywhere in the stack); those in every
    sample of the thread (its entry point down to its loop) are left out."""
    inc: Counter = Counter()
    for s, k in stacks.items():
        for f in {(fn, func) for fn, func, _ in s}:
            inc[f] += k
    return [{"pct": round(100 * k / tot, 1), "func": f"{_short(fn)}:{func}"}
            for (fn, func), k in inc.most_common() if k < tot][:2 * TOP]


def _pct(xs: list, q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q / 100 * len(s)))], 3)


def _bounds(seconds: float, hz: float, process: str) -> tuple[float, float]:
    cap = CONTROL_MAX_HZ if process == "control" else MAX_HZ
    return max(0.5, min(float(seconds), MAX_SECONDS)), max(1.0, min(float(hz), cap))


def profile(seconds: float = 20.0, hz: float = SERVER_HZ, folded: bool = False, process: str = "server") -> dict:
    """Sample this process for ``seconds`` (blocking; run it in a worker thread)."""
    seconds, hz = _bounds(seconds, hz, process)
    if not _busy.acquire(blocking=False):
        raise RuntimeError(f"a profile is already running in this {process} process")
    try:
        return _profile(seconds, hz, folded, process)
    finally:
        _busy.release()


def _profile(seconds: float, hz: float, folded: bool, process: str = "server") -> dict:
    me = threading.get_ident()
    period = 1.0 / hz
    run_stacks: dict[int, Counter] = defaultdict(Counter)
    wait_stacks: dict[int, Counter] = defaultdict(Counter)
    states: dict[int, Counter] = defaultdict(Counter)
    names: dict[int, tuple[str, Optional[int]]] = {}
    late: list[float] = []
    cost: list[float] = []
    suspects: Counter = Counter()
    n = 0
    s0 = _schedstat()
    t0 = time.monotonic()
    due = t0
    end = t0 + seconds
    rnd = random.Random()
    while True:
        due += period * (0.5 + rnd.random())   # jittered: a periodic loop is not always caught at one phase
        now = time.monotonic()
        if due > end:
            break
        if due > now:
            time.sleep(due - now)
        woke = time.monotonic()
        c0 = time.perf_counter()
        lag_ms = (woke - due) * 1e3
        late.append(lag_ms)
        if lag_ms > 1e3 * period:              # fell behind (a stall): resynchronise, don't burst
            due = woke
        threads = {t.ident: t for t in threading.enumerate()}
        frames = sys._current_frames()
        n += 1
        for ident, frame in frames.items():
            if ident == me:
                continue
            t = threads.get(ident)
            if ident not in names:
                names[ident] = (t.name if t else f"thread-{ident}", getattr(t, "native_id", None))
            tid = names[ident][1]
            st = _os_state(tid) if tid else None
            stack = _stack(frame)
            key = "R" if st == "R" else "S"
            states[ident][key] += 1
            (run_stacks if key == "R" else wait_stacks)[ident][stack] += 1
            if key == "R" and lag_ms > LATE_MS:
                suspects[(names[ident][0], stack[-3:])] += 1
        del frames, threads
        cost.append((time.perf_counter() - c0) * 1e3)
    dt = time.monotonic() - t0
    a0 = time.perf_counter()
    s1 = _schedstat()
    sampler_tid = threading.get_native_id()

    def cpu(tid):
        a, b = s0.get(tid), s1.get(tid)
        if not a or not b:
            return None, None
        return round(100 * (b[0] - a[0]) / 1e9 / dt, 1), round(100 * (b[1] - a[1]) / 1e9 / dt, 1)

    py_tids = set()
    threads_out = []
    for ident, (name, tid) in names.items():
        py_tids.add(tid)
        c, w = cpu(tid) if tid else (None, None)
        tot = sum(states[ident].values()) or 1
        rs, ws = run_stacks[ident], wait_stacks[ident]
        threads_out.append({
            "name": name, "native_id": tid, "cpu_pct": c, "runq_wait_pct": w,
            "runnable_pct": round(100 * states[ident]["R"] / tot, 1), "samples": tot,
            "functions": _functions(rs + ws, tot), "runnable_functions": _functions(rs, tot),
            "runnable_stacks": [{"pct": round(100 * k / tot, 1), "stack": _fmt(s)} for s, k in rs.most_common(TOP)],
            "sleeping_stacks": [{"pct": round(100 * k / tot, 1), "stack": _fmt(s)} for s, k in ws.most_common(6)],
        })
    threads_out.sort(key=lambda x: -(x["cpu_pct"] or 0))
    others = []
    for tid in s1:
        if tid in py_tids or tid == sampler_tid:
            continue
        c, w = cpu(tid)
        name = _native_names.get(tid)
        if name is not None or (c is not None and (c >= 0.5 or w >= 0.5)):
            others.append({"native_id": tid, "name": name, "comm": s1[tid][2], "cpu_pct": c, "runq_wait_pct": w})
    others.sort(key=lambda x: -(x["cpu_pct"] or 0))
    sc, sw = cpu(sampler_tid)
    out = {
        "process": process, "pid": os.getpid(), "seconds": round(dt, 2), "hz": hz, "samples": n,
        "sampler_late_ms": {"p50": _pct(late, 50), "p90": _pct(late, 90), "p99": _pct(late, 99),
                            "max": round(max(late), 2) if late else None,
                            "n_over_10": sum(x > 10 for x in late), "n_over_50": sum(x > 50 for x in late)},
        "sampler_cost": {"cpu_pct": sc, "runq_wait_pct": sw},
        "sample_ms": {"p50": _pct(cost, 50), "p99": _pct(cost, 99), "max": round(max(cost), 3) if cost else None},
        "threads": threads_out,
        "other_os_threads": others[:20],
        "late_suspects": [{"thread": t, "samples": k, "where": _fmt(s)} for (t, s), k in suspects.most_common(TOP)],
    }
    if folded:
        lines = []
        for ident, (name, _) in names.items():
            for s, k in run_stacks[ident].items():
                lines.append(f"{name};{_fmt(s)} {k}")
        out["folded_runnable"] = "\n".join(sorted(lines))
    out["aggregate_ms"] = round((time.perf_counter() - a0) * 1e3, 2)
    return out


class ControlSampler:
    """In a control process: ``start`` (on the server's ``profile`` command) runs a window in its own thread
    (``profile-sampler``) and returns at once. Done: the report into ``slot`` (``{"rid", "report"}``), then
    ``reply(rid, True, {"rid": rid})``; failed: ``reply(rid, False, (status, message))``. One window at a time:
    ``start`` raises ``RuntimeError`` while one runs."""

    def __init__(self, slot, reply):
        self.slot, self.reply = slot, reply

    def start(self, rid, seconds: float, hz: float, folded: bool = False) -> None:
        seconds, hz = _bounds(seconds, hz, "control")
        if not _busy.acquire(blocking=False):
            raise RuntimeError("a profile is already running in this control process")
        try:
            threading.Thread(target=self._run, args=(rid, seconds, hz, folded), name="profile-sampler",
                             daemon=True).start()
        except BaseException:
            _busy.release()
            raise

    @staticmethod
    def _sched() -> str:
        """SCHED_FIFO 1 for this thread if the loop (the main thread) is real time: woken at once, never ahead of
        another real-time thread. Else as it is."""
        try:
            main = threading.main_thread().native_id
            if os.sched_getscheduler(main) != os.SCHED_FIFO:
                return "SCHED_OTHER (the loop is not real time)"
            os.sched_setscheduler(0, os.SCHED_FIFO | getattr(os, "SCHED_RESET_ON_FORK", 0), os.sched_param(1))
            return "SCHED_FIFO 1"
        except AttributeError:
            return "SCHED_OTHER (not available on this OS)"
        except (OSError, ValueError) as e:
            return f"SCHED_OTHER ({type(e).__name__}: {e})"

    def _run(self, rid, seconds: float, hz: float, folded: bool) -> None:
        old = sys.getswitchinterval()
        try:
            sched = self._sched()
            sys.setswitchinterval(CONTROL_SWITCH_S)    # the loop yields the GIL within this: seen inside its tick
            try:
                out = _profile(seconds, hz, folded, "control")
            finally:
                sys.setswitchinterval(old)
            out["control"] = {"switch_interval_ms": CONTROL_SWITCH_S * 1e3, "default_switch_interval_ms": old * 1e3,
                              "sampler_sched": sched}
            try:
                self.slot.write({"rid": rid, "report": out})
            except ValueError:                      # too large for the slot: without the folded stacks
                out.pop("folded_runnable", None)
                out["folded_dropped"] = "too large for the report slot"
                self.slot.write({"rid": rid, "report": out})
            ok, payload = True, {"rid": rid}
        except Exception as e:  # noqa: BLE001 - answered, never lost
            ok, payload = False, (500, f"profile: {type(e).__name__}: {e}")
        finally:
            _busy.release()
        self.reply(rid, ok, payload)


def control_window(busy: threading.Lock, call, slot, seconds: float, hz: float, folded: bool) -> dict:
    """In a server process: one control-process window. ``call(seconds, hz, folded, timeout)`` sends the ``profile``
    command and waits for its reply (``{"rid": n}``); the report is then read from ``slot``."""
    seconds, hz = _bounds(seconds, hz, "control")
    if not busy.acquire(blocking=False):
        raise RuntimeError("a control-process profile is already running in this node")
    try:
        r = call(seconds, hz, folded, seconds + CONTROL_GRACE_S)
        rep = slot.read()
        if not isinstance(rep, dict) or rep.get("rid") != r.get("rid"):
            raise RuntimeError("the control process's report did not reach its slot")
        return rep["report"]
    finally:
        busy.release()


def add_profile_route(app) -> None:
    """``GET /debug/profile`` on a FastAPI app (``serve`` adds it to every node). ``process=control`` calls
    ``app.state.control_profile(seconds, hz, folded)`` if the node set one (404 otherwise)."""
    import asyncio

    from fastapi import HTTPException, Query

    if any(getattr(r, "path", None) == "/debug/profile" for r in app.routes):
        return

    async def debug_profile(seconds: float = Query(20.0, gt=0, le=MAX_SECONDS),
                            hz: Optional[float] = Query(None, gt=0, le=MAX_HZ,
                                                        description=f"default {SERVER_HZ:g} (server), {CONTROL_HZ:g} "
                                                                    f"(control: at most {CONTROL_MAX_HZ:g})"),
                            folded: bool = False,
                            process: str = Query("server", description="server | control (a proc node's control "
                                                                       "process)")):
        if process not in PROCESSES:
            raise HTTPException(400, f"process must be one of {', '.join(PROCESSES)}, not {process!r}")
        if process == "server":
            fn, hz = profile, (SERVER_HZ if hz is None else hz)
        else:
            fn = getattr(app.state, "control_profile", None)
            if fn is None:
                raise HTTPException(404, "this node has no control process (its loop, if any, is a thread of this "
                                         "process: process=server samples it)")
            hz = CONTROL_HZ if hz is None else hz
            if hz > CONTROL_MAX_HZ:
                raise HTTPException(400, f"process=control: hz at most {CONTROL_MAX_HZ:g} (each sample holds the "
                                         "GIL of a real-time loop)")
        try:
            return await asyncio.to_thread(fn, seconds, hz, folded)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except Exception as e:  # a node's RequestError (its control process down or silent): its status
            status = getattr(e, "status", None)
            if isinstance(status, int):
                raise HTTPException(status, str(e))
            raise

    app.add_api_route("/debug/profile", debug_profile, methods=["GET"], tags=["debug"],
                      summary="Sample every thread's stack for a while: where this node's CPU and waits go "
                              "(blocking for `seconds`; one at a time per process; process=control: a proc node's "
                              "control process)")
