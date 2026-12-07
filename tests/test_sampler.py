"""common/sampler: the on-demand stack sampler and its /debug/profile route."""
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robot_utils.nodes.common import sampler


def _busy(stop):
    while not stop.is_set():
        sum(i * i for i in range(2000))


def _sleepy(stop):
    while not stop.is_set():
        time.sleep(0.01)


def test_profile_attributes_cpu_and_sleep_to_named_threads():
    stop = threading.Event()
    ths = [threading.Thread(target=_busy, args=(stop,), name="spinner", daemon=True),
           threading.Thread(target=_sleepy, args=(stop,), name="napper", daemon=True)]
    for t in ths:
        t.start()
    try:
        out = sampler.profile(seconds=1.0, hz=100)
    finally:
        stop.set()
    by = {t["name"]: t for t in out["threads"]}
    assert out["samples"] >= 50 and out["sampler_late_ms"]["p50"] is not None
    spin, nap = by["spinner"], by["napper"]
    assert spin["native_id"] and spin["samples"] >= 50
    assert any("_busy" in s["stack"] for s in spin["runnable_stacks"] + spin["sleeping_stacks"])
    assert any("_sleepy" in s["stack"] for s in nap["sleeping_stacks"])
    if spin["cpu_pct"] is not None:                    # Linux (/proc): the spinner burns CPU, the napper doesn't
        assert spin["cpu_pct"] > 20 and spin["runnable_pct"] > nap["runnable_pct"]
        assert (nap["cpu_pct"] or 0) < spin["cpu_pct"]


def test_profile_route_one_at_a_time_and_bounds():
    app = FastAPI()
    sampler.add_profile_route(app)
    sampler.add_profile_route(app)                     # idempotent
    assert sum(getattr(r, "path", "") == "/debug/profile" for r in app.routes) == 1
    c = TestClient(app)
    r = c.get("/debug/profile", params={"seconds": 0.5, "hz": 50, "folded": True})
    assert r.status_code == 200 and "folded_runnable" in r.json() and r.json()["hz"] == 50
    assert c.get("/debug/profile", params={"seconds": 999}).status_code == 422
    assert sampler._busy.acquire(blocking=False)
    try:
        assert c.get("/debug/profile", params={"seconds": 0.5}).status_code == 409
    finally:
        sampler._busy.release()
    assert c.get("/debug/profile", params={"process": "x"}).status_code == 400
    r = c.get("/debug/profile", params={"seconds": 0.5, "process": "control"})     # no control process here
    assert r.status_code == 404 and "process=server" in r.json()["detail"]


class _Slot:
    def __init__(self):
        self.v = None

    def write(self, v):
        self.v = v

    def read(self):
        return self.v


def test_control_sampler_answers_through_the_slot_and_one_window_at_a_time():
    """The control process's side (ControlSampler, in its own thread) and the server's (control_window), wired
    directly; the arm's and the WBC's proc tests run them across the two processes."""
    slot, replies = _Slot(), []
    done = threading.Event()
    cs = sampler.ControlSampler(slot, lambda rid, ok, p: (replies.append((rid, ok, p)), done.set()))
    stop = threading.Event()
    th = threading.Thread(target=_busy, args=(stop,), name="spinner", daemon=True)
    th.start()

    def call(seconds, hz, folded, timeout):
        assert timeout == seconds + sampler.CONTROL_GRACE_S
        cs.start(7, seconds, hz, folded)
        with pytest.raises(RuntimeError):                       # one window at a time
            cs.start(8, seconds, hz, folded)
        assert done.wait(timeout)
        return replies[-1][2]
    try:
        rep = sampler.control_window(threading.Lock(), call, slot, 0.6, 500, True)   # hz capped
    finally:
        stop.set()
    assert replies == [(7, True, {"rid": 7})] and slot.v["rid"] == 7
    assert rep["process"] == "control" and rep["hz"] == sampler.CONTROL_MAX_HZ and "folded_runnable" in rep
    spin = {t["name"]: t for t in rep["threads"]}["spinner"]
    assert spin["samples"] > 20 and any("_busy" in s["stack"] for s in spin["runnable_stacks"] + spin["sleeping_stacks"])
    assert all(f["pct"] < 100 for f in spin["functions"])      # the always-there frames left out
    assert rep["sample_ms"]["p50"] is not None and rep["aggregate_ms"] >= 0
    lock = threading.Lock()
    lock.acquire()
    with pytest.raises(RuntimeError):                          # the server's own lock: refused before sending
        sampler.control_window(lock, call, slot, 0.6, 50, False)
