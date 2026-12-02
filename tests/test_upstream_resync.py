"""Upstream's clock re-sync runs beside the stream, never pausing it (2026-12-02: an inline re-sync, 17 round trips
to the upstream's /time, paused the reading >0.3 s on the loaded Pi and the WBC held on a 0.31 s old pose)."""
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from robot_utils.nodes.estimator import node as est_node
from robot_utils.nodes.common.server import EventLog

SYNC_S = 0.4          # a slow re-sync (the Pi under teleop took >0.3 s)
PERIOD_S = 0.01       # 100 Hz rows


class FakeClient:
    syncs = 0

    def __init__(self, stop: threading.Event):
        self.stop = stop

    def sync(self):
        FakeClient.syncs += 1
        if FakeClient.syncs > 1:          # the first sync (before reading) is fast, the re-syncs slow
            time.sleep(SYNC_S)
        return SimpleNamespace(offset=0.001 * FakeClient.syncs, uncertainty=0.0005)

    def records(self, path, **params):
        while not self.stop.is_set():
            time.sleep(PERIOD_S)
            yield {}, b"", time.monotonic()

    def close(self):
        pass


def test_resync_does_not_pause_the_stream(monkeypatch):
    stop = threading.Event()
    FakeClient.syncs = 0
    monkeypatch.setattr(est_node, "SYNC_EVERY_S", 0.3)
    monkeypatch.setattr(est_node.NodeClient, "for_instance", classmethod(lambda cls, url, **kw: FakeClient(stop)))
    monkeypatch.setattr(est_node, "RowsDecoder", lambda: SimpleNamespace(decode=lambda h, p: np.zeros(1)))
    out: queue.Queue = queue.Queue()
    u = est_node.Upstream("swerve", "swerve", "/stream", out, EventLog())
    u.start()
    arrivals = []
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        try:
            out.get(timeout=0.5)
        except queue.Empty:
            break
        arrivals.append(time.monotonic())
    u.stop.set()
    stop.set()
    gaps = np.diff(arrivals)
    assert len(arrivals) > 100
    assert FakeClient.syncs >= 3                     # re-syncs happened meanwhile (each taking SYNC_S)
    assert gaps.max() < 0.1, gaps.max()              # inline, each re-sync paused the rows for SYNC_S
    assert u.status()["clock_offset"] > 0.001        # and their offsets are used
