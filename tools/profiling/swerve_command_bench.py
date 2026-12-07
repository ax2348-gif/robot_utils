#!/usr/bin/env python3
"""Per-command CPU cost of the swerve's command paths, HTTP vs the twist channel (local; no hardware, no robot):
swerve_command_bench.py [SECONDS] [BURST]

Starts a swerve node (``--sim``: virtual SPARKs) in a subprocess under a private runtime dir and drives it as the WBC
does (wbc/links.py SwerveBase: lease, limits, enable, then ``send`` per tick), per path (HTTP: ``POST /command`` from
the sender thread over the node's unix socket; datagram: the twist channel):

- **100 Hz** for SECONDS (default 10): the WBC's rate;
- **burst**: BURST commands (default 5000) back to back (HTTP: each waits for its answer; datagram: paced at 2 kHz,
  the macOS socket buffer is 4 KB).

CPU per command on each end:

- client: this process (``time.process_time``, all threads: the sender thread on HTTP), minus its idle rate (~0);
- node: the threads that carry commands, measured inside the node process (its whole-process CPU is dominated by the
  control loop and the simulated SPARKs, ~30% of a core, too noisy for tens of microseconds): the main thread (the
  uvicorn event loop: every HTTP request) and the twist channel's receiver (``Channel._drain``: the recvfrom, the
  handler, a reply), each read with ``time.thread_time`` in that thread. Both include the CommandSlot write.

Prints one JSON line and a table.
"""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
NAME = "benchsw"


# -- node side (the child: python swerve_command_bench.py --node STATEFILE) ----------------------------------------

def node_main(statefile: str) -> None:
    sys.path.insert(0, SRC)
    from robot_utils.nodes.common import fastpath_channel as FC
    rx = {"cpu": 0.0, "calls": 0}
    lock = threading.Lock()
    drain = FC.Channel._drain

    def timed_drain(self, buf, view):
        t0 = time.thread_time()
        drain(self, buf, view)
        with lock:
            rx["cpu"] += time.thread_time() - t0
            rx["calls"] += 1
    FC.Channel._drain = timed_drain

    def dump(*_):                                  # SIGUSR1, run on the main thread: its CPU now
        with open(statefile + ".tmp", "w") as f:
            json.dump({"main": time.thread_time(), "rx": rx["cpu"], "rx_calls": rx["calls"]}, f)
        os.replace(statefile + ".tmp", statefile)
    signal.signal(signal.SIGUSR1, dump)
    from robot_utils.nodes.swerve.__main__ import main
    sys.argv = ["swerve", "--sim", "--name", NAME]
    main()


# -- client side ---------------------------------------------------------------------------------------------------

def bench(seconds: float, burst: int) -> None:
    rt = tempfile.mkdtemp(prefix="rubench")
    os.environ["XDG_RUNTIME_DIR"] = rt             # this process (the client) and the node agree on it
    sys.path.insert(0, SRC)
    from robot_utils.nodes.common.client import NodeClient
    from robot_utils.nodes.wbc.links import SwerveBase

    statefile = os.path.join(rt, "cpu.json")
    node = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--node", statefile], env=dict(os.environ),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def node_cpu():
        try:
            os.unlink(statefile)
        except FileNotFoundError:
            pass
        node.send_signal(signal.SIGUSR1)
        end = time.monotonic() + 2
        while time.monotonic() < end:
            try:
                with open(statefile) as f:
                    d = json.load(f)
                return d["main"] + d["rx"]
            except (FileNotFoundError, ValueError):
                time.sleep(0.002)
        raise RuntimeError("the node did not report its CPU")

    def wait_up():
        end = time.monotonic() + 30
        while time.monotonic() < end:
            try:
                with NodeClient(NAME, timeout=1.0) as c:
                    st = c.get("/state")
                    if st["state"] == "running" and st["twist_channel"] and st["twist_channel"]["open"]:
                        return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.2)
        raise SystemExit("the swerve node did not come up")

    def twist(n):
        return (0.2 * math.sin(n / 50), 0.1 * math.cos(n / 70), 0.3 * math.sin(n / 30))   # inside the soft limits

    def paced(send, rate, secs=None, count=None):
        """(wall s, node CPU s, client CPU s, commands) at ``rate`` (send None: idle) for ``secs`` or ``count``."""
        n, period = 0, 1.0 / rate
        n0 = node_cpu()
        t0, c0 = time.monotonic(), time.process_time()
        nxt = t0
        while (secs is None or time.monotonic() - t0 < secs) and (count is None or n < count):
            if send is not None:
                send(twist(n))
            n += 1
            nxt += period
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
        wall, dc = time.monotonic() - t0, time.process_time() - c0
        time.sleep(0.05)                           # the node drains what is queued
        return wall, node_cpu() - n0, dc, (n if send is not None else 0)

    def burst_http(base):
        c = base.client
        n0 = node_cpu()
        t0, c0 = time.monotonic(), time.process_time()
        for i in range(burst):
            c.command(*twist(i))
        wall, dc = time.monotonic() - t0, time.process_time() - c0
        return wall, node_cpu() - n0, dc, burst

    try:
        wait_up()
        res = {"idle0": paced(None, 100.0, seconds)}
        for k, transport in (("http", "http"), ("datagram", None)):
            base = SwerveBase(NAME, transport=transport)
            base.open("bench", 0.5, 1.0)
            assert base.transport == ("http" if transport else "datagram"), base.status()
            time.sleep(0.5)
            res[f"{k}_100hz"] = paced(base.send, 100.0, seconds)
            res[f"{k}_burst"] = burst_http(base) if k == "http" else paced(base.send, 2000.0, count=burst)
            st = base.status()
            assert st["errors"] == 0, st
            base.close(disable=True)
            time.sleep(1.0)
        res["idle1"] = paced(None, 100.0, seconds)
        iw = res["idle0"][0] + res["idle1"][0]
        idle_node, idle_cli = (res["idle0"][1] + res["idle1"][1]) / iw, (res["idle0"][2] + res["idle1"][2]) / iw
        out = {"seconds": seconds, "burst": burst, "python": sys.version.split()[0], "platform": sys.platform,
               "idle": {"node_cmd_threads_pct": round(100 * idle_node, 3), "client_pct": round(100 * idle_cli, 3)}}
        for k in ("http_100hz", "datagram_100hz", "http_burst", "datagram_burst"):
            wall, dn, dc, n = res[k]
            out[k] = {"commands": n, "wall_s": round(wall, 3),
                      "node_us_per_cmd": round(1e6 * (dn - idle_node * wall) / n, 1),
                      "client_us_per_cmd": round(1e6 * (dc - idle_cli * wall) / n, 1),
                      "node_pct": round(100 * dn / wall, 2), "client_pct": round(100 * dc / wall, 2)}
        print(json.dumps(out))
        print(f"{'':16}{'node us/cmd':>13}{'client us/cmd':>15}{'node %core':>12}{'client %core':>14}")
        for k in ("http_100hz", "datagram_100hz", "http_burst", "datagram_burst"):
            o = out[k]
            print(f"{k:16}{o['node_us_per_cmd']:>13}{o['client_us_per_cmd']:>15}{o['node_pct']:>12}"
                  f"{o['client_pct']:>14}")
    finally:
        node.terminate()
        try:
            node.wait(10)
        except subprocess.TimeoutExpired:
            node.kill()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--node":
        node_main(sys.argv[2])
    else:
        bench(float(sys.argv[1]) if len(sys.argv) > 1 else 10.0, int(sys.argv[2]) if len(sys.argv) > 2 else 5000)
