"""Between the quest_teleop node's two processes (docs/quest_teleop_node.md "Processes"): the shared-memory layout
(``common/ipc.py``'s cells) and the record format of the data channel.

- ``beats``: the heartbeats, the control process's pid, the server's "a page reads /state" time.
- ``live`` (slot, control -> server, written when it changes, checked every loop iteration): the little the
  server's own parts need at once (haptics, sim aids, episodes, the WBC poll's watchdog): the client state, armed,
  the tier, the engaged hands, the pairing, the operator's input active, the latch's ``disabled_by_client``.
- ``snap`` (slot, control -> server, ``SNAP_HZ`` while a page reads /state, else ``SNAP_IDLE_HZ``; after every command):
  the control side's /state (``QuestTeleopNode.control_state``) and its ``cfg``.
- ``wbc`` (slot, control -> server, each new WBC stream row: 100 Hz): ``(t_recv, row)``.
- ``rows`` (ring, control -> server, 20 Hz): the node's own rows (``/stream``).

Commands (server -> control) and their replies are pickled datagrams on one ``Port`` pair (``ready`` too). Everything
else the control process tells the server goes, in the order it happened, on a second pair (``data``): its messages
(events, the buttons, aborts, enable / disable, faults, auto stops, state changes, the haptics block) and, only while
the server wants them, the operator stream's records (each headset frame's line as received, each datagram, each
hint record); queued in the control process (``DATA_QUEUE``) while the server's socket is full, never blocking the
loop. One channel: the operator stream keeps the in-process order (an event between the frame that caused it and
the next datagram). The records queued during one loop iteration leave together, as one datagram
(``BATCH_BYTES`` at most: ``pack_batch``), after the step's datagram to the WBC.
"""
from __future__ import annotations

import pickle
import struct

from ..common.ipc import Beats, Port, Ring, SharedFile, Slot  # noqa: F401  (re-exported)
from ..common.ipc import runtime_dir as _runtime_dir

# Beats cells
SRV_HB = 0        # the server process's heartbeat (time.monotonic)
CTL_HB = 1        # the control process's heartbeat (every loop iteration)
CTL_PID = 2
SNAP_WANT = 3     # the server read /state at this time: snapshots at SNAP_HZ for SNAP_WANT_S after it
N_BEATS = 16

SNAP_HZ = 20.0
SNAP_IDLE_HZ = 1.0
SNAP_WANT_S = 3.0
DATA_QUEUE = 20000          # records queued in the control process while the server does not take them (~4 min of
                            # frames at 72 Hz with their datagrams)

# data channel records: one byte of type, then
REC_HEADSET = b"H"          # t_rx (float64), the frame's line as received
REC_MSG = b"M"              # a pickled message tuple (("ev", ...), ("rec", record), ...)
_T = struct.Struct("<d")
_N = struct.Struct("<I")
BATCH_BYTES = 60000         # records packed into one datagram up to this size (Linux: wmem_max 208 KiB by default)


def runtime_dir() -> str:
    return _runtime_dir("qt-")


class Shared(SharedFile):
    def __init__(self, path: str, width: int, create: bool):
        super().__init__(path, [("beats", "beats", N_BEATS),
                                ("live", "slot", 1 << 14),
                                ("snap", "slot", 1 << 20),
                                ("wbc", "slot", 1 << 16),
                                ("rows", "ring", (256, width))],
                         create)


def pack_headset(t_rx: float, raw: bytes) -> bytes:
    return REC_HEADSET + _T.pack(t_rx) + raw


def pack_msg(msg: tuple) -> bytes:
    return REC_MSG + pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)


def pack_batch(records) -> bytes:
    """Records as one datagram: each prefixed by its length."""
    return b"".join(_N.pack(len(r)) + r for r in records)


def split_batch(data: bytes):
    """The records of one datagram (``pack_batch``)."""
    i, n = 0, len(data)
    while i + 4 <= n:
        k = _N.unpack_from(data, i)[0]
        yield data[i + 4:i + 4 + k]
        i += 4 + k


def unpack(data: bytes):
    """("headset", t_rx, raw line) or ("msg", tuple, None)."""
    kind = data[:1]
    if kind == REC_HEADSET:
        return "headset", _T.unpack_from(data, 1)[0], data[1 + _T.size:]
    if kind == REC_MSG:
        return "msg", pickle.loads(data[1:]), None
    raise ValueError(f"unknown record type {kind!r}")
