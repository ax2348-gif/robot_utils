"""The swerve's twist channel: the streaming fast path for ``POST /command`` (docs/swerve_node.md "Twist channel").

Robot-local: one Unix datagram socket ``<runtime dir>/robot/<name>.twist.sock``, owner-only (0600), one receiver
thread (``common/fastpath_channel.py``); packets and control messages are ``common/fastpath.py``'s (``RUT1``). It
writes the same CommandSlot through the same checks as the HTTP route (``SwerveNode.write_command``); the control
tick cannot tell the two apart except by ``cmd_source`` (2 = fast).

- **Session:** ``hello`` with the swerve lease token (checked like the ``X-Lease-Token`` header: 401 none, 403 wrong
  or expired) -> ``welcome`` (``session``, ``lease_id``, ``command_timeout``, ``lease_heartbeat``, ``limits``) or
  ``refused``. One at a time; a new hello replaces it (the old client gets a bye). The client's ``bye`` closes it; the
  node closes it with ``bye`` + reason when the lease ends (released, lapsed) and at shutdown. Disable, e-stop and
  chocks leave it open: its commands are refused (``nack``) as the HTTP route refuses them, until the holder enables
  again.
- **Every datagram of the session** (its address, a newer ``seq``) renews the lease (``Lease.renew_holder``) before
  anything else, as an HTTP command renews it before its checks. ``seq`` strictly increases per session (older or
  equal: dropped, counted); it is the telemetry's ``cmd_seq``.
- **Replies:** none for an accepted command. A refused one gets ``nack`` (``seq``, the HTTP status, its detail);
  the first command accepted after refusals gets ``ack``. So a client knows "failing since" without a reply per
  command.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from ..common import fastpath as F
from ..common.fastpath_channel import Channel
from ..common.lease import LeaseError, RequestError
from .constants import COMMAND_TIMEOUT

if TYPE_CHECKING:
    from .node import SwerveNode

BAD_PACKET = ("size", "magic", "version", "json", "unbound", "control", "session")


@dataclass
class TwistSession:
    id: int
    lease_id: int
    client: str
    addr: str
    opened: float
    seq: int = 0                          # newest accepted seq
    t_last: Optional[float] = None        # newest accepted datagram (node clock)
    refusing: bool = False                # the last command was refused (the next accepted one is acked)
    counts: dict = field(default_factory=lambda: {"twists": 0, "steers": 0, "keepalives": 0, "nacks": 0})
    refused: dict = field(default_factory=dict)    # HTTP status -> count
    dropped: dict = field(default_factory=dict)    # addr / old -> count
    last_refusal: Optional[str] = None

    def public(self, now: float) -> dict:
        return {"id": self.id, "client": self.client, "lease_id": self.lease_id, "address": self.addr,
                "age": round(now - self.opened, 3), "seq": self.seq,
                "last_age": None if self.t_last is None else round(now - self.t_last, 4),
                "counts": dict(self.counts), "refused": {str(k): v for k, v in self.refused.items()},
                "dropped": dict(self.dropped), "last_refusal": self.last_refusal}


class TwistChannel(Channel):
    thread_name = "swerve-twist-channel"

    def __init__(self, node: "SwerveNode", path):
        super().__init__(path, self.datagram)
        self.node = node
        self._lock = threading.Lock()
        self.session: Optional[TwistSession] = None
        self.bad: dict = {}                 # datagrams without a session (or unreadable): reason -> count

    def stop(self) -> None:
        self.close_session("node shutting down")
        self.close()

    def public(self) -> dict:
        now = time.monotonic()
        s = self.session
        return {"socket": self.path, "open": self.sock is not None,
                "session": None if s is None else s.public(now), "bad": dict(self.bad)}

    # -- receiver thread ---------------------------------------------------------------------------------

    def datagram(self, data: bytes, addr) -> Optional[bytes]:
        if F.is_control(data):
            try:
                msg = F.decode_control(data)
            except F.PacketError as e:
                return self._bad(e.reason)
            kind = msg["type"]
            if kind == "hello":
                return self._hello(msg, addr)
            if kind == "bye":
                s = self.session
                if s is not None and addr and addr == s.addr:
                    self.close_session("bye from the client", notify=False)
                return None
            return self._bad("control")
        try:
            t = F.unpack_twist(data)
        except F.PacketError as e:
            return self._bad(e.reason)
        return self._command(t, addr)

    def _bad(self, reason: str) -> None:
        self.bad[reason] = self.bad.get(reason, 0) + 1
        return None

    def _hello(self, msg: dict, addr) -> Optional[bytes]:
        if not addr:
            return self._bad("unbound")          # nowhere to send replies: the client must bind its socket
        node = self.node
        client = str(msg.get("client") or "client")[:64]
        try:
            info = node.lease.check(msg.get("token"))
        except LeaseError as e:
            node.events.add(f"twist channel: hello from {client!r} refused: {e}", "warn")
            return F.encode_control(F.refused(str(e)))
        with self._lock:
            old = self.session
            sid = secrets.randbits(32) or 1
            while old is not None and sid == old.id:
                sid = secrets.randbits(32) or 1
            self.session = TwistSession(sid, info.lease_id, client, addr, time.monotonic())
        if old is not None and old.addr != addr:
            self.send(F.encode_control(F.bye("replaced by a new session")), old.addr)
        node.events.add(f"twist channel: session {sid} opened by {client!r} (lease {info.lease_id})"
                        + (f", replacing {old.id}" if old is not None else ""))
        return F.encode_control(F.welcome(sid, COMMAND_TIMEOUT * 1e3, node.limits(), lease_id=info.lease_id,
                                          command_timeout=COMMAND_TIMEOUT, lease_heartbeat=node.lease.heartbeat))

    def close_session(self, reason: str, notify: bool = True) -> None:
        """End the session (any thread). The command in the slot is left alone: it times out as an HTTP one does
        (a lease end has already stopped and disabled the base)."""
        with self._lock:
            s, self.session = self.session, None
        if s is None:
            return
        if notify:
            self.send(F.encode_control(F.bye(reason)), s.addr)
        self.node.events.add(f"twist channel: session {s.id} closed ({reason}); {s.counts['twists']} twists, "
                             f"{s.counts['nacks']} refused")

    def _command(self, t: F.Twist, addr) -> Optional[bytes]:
        with self._lock:
            s = self.session
            if s is None or t.session != s.id:
                return self._bad("session")
            if addr != s.addr:
                s.dropped["addr"] = s.dropped.get("addr", 0) + 1
                return None
            if t.seq <= s.seq:
                s.dropped["old"] = s.dropped.get("old", 0) + 1
                return None
            lease_ok = self.node.lease.renew_holder(s.lease_id) is not None
            if lease_ok:
                s.seq, s.t_last = t.seq, time.monotonic()
        if not lease_ok:                         # lapsed (the control tick ends it) or another lease: as HTTP's 403
            self.close_session("the lease ended")
            return None
        if t.mode == F.MODE_KEEPALIVE:
            s.counts["keepalives"] += 1
            return None
        try:
            if t.mode == F.MODE_TWIST:
                self.node.write_command((t.vx, t.vy, t.omega), t.seq, "fast")
                s.counts["twists"] += 1
            elif t.mode == F.MODE_STEER:
                self.node.write_command(None, t.seq, "fast", steer=(t.vx, t.vy, t.omega))
                s.counts["steers"] += 1
            else:
                raise RequestError(422, f"unknown mode {t.mode}")
        except RequestError as e:
            return self._nack(s, t.seq, e.status, str(e))
        except ValueError as e:                  # non-finite twist (the HTTP route's ValueError)
            return self._nack(s, t.seq, 422, str(e))
        if s.refusing:
            s.refusing = False
            return F.encode_control(F.ack(t.seq))
        return None

    def _nack(self, s: TwistSession, seq: int, status: int, reason: str) -> bytes:
        s.refusing = True
        s.counts["nacks"] += 1
        s.refused[status] = s.refused.get(status, 0) + 1
        s.last_refusal = f"{status}: {reason}"
        return F.encode_control(F.nack(seq, status, reason))
