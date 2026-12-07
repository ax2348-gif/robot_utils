"""A client of the swerve's twist channel (docs/swerve_node.md "Twist channel"): the fast path for ``POST /command``.

    tc = TwistClient(socket_path)            # e.g. GET /state twist_channel.socket
    tc.open(lease_token, "me")               # hello -> welcome (TwistError if refused / no answer)
    tc.send((0.2, 0.0, 0.0))                 # one sendto, never blocks; replies (nack / ack / bye) read here too
    tc.close()                               # bye

Not thread safe: one owner. Pure Python (``socket``, ``struct``); no HTTP.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from ..common import fastpath as F


class TwistError(RuntimeError):
    pass


class TwistClient:
    def __init__(self, path, *, local_dir: Optional[str] = None, client: str = "client"):
        self.path = str(path)
        d = local_dir or os.path.dirname(self.path)
        self.local = os.path.join(d, f"{client}-{os.getpid()}-{id(self) & 0xFFFF:04x}.twist.sock")
        self.sock = None
        self.session: Optional[int] = None
        self.welcome: Optional[dict] = None
        self.seq = 0
        self.closed_reason: Optional[str] = None     # the node's bye ended the session
        self.refusing: Optional[dict] = None         # the newest nack, until an ack (the node refuses commands)
        self.nacks = 0
        self.send_errors = 0
        self.last_error: Optional[str] = None

    def open(self, token: str, client: str = "client", timeout: float = 1.0) -> dict:
        """hello -> welcome. TwistError (the reason) if refused, no channel or no answer within ``timeout``."""
        if not os.path.exists(self.path):
            raise TwistError(f"no twist channel at {self.path}")
        self.sock = F.bind_dgram(self.local)
        try:
            self.sock.sendto(F.encode_control(F.hello(token, client)), self.path)
            end = time.monotonic() + timeout
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    raise TwistError(f"no welcome from the twist channel within {timeout:g} s")
                self.sock.settimeout(left)
                try:
                    data = self.sock.recv(4096)
                except TimeoutError:
                    continue
                if not F.is_control(data):
                    continue
                m = F.decode_control(data)
                if m["type"] == "welcome":
                    break
                if m["type"] == "refused":
                    raise TwistError(f"refused: {m.get('reason')}")
        except OSError as e:
            self.close(send_bye=False)
            raise TwistError(f"hello: {e}") from e
        except BaseException:
            self.close(send_bye=False)
            raise
        self.sock.setblocking(False)
        self.session, self.welcome, self.seq = int(m["session"]), m, 0
        self.closed_reason, self.refusing = None, None
        return m

    @property
    def is_open(self) -> bool:
        return self.sock is not None and self.session is not None and self.closed_reason is None

    def poll(self) -> None:
        """Read the node's replies: ``nack`` sets ``refusing``, ``ack`` clears it, ``bye`` sets ``closed_reason``."""
        sock = self.sock
        if sock is None:
            return
        while True:
            try:
                data = sock.recv(4096)
            except (BlockingIOError, InterruptedError):
                return
            except OSError as e:
                self.last_error = str(e)
                return
            try:
                m = F.decode_control(data)
            except F.PacketError:
                continue
            kind = m["type"]
            if kind == "nack":
                self.nacks += 1
                self.refusing = m
            elif kind == "ack":
                self.refusing = None
            elif kind in ("bye", "refused"):
                self.closed_reason = str(m.get("reason") or kind)

    def send(self, twist, mode: int = F.MODE_TWIST) -> bool:
        """One command (non-blocking): True if it went out. Replies are read first (``poll``)."""
        self.poll()
        if not self.is_open:
            return False
        self.seq += 1
        try:
            self.sock.sendto(F.pack_twist(self.session, self.seq, twist, mode), self.path)
            return True
        except OSError as e:                 # buffer full, node gone: counted, never raised
            self.send_errors += 1
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    def steer(self, direction) -> bool:
        return self.send(direction, F.MODE_STEER)

    def keepalive(self) -> bool:
        return self.send((0.0, 0.0, 0.0), F.MODE_KEEPALIVE)

    def close(self, send_bye: bool = True) -> None:
        if self.sock is not None:
            if send_bye and self.session is not None and self.closed_reason is None:
                try:
                    self.sock.sendto(F.encode_control(F.bye()), self.path)
                except OSError:
                    pass
            self.sock.close()
            self.sock = None
        self.session = None
        F.unlink_socket(self.local)
