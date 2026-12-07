"""Transport of the arm's INTERNAL joint channel (docs/arm.md "Internal joint channel"): one Unix datagram socket
``<runtime dir>/robot/<name>.joint.sock``, owner-only (0600), and one receiver thread (``common/fastpath_channel.py``,
shared with the swerve's twist channel). The handler is ``JointStream.stream_datagram``; the control thread sends
the state packets with ``send``.
"""
from __future__ import annotations

from ..common.fastpath_channel import RECV_MAX, Channel  # noqa: F401 (RECV_MAX re-exported)


class JointChannel(Channel):
    thread_name = "arm-joint-channel"
