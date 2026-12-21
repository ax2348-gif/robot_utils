"""ME450 mode-4 relative clock. See docs/lidar_timing.md for evidence and limits."""

import math
import struct
from collections import deque

from .codec import SIZE

# SDK's uint64 nanosecond interpretation does not fit this firmware.
STAMP = struct.Struct(">IIB")
MASK = (1 << 32) - 1


class DeviceClock:
    """Single-owner estimator. Instantiate afresh on each network connection.

    Minimum receipt offset over a recent window rejects positive queue delays.
    It includes unknown packetization and path delay. Never use as absolute sync.
    """

    def __init__(self):
        self._offsets = deque()
        self._last_tick = None
        self._last_rx = None
        self._last_estimate = None
        self._elapsed = 0
        self.resets = 0

    def _reset(self):
        if self._last_tick is not None:
            self.resets += 1
        self._last_tick = self._last_rx = self._last_estimate = None
        self._elapsed = 0
        self._offsets.clear()

    def update(self, raw: bytes, packet_t: tuple[float, ...], *, live=True):
        """Pass one contiguous packet group, including partial groups, exactly once."""
        if not packet_t or len(raw) != len(packet_t) * SIZE:
            raise ValueError("expected one receive time per ME450 packet")
        stamps = [STAMP.unpack_from(raw, i + 15) for i in range(0, len(raw), SIZE)]
        ticks = [tick for tick, _, _ in stamps]
        info = dict(
            mode=stamps[0][2],
            raw_valid=False,
            mapped=False,
            first_device_us=None,
            first_sensor=None,
            packet_device_us=None,
            span_us=None,
            excess_ms=None,
        )

        def result(status, estimate=None):
            info.update(status=status, resets=self.resets)
            return dict(t_device_us=ticks[-1] if info["raw_valid"] else None, t_sensor=estimate, timing=info)

        if any(mode != 4 or low != 0 for _, low, mode in stamps):
            self._reset()
            return result("unsupported")

        # A new revolution is a separate group. Only the fast scan cadence
        # should occur within a contiguous group, never the flyback interval.
        steps = [(y - x) & MASK for x, y in zip(ticks, ticks[1:])]
        if not steps or any(not 500 <= dt <= 800 for dt in steps):
            self._reset()
            return result("invalid")
        span = sum(steps)
        info.update(raw_valid=True, first_device_us=ticks[0], packet_device_us=ticks, span_us=span)
        if not live:
            self._reset()
            return result("replay")

        if not all(map(math.isfinite, packet_t)) or any(b < a for a, b in zip(packet_t, packet_t[1:])):
            self._reset()
            return result("invalid")
        if self._last_tick is not None:
            delta = (ticks[0] - self._last_tick) & MASK
            host_delta = packet_t[0] - self._last_rx
            if delta == 0 or delta > 1_000_000 or host_delta < 0 or abs(host_delta - delta * 1e-6) > 0.25:
                self._reset()
            else:
                self._elapsed += delta

        start = self._elapsed
        # Each block has its own receipt time. A burst delivered in one
        # scheduler tick is not a reliable set of equally spaced host samples.
        offset = min(rx - (start + ((tick - ticks[0]) & MASK)) * 1e-6 for rx, tick in zip(packet_t, ticks))
        self._elapsed += span
        self._last_tick, self._last_rx = ticks[-1], packet_t[-1]
        self._offsets.append((self._elapsed, offset))
        while self._elapsed - self._offsets[0][0] > 5_000_000:
            self._offsets.popleft()
        baseline = self._elapsed - self._offsets[0][0]
        # A wrong clock scale can look plausible packet-to-packet. Reject
        # sustained disagreement with host time outside a generous jitter budget.
        if baseline >= 2_000_000 and abs(offset - self._offsets[0][1]) > 0.15:
            self._reset()
            return result("warming")
        if len(self._offsets) < 4 or baseline < 500_000:
            return result("warming")
        first = min(o for _, o in self._offsets) + start * 1e-6
        if self._last_estimate is not None and first <= self._last_estimate:
            self._reset()
            return result("warming")
        last = first + span * 1e-6
        self._last_estimate = last
        info.update(first_sensor=first, mapped=True, excess_ms=max(0.0, (packet_t[-1] - last) * 1000))
        return result("mapped", last)
