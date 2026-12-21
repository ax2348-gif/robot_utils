# ME450 timing on the fixed mast

The driver keeps the workstation monotonic receive clock even when the sensor clock
is unusable. For movement, use the block stamps and distinguish device timing from
clock alignment. A scan takes time.

## Observed format

[ME450 datasheet §4.4.2, table 4-4-2](https://www.orbbec.com/wp-content/uploads/2025/08/Orbbec-Pulsar-Series-ME450-Datasheet-V1.0.pdf#page=15)
places the timestamp at zero-based bytes 15–22 and associates it with the first
laser firing of a block. It lists microseconds. [OrbbecSDK_v2 LiDARStreamer.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/main/src/device/component/sensor/lidar/LiDARStreamer.cpp)
describes a network-order 64-bit nanosecond field but falls back to host time.
Neither describes the observed mode byte 4.

On this unit the **first four bytes** are consistent with a big-endian microsecond
counter. The next four bytes were zero across 30,000 packets. Two stationary captures
with the same 20 Hz profile gave the following figures. Rates use the first and last
host timestamps and include network jitter.

| Source | Packets | Ticks per host second | Typical adjacent block step | Median same-block step |
| --- | ---: | ---: | ---: | ---: |
| USB Ethernet first-light PCAP | 6,000 | 999,969 | 633 µs | 49,971 µs |
| Workstation UDP over WLAN | 24,000 | 999,924 | 632 µs | 49,970 µs |

The 400 complete WLAN sweeps spanned a median 37.298 ms from the first to the last
block stamp. The last block to next first block gap was around 12.68 ms. Dividing
50 ms uniformly across 60 blocks would smear the missing sector over the visible
scan. The exact firing phase and individual ray timing remain unvalidated.

## Reading the result

- `t_capture` remains host receipt of the final packet. `t_device_us` is its
  raw first-point counter. `timing.packet_device_us` preserves block order.
  `timing.raw_valid` requires mode 4, zero low words, and adjacent increments
  of 500–800 µs within one group. A single packet cannot establish cadence.
- `t_sensor` estimates the final block time in host monotonic seconds.
  `timing.first_sensor` is the corresponding first block. For intermediate blocks
  add `((tick - first_device_us) % 2**32) * 1e-6` seconds to the first estimate.
  This modulo handles a plausible natural wrap. The actual rollover policy has
  not been observed. A jump or restart that fails plausibility checks resets the fit.
- `timing.mapped` is false and both estimates are null during warmup, replay,
  synthetic input or failed checks. A new receiver connection starts a new fit.
  Archive the original frame metadata for offline alignment.
- For live data, subtract elapsed device seconds from each packet receipt, then
  take the minimum offset over the most recent five device seconds. Wait for
  half a second of history. This one-way estimate includes unknown fixed latency,
  including packet formation. `timing.excess_ms` is excess final-packet delay
  relative to that lower envelope. No assertion of PTP lock or absolute accuracy.

On the WLAN sample 389 sweeps yielded estimates after warmup without resets.
Inter-arrival times for those sweeps ranged from 1.78 to 117.05 ms. Estimated
intervals ranged from 49.90 to 50.11 ms. Median excess was 2.34 ms and the
95th percentile was 43.17 ms. The narrow mapped intervals reflect the fitted
model, not an independent measurement of synchronization error.

To reproduce the check, record `streams=packets&every=true` through the proxy for
20 seconds. Feed each raw frame payload and its original `packet_t` array into
one fresh `DeviceClock.update` in sequence. Offline reconstruction of historical
clock estimates needs the **original** host receive timestamps. Replay wall
time must never be used as their replacement.
