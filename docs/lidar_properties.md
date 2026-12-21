# Pulsar ME450 property readback

Use the LiDAR node's property refresh. The node owns the sensor and serializes requests on its existing TCP socket. This module opens no connections, starts no streams, and performs no background polling. Fake mode simulates a subset in memory. The Python tests use scripted TCP replies, including a simulated write. Hardware write behavior and any persistence across power cycles remain unverified.

| Property | GET | SET exposed | Interpretation |
| --- | --- | --- | --- |
| model, firmware | 020A, 020B | — | NUL-padded ASCII |
| repetitive_scan_mode | 0274 | 0173 | 0 non-repetitive, 1 repetitive ×1, 2 ×2, 3 ×4 |
| tail_filter_level | 0218 | 0111 | 0 off, 1–5 filter level |
| scan_speed, motor_spin_speed | 0205, 0210 | — | configured rpm and raw motor register (scale unverified) |
| warning_info | 020E | — | raw warning bits |
| mems_fov, mems_frequency | 0270, 0271 | — | degrees and Hz |
| mcu_temperature_raw, apd_temperature_raw | 0211, 0215 | — | unscaled registers |

Opcodes are hexadecimal. Integers use 32-bit network byte order. MEMS floats use little-endian IEEE 754. The ranges shown in the UI come from SDK definitions. Each refresh fetches current register values. A fully consumed negative acknowledgment for an optional register produces an error row. Invalid framing, CRC, malformed payloads, and transport failures abort the operation. The owner should discard the connection on protocol or transport failure.

A write first checks the model, firmware, and current register value. The allowlist covers 1.0.0.6 and the observed V1.0.0.7. Both control registers were readable on this unit. Only simulated writes have been tested. Other firmware remains read-only until reviewed. A rejected read or out-of-range current value disables that control. The module skips unchanged values, sends at most one SET and verifies it with a fresh GET. If confirmation fails, refresh before deciding whether to retry. No reboot, apply, save, network, motor, or MEMS command is sent by the property setter.

A successful readback confirms the register alone. The SDK also applies tail filtering in a host-side point filter. This raw receiver does not run that filter. Compare captures before inferring a change to raw data. Similarly, a scan mode multiplier describes the scan pattern and should not be used as the frame rate. The SDK registers scan speed for internal use and advertises only a 20 Hz stream in this device implementation. Its generic speed range is insufficient evidence of other supported ME450 speeds.

## Evidence in OrbbecSDK_v2

- [ME450 controls example](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/examples/lidar_examples/2.lidar_device_control/README.md#L93-L120) lists public access and demonstrates a tail-level write and readback.
- [LiDARPropertyAccessor.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/component/property/LiDARPropertyAccessor.cpp) maps IDs, ranges, and repetitive scan labels.
- [LiDARProtocol.hpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/protocol/LiDARProtocol.hpp) and [LiDARProtocol.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/protocol/LiDARProtocol.cpp#L231-L351) define wire opcodes and payload encoding.
- [LiDARDevice.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/lidar/LiDARDevice.cpp) registers permissions, configures the host filter on writes, and declares stream profiles. [LiDARStreamer.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/component/sensor/lidar/LiDARStreamer.cpp#L266-L284) reads the tail level on stream setup.
