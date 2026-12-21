# ME450 inertial stream

The owner opens the IMU receiver only on its identity-checked ME450 TCP session. Each accepted UDP packet produces paired acceleration (m/s²) and angular velocity (rad/s) in the **IMU frame**, in XYZ order. The receiver converts the measurement units to SI. Bias correction, gravity removal, alignment to the base and time synchronization are separate operations.

## Transport

- Verify firmware (020B) and full scales (0223, two big-endian uint16 values). The SDK enumerates 25, 50, 100 and 200 Hz. This receiver defaults to 100 Hz.
- Bind a dedicated UDP socket to the TCP client's local IPv4 address, with an OS-selected port. Accept packets only from the device IP. As in the SDK the firmware learns the actual receive port over TCP. There is no cloud handshake on this socket.
- Set IMU rate to zero (0113), set destination port (0112), then request the rate in Hz (0113). Payloads are big-endian 32-bit integers. On clean exit set the IMU rate to zero. These are transient stream commands. No configuration save or calibration write is sent.
- Unknown firmware, unsupported full scales, a clean negative acknowledgment on a required operation, or an unavailable UDP socket leave the cloud running. A missing calibration still allows raw IMU samples. Invalid UDP packets are discarded. Two seconds without valid packets produces a diagnostic. Corrupt or interrupted TCP replies invalidate the shared session and require reconnection.

## Packet and timing

The 68-byte packet contains a 40-byte network-order header, six little-endian float32 values (gyro first, then acceleration), and four FE bytes. The model byte must be 1 and format byte 0. Firmware 1.0.0.6 reports degrees/s and g, converted using π/180 and 9.80665 respectively. On the installed V1.0.0.7 unit, acceleration is already metric but the gyro still reports degrees/s. The receiver converts all three gyro channels to rad/s. Both accept an optional V prefix. Temperature uses 0.01 °C per count per SDK.

The SDK flags the IMU timestamp as invalid. Use **host monotonic receive time** for ordering on the receiving host. The raw 64-bit field at offset 15, sync mode byte and frame index remain available for investigation. Neither the field name nor sync mode proves that this clock is synchronized to the cloud. A requested rate is not a measurement of delivered frequency.

## Bidirectional yaw check, 2026-12-21

The two original recorder sessions were captured with lidar node 1.2.0. Their
**LiDAR IMU** gx, gy, gz columns contain degrees/s despite the rad/s label.
Multiply those three columns by π/180 once for SI. Leave camera data and
accelerations unchanged. Starting with 1.2.1, stream headers carry
`lidar_node_version` and the values are converted at decode time.

| Session | Scan yaw | LiDAR gyro | Estimator yaw | Wheel yaw |
| --- | ---: | ---: | ---: | ---: |
| 20261221-004552-922a1bf6 | +16.46° | +16.52° | +16.81° | +19.59° |
| 20261221-004732-fb71e3a1 | −15.27° | −15.33° | −15.24° | −16.72° |

Integrate the paired samples at 100 Hz after subtracting each run's stationary
mean rate and projecting onto the initial mean specific-force direction. The
device frame counters were contiguous. Identify movement by absolute wheel
yaw rate over 0.04 rad/s and include 0.32 s on either side. For the scan check,
align stationary clouds before and after motion using yaw and XYZ translation,
excluding returns within 1 m of the sensor and the floor. Starting ICP from
wheel and estimator yaw gave results within 0.03° of each other per turn.
Direct initial-to-final scan alignment gave about +1.14° net. This checks the
yaw scale, not full extrinsics, timing, bias stability or absolute heading.

## Device calibration

On 1.0.0.7 the optional GET 0224 reads the packed 976-byte single-IMU calibration. The sixteen doubles at offset 848 form a row-major homogeneous transform. The SDK copies the first three rows to OBExtrinsic, whose translation is specified in millimetres. The callback emits metres, using `p_lidar = rotation @ p_imu + translation_m`. This transform positions the IMU origin. For vectors only the rotation applies. Accelerations at another point on a rotating robot also depend on the lever arm.

Unknown layouts, nonfinite entries, non-rigid matrices, translations over 200 mm per axis and the SDK identity fallback produce no transform. These checks cannot verify physical calibration. Before fusion, compare stationary gravity against the expected mounting orientation and check axis signs, bias and clock offsets in a recorded motion.

## OrbbecSDK_v2 evidence

- [LiDARDevice.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/lidar/LiDARDevice.cpp#L340-L458) lists sample rates and accepted full scales.
- [LiDARImuStreamer.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/component/sensor/lidar/LiDARImuStreamer.cpp) specifies stream commands, packet layout, invalid device timestamp and firmware-specific units.
- [LiDARAlgParamManager.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/device/lidar/LiDARAlgParamManager.cpp#L40-L94) defines firmware eligibility and IMU-to-LiDAR transform direction.
- [IMUCorrector.cpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/filter/publicfilters/IMUCorrector.cpp#L14-L40), [InternalTypes.hpp](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/src/shared/InternalTypes.hpp#L182-L204) and [ObTypes.h](https://github.com/orbbec/OrbbecSDK_v2/blob/f5d59930ccb9a189f200e58fba4e2ae42664792d/include/libobsensor/h/ObTypes.h#L475-L521) define the binary layout, default identity and translation units.
