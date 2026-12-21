# Record raw LiDAR with robot telemetry

Configure recording and a loopback service named `lidar` in the [client](client.md). Start the
[LiDAR node](lidar_node.md) separately. In `/nodes/recorder/` check **Include raw LiDAR**,
or POST `{"task":"Desk scan","lidar":true,"duration_s":30}` to `/nodes/recorder/start`.
The default is off. The recorder requests `/stream?streams=packets&every=true` on the configured
loopback port. It never opens the device or downloads a duplicate point cloud.

Check the LiDAR batch count and age. An HTTP connection can stay alive with only pings.
Drops count batches discarded by the node's reader queue, partial counts incomplete sweeps
retained in the file, and gaps count interrupted HTTP streams. These counters do not measure
every UDP loss. The recorder retries disconnected streams while the other streams continue.
The recent window at `/nodes/recorder/window/lidar.packets` exposes the original live records.

## Clock and replay

The recorder estimates robot minus workstation monotonic time with five exchanges against
`/nodes/estimator/time`. A missing initial estimate rejects the start. Updates run every
30 seconds. A missed update retains the previous estimate, whose uncertainty only applies at
the sync burst. Watch the sync age for growing drift risk.

The rotated files `lidar.packets.NNN.bin` keep the original packet bytes, timestamps, pose and
node metadata. Each frame gains `recording_sync` (seconds), `recording_source` and `t_recording`
on the robot timeline. The index and episode cutter use the last packet's mapped `t_sensor`
when available or its workstation receipt `t_capture`, plus the clock offset. If that estimate
goes backward, `recording_clamped` is true and the previous index time is reused. Use the
[original timestamps](lidar_timing.md) for finer reconstruction.

To view one segment, run the following from the checkout on an unused port.

```sh
PYTHONPATH=src .client/python -m robot_utils.nodes.lidar --name lidar_replay --port 8193 --replay /path/to/lidar.packets.000.bin
```

Replay feeds packet data at nominal cadence. For exact offline timing iterate the sorted segments
with `robot_utils.nodes.common.protocol.iter_records`, skipping ping records. The recorder's
timeline indexes raw batches. Use the separate LiDAR viewer for point clouds.

## Optional IMU and geometry

Select **LiDAR IMU** independently, or POST `{"task":"Desk scan","lidar":true,"lidar_imu":true}`.
The recorder gets `/imu/stream?raw=true` from the same loopback node. Check the batch age for
**each** stream. A spinning scanner can have no IMU samples. Live `window/lidar.imu` records
are unchanged. In `lidar.imu.NNN.bin`, every original float64 column is preserved, followed by
`t_recording` in robot monotonic seconds. It uses the shared sync estimate and each sample's
finite `t_sensor`, falling back to `t_capture`. The header counts clamped samples.

When the robot has a description node and this proxy supplies LiDAR, the proxy augments
`GET /nodes/description/description` with `lidars.lidar`, the nominal `lidar/sensor` frame and
its matrix in `frames_in_base`. The `lidar/imu` frame appears only with a calibrated transform.
Use `/nodes/description/transform?from=base&to=lidar/sensor` for a pose. Existing frame names
take precedence. A missing local node leaves the upstream description unchanged.

A recording with either LiDAR input takes the same geometry snapshot in `description.json`
at startup. Check the recorded mode and IMU calibration before using that snapshot. Geometry
received later is absent from that file. The robot model and URDF remain the upstream versions.
