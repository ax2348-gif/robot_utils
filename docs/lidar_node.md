# Pulsar ME450 on the workstation

Run the receiver and the workstation proxy in separate terminals from the checkout.
The receiver starts acquisition automatically. The proxy, node page and point cloud
tool can each close without interrupting other subscribers. No lease or sudo is required.
Use a Mac terminal with Local Network access. Stop any old direct viewer first.

```sh
PYTHONPATH=src .client/python -m robot_utils.nodes.lidar
```

```sh
./client
```

Use Python 3.12 with the frontend dependencies in place of .client/python if needed.
The receiver uses the standard lidar Unix socket and 127.0.0.1 port 8192. In a custom
.client/client.yaml add `{name: lidar, kind: loopback, port: 8192}` under client_nodes.
The proxy checks the upstream inventory for name conflicts. If the robot is offline,
the [direct status page](http://127.0.0.1:8192/) still works.

- [LiDAR node](http://127.0.0.1:8189/nodes/lidar/) shows link status, complete sweep rate,
  packet counters, nominal pose, raw downloads and event history.
- [Point cloud](http://127.0.0.1:8189/tools/point_cloud.html) renders locally in the browser.
  The only live input is the proxied cloud stream. Use one sweep when moving.
  The near cutoff is a display filter. Pausing or hiding the tab releases its subscription.
- Ctrl-C in the receiver requests stream-off. Abrupt termination can leave transmission active.
  Only run one receiver against this sensor, including across computers. A new handshake
  can redirect the stream. Startup leaves the scan profile unchanged.
- Run with --fake to synthesize packets or --replay FILE to loop a raw recording.
  Replay preserves payloads but generates new arrival times at nominal 1200 packets/s.
  Use the original file for mapping. The node labels all frames with the source mode.

## Read and record

The common NodeClient time sync maps the workstation's monotonic clock to the
calling process. For comparisons with robot odometry, sync both nodes from the same
client. This does not measure Wi-Fi delay or acquisition time.

```python
from robot_utils.nodes.lidar.client import LidarClient

with LidarClient("http://127.0.0.1:8189/nodes/lidar") as lidar:
    print(lidar.sync())
    print(lidar.get("/state"))
    lidar.record_packets("desk.ru", seconds=10)
    for header, xyzi, t_recv in lidar.clouds():
        print(header["seq"], xyzi.shape, header["dropped"])
        break
```

GET /meta, /time, /health, /state, /events, /docs and /extrinsics follow node
conventions. Health indicates liveness. Check state, age_s and mode for freshness.
GET /frame/cloud or /frame/packets returns a common binary frame or HTTP 503 when
older than max_age (default 0.25 s). GET /stream?streams=cloud,packets supports
latest delivery or every=true for bounded ordered delivery, with max_backlog
(default 60 frames, also bounded by 32 MiB) and optional duration_s. Inactive
streams send ping records. As on the camera, seq is per stream, frameset joins
outputs and dropped counts missed published frames on that subscription.

- cloud is a complete scan of valid returns as little-endian float32 rows
  [x, y, z, strength]. Coordinates are metres in the nominal base frame.
  Strength is an SDK-style 0–255 estimate, not calibrated radiometry.
- packets preserves every accepted 1,044-byte spherical UDP payload in receive order.
  A full group has 60 blocks. Gaps and starts midway through a scan yield partial
  groups marked complete=false. They never become full clouds. Sequence breaks
  include reordering. Check discontinuities, invalid, dropped and complete separately.
  Use streams=packets&every=true for recording. The browser download and Python
  client are standalone captures, outside the proxy's multi-sensor recorder.

Parse raw recordings with robot_utils.nodes.common.protocol.iter_records.
Each frame's packet_t holds one host monotonic time per datagram. t_first and
t_capture bracket the first and last receives. t_device_us is the last valid block
tick and t_sensor estimates its workstation time after warmup. Both are nullable.
See [clock evidence and limits](lidar_timing.md). Neither the node nor browser
deskews moving scans.

For coordinated capture use **Include raw LiDAR** on the [recorder](http://127.0.0.1:8189/nodes/recorder/).
The [recording guide](lidar_recording.md) covers alignment to the robot and packet replay.

## Configuring acquisition

GET /catalog describes the supported profile. GET /settings and POST /settings
read and patch the global derived cloud filters. Defaults retain all valid returns.
For example, use `lidar.configure(min_range_m=1.0, min_strength=5)` or
`lidar.configure(min_range_m=0, max_range_m=None, min_strength=0)` to reset.
Filters reset on node restart. They never alter the packets stream.

GET /properties explicitly reads the [hardware registers](lidar_properties.md).
POST /properties accepts one change such as `{"id":"tail_filter_level","value":2}`
and returns the confirmed row. Reads and writes share one TCP worker while UDP
acquisition continues. Only issue changes between experiments. A timeout may leave
the result unknown. Check readback before trying again. Protocol errors disable
controls until reconnect. Each frame includes settings and the latest confirmed
device_settings snapshot, which is empty before a successful query. This snapshot
cannot establish the precise block where a change took effect.

## Geometry and transport

The base axes are forward, left, up from floor level. For sensor points use
R @ point + translation_m from /extrinsics. The fixed-mast estimate is 47.625 mm
forward and 1339.85 mm high. The R9 mounting datum adds 96 mm forward. A provisional
52 mm drum offset at 28 degrees gives a net X of 119.2 mm. Y and yaw assume a centered,
forward mount. Height (1290.47 mm) and tilt come from the first-light floor fit.
This is a nominal alignment. Check known targets before relying on absolute position.

The driver verifies ME450 MAC 20:4b:5e:47:29:61 at 192.168.8.210 over TCP 2401,
binds UDP 2401, stops the stream, performs the Orbbec UDP handshake and starts
streaming with the existing profile. It expects the 20 Hz spherical mode.
After silence the owner reconnects. The source references are OrbbecSDK_v2
LiDARDataStreamPort.cpp, LiDARProtocol.cpp and LiDARStreamer.cpp.
See the adjacent ORBBEC-LICENSE.txt for lookup table attribution.

## Inertial data and scan pattern

The [IMU receiver](lidar_imu.md) defaults to 100 Hz. Choose 25, 50, 100 or 200
with `--imu-hz`, or 0 to leave it off. The node exposes /imu/state, /imu/fields,
/imu/latest and /imu/stream?raw=true. The latter uses the camera raw format with
extra device fields. The stream carries paired raw samples only. Pose estimation
and deskew are downstream work. The [proxy recorder](lidar_recording.md) can save
them independently of the point cloud. Packet replay does not synthesize IMU data.

GET /description publishes the nominal mount and verified IMU geometry when
available. The client overlays the upstream description and renders both frame
axes under the description node. Use ?view=robot on its page for upstream HTML.
The server on the robot is unchanged.

The observed non-repetitive 20 Hz pattern suits accumulating different rays
over successive scans. For motion, deskew the scans or use a short window.
Repetitive sampling is useful when comparing matching ray patterns over time.
See [ME450 scanning modes, section 4.2](https://www.orbbec.com/wp-content/uploads/2025/08/Orbbec-Pulsar-Series-ME450-Datasheet-V1.0.pdf#page=12).
