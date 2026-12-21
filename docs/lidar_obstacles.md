# Local obstacles

The workstation proxy starts a read-only LiDAR obstacle node on loopback port 8197.
Open /nodes/lidar_obstacles/ through the proxy. The node subscribes through that proxy
to LiDAR packets, head IMU and estimator telemetry. SLAM can be stopped. No command
is sent to the robot and there is no connection to the brake or navigation controller.

## Coordinates and history

Every accepted sweep is deskewed from estimator and head IMU records using the
shared LiDAR input module. Tilt is required. Only returns within the nominal
vertical band of −12 to +20 cm are retained. The upper limit assumes raised or
parked fingers. No joint telemetry or arm masking is used. The central 46 cm
square is excluded to remove chassis returns.

Store at most 14 sweeps for 600 ms in odometry coordinates. Project their actual
returns into the base frame of the most recent sweep for each update. This avoids
repeated interpolation of a raster, and global loop closures cannot move the grid.
The output is centred on the base at sweep time, with x forward and y left.
For a later base pose use inverse(odom_now) times odom_at_sweep on each XY return.
The estimate cannot account for unmeasured slip or moving objects within the window.

An epoch change, gap over 180 ms, large pose or tilt jump, or tilt slip warning
flushes history. During a slip warning the grid is single sweep and degraded.
Multi-sweep hazard evidence is unavailable then. Missing inputs, insufficient
ground support and stale data are unavailable states. Missing observations
and lack of positive detections never imply traversability.

## HTTP

- GET /state reports the most recent sweep sequence, robot monotonic t in seconds,
  epoch, odom [x metres, y metres, yaw radians], tilt_rad [roll, pitch], sweep age
  in ms, sweep count, fitted floor [a,b,c] for z = ax + by + c in metres,
  hazard counts and front_m. The latter is the minimum positive x among flagged
  cells within 27 cm either side of the centreline, or null if none. This is a
  diagnostic, not a stopping distance. Check state before interpreting values.
- GET /config describes resolution, radius, height cutoff, history and record layout.
- GET /grid returns one consistent snapshot. Read a little-endian uint32 byte
  length N, then N bytes of JSON state, then cells packed without padding.
  The 12-byte records use Python struct format <hhhHHBB for signed x_cm, y_cm,
  height_mm, unsigned age_ms, hits, evidence and hazard. Unlisted cells are
  unknown. Cell age is relative to t. Add the frame age for age at response.
- GET /cell?x=1&y=0 takes metres and returns the nearest centimetre cell or null.
  Both data routes return 503 without a current frame (age over 300 ms included).
  The page displays /grid data and allows inspecting cells by pointer.

A robust local plane fit follows IMU leveling. The grid has 1 cm spacing within
4 m. Angular sampling and occlusion limit coverage, particularly at range.
Heights use a mean above the fitted floor with exponential weights (300 ms
time constant). For a 5 cm patch the evidence byte is 255 times (1 + weighted
hits at least 10 mm high) / (2 + total weight), rounded. This is a heuristic
Beta score with correlated observations. A broad step requires a score above
0.65 and elevated weight of at least three. Peaks at least 30 mm use a separate
thin-object rule. Either requires patch support across multiple sweeps with a
recent positive return and an elevated peak in the indicated cell. A cell mean
can be lower than its peak. Negative steps, wires, glass, slopes and objects
above the cutoff can be missed. The detector is experimental.
