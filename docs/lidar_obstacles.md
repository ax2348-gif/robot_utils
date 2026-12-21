# Local obstacles

The workstation proxy starts a read-only LiDAR obstacle node on loopback port 8197.
Open /nodes/lidar_obstacles/ through the proxy. The node subscribes through that proxy
to LiDAR packets, head IMU and estimator telemetry. SLAM can be stopped. SLAM navigation reads this grid and owns braking. The obstacle node sends no commands.

## Coordinates and history

Every accepted sweep is deskewed from estimator and head IMU records using the
shared LiDAR input module. Tilt is required. Only returns within the nominal
vertical band of −12 to +20 cm are retained. The upper limit assumes raised or
parked fingers. No joint telemetry or arm masking is used. The central 46 cm
square is excluded to remove chassis returns.

Store at most 18 sweeps for 800 ms in odometry coordinates. Project their actual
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
time constant). Before odometry projection, the current mast profile subtracts
a measured radial bias of up to 16 mm between 1.45 and 1.82 m from the sensor.
This requires a rise and fall exceeding 8 mm in at least five azimuth sectors.
Revalidate after sensor, firmware or mounting changes.

Each observed 5 cm patch gets one vote per sweep. A majority of its returns
must be at least 10 mm above the plane for a positive vote. Evidence encodes
the fraction of positive votes scaled to 255. A low hazard requires 65% support
and a 10 mm rise over a supported adjacent patch. Peaks at least 30 mm have
a separate presence vote in a 10 cm patch. Both rules require four positive
sweeps spanning at least 500 ms, including a positive within 250 ms.
The marked centimetre cell must have its own elevated peak and a recent hit.
Confirmed points within 85 cm are also retained in odometry for 10 seconds.
Points under the current frame are excluded from the reported history.

Negative steps, intermittent wires, glass, slopes and objects above the cutoff
can be missed. Detection time depends on visibility and sampling. The detector
is experimental.

## SLAM navigation

At /nodes/slam/ the preview selects full obstacle detection by default.
Reduced filters out fresh and remembered hazard cells with mean height below
20 mm. Off skips live hazard braking and detours for that route. Neither mode changes the underlying obstacle node.
Off cannot stop for new obstacles. Grid freshness, tilt, mapped clearance
and manual braking still apply. Changing detection requests a new preview
at the same destination.

The run request can specify odom_limit_m (default 3, zero stops on fix loss).
After dispatch, a temporary map matching loss holds the last map transform
while accumulating odometry translation. The braking reserve uses servo speed, acceleration and jerk plus 350 ms of travel, with a 6 cm minimum.
A fresh accepted fix resets the distance. An estimator reset, suspected slip without a usable fix, loss of
current obstacle data or changed SLAM session interrupts the run. The live
pose reports predicted and odom_since_fix_m. The monitor records map pose
corrections separately from physical odometry discontinuities and checks
the outstanding servo window and new connecting curve against the map.

Navigation inherits pose servo limits on enable. The navigation page displays
the active limits and edits them via the pose servo config endpoint while
enabled and idle. Aligned travel uses the configured speed cap in all detection
modes. Alignment or incomplete floor support limits translation to 5 cm/s.
A fresh fused map fix can correct wheel disagreement. Tilt-degraded obstacle
data still prevents dispatch. Each dispatch reprojects the grid into the
latest available servo pose without renewing its sensor timestamp.

For bends, yaw follows a chord of the original route up to 26 cm ahead.
The translation curve still starts at the latest measured base centre.
The nominal refresh period is 160 ms, with a new sensor timestamp required
for each continuation. Braking for alignment and floor coverage uses the
distance to the first unsupported or misaligned section. Each sampled
cross-section requires 70% floor support. The full window remains subject
to the selected collision checks even beyond the braking distance.

### Route clearance

SLAM navigation uses the 431.8 mm square base. Upper-body clearance is
outside this model. The map treats occupied and unknown cells as solid boxes.
Live hazards are points according to the selected detection mode. The search
uses a lattice at half the map cell spacing with positions at edges and
centres. It reserves the corner sweep for turns and connects horizontal or
vertical straight passages where only the aligned square fits. A straight
approach and exit are extended by a servo window where space permits.

POST preview accepts clearance_m (default 0.10, per side) and proximity_weight
(default 0). First seek the largest feasible gap up to clearance_m. Then
minimize distance weighted by 1 + proximity_weight × half-width / (half-width
+ estimated spare distance). The cost estimate uses a conservative corner
radius and map cell extent. The geometric check separately measures the
minimum swept gap. Spline smoothing must preserve the selected threshold.
A checked polyline is available when rounding a corner would violate it.

Preview reports requested_clearance_m, achieved_clearance_m, bottleneck_m
(map XY), footprint_m, radius_m (corner sweep), proximity_weight and cost_m.
An achieved gap may exceed the requested value. Execution checks the actual
window for collision, without imposing the preferred gap as a stop threshold.
Clearance is a map estimate. This discrete search can miss tight oblique
passages and paths requiring specific independent body orientations.
