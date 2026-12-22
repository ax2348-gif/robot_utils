# Workstation LiDAR SLAM

Run from the checkout with Python 3.12 and the lidar-slam extra. The office machine has the two native wheels isolated under .client/slam-deps.

```sh
export PYTHONPATH=src:.client/slam-deps
.client/python -m robot_utils.nodes.lidar_slam
```

Open http://127.0.0.1:8196/ or /nodes/lidar_slam/ on a client started with the updated deploy/client.yaml. The default workstation client starts and stops the receiver and SLAM service. Use the standalone command above only with management disabled or while the client is stopped. Set --proxy if the local frontend is elsewhere. The node only reads the proxied estimator and raw packet feeds. The [navigation page](client.md#lidar-navigation) consumes SLAM poses. Only navigation sends goals to Pose servo. SLAM itself sends no motion commands or feedback to the estimator. The existing RGB-D SLAM tool is independent.

## Core maps and sessions

The browser starts in Automatic mode. Under Saved maps and replays, select a finished snapshot, name it and choose Protect a copy. This creates independent read-only NPZ and JSON files in .client/lidar-maps/cores. The API offers no overwrite or delete operation. An administrator with filesystem access can still change these files. Load core opens a reference. Use at startup persists a preference for the next launch. Add --autostart to begin live tracking on startup with the preloaded core. The default proxy starts acquisition and the mapping service. Start tracking from the SLAM page.

Automatic mode searches the selected core. It withholds the odometry transform until three consecutive successful registrations. Uncertain acquisition is retried after one second. Ten consecutive tracking failures trigger another search. Loss of an input stream ends the session. A novel viewpoint must be farther than 45 cm or differ by more than 0.55 rad from each of the ten closest candidate views, with at least 65% scan overlap. New keyframes stay in memory and appear in pink. Stop and choose Save copy or Discard before changing maps. Saving creates a separate snapshot. Protect it explicitly to create another core. Exiting the process loses unsaved changes.

Select a finished recording or live. New starts at identity by default. Localize registers against a fixed reference without saving changes. Extend pins the reference keyframes and saves a new map. Automatic acquisition checks similar range histograms and verifies alignment by GICP. It assumes a nearby recorded viewpoint with similar heading and can fail in repetitive rooms. Supply a seed in map x and y metres and yaw in degrees on the page, radians in the API or CLI. In manual modes, loss of tracking requires a restart. Stop saves manual live mapping and cancels manual replay.

```sh
.client/python -m robot_utils.nodes.lidar_slam --replay 20261221-010345-4e00bf67
.client/python -m robot_utils.nodes.lidar_slam --replay SESSION --mode localize --atlas MAP_STEM --seed 0 0 0
.client/python -m robot_utils.nodes.lidar_slam.proximity .client/recordings/SESSION .client/lidar-maps/SESSION.flags
```

## Data contract

Record LiDAR packets and LiDAR IMU with the workstation recorder. Estimator, swerve and chest IMU are automatic here. Include color for [offline RGB projection](lidar_color.md). Keep session.json, description, all rotated files and gap logs. The prototype uses estimator x, y and theta directly. Swerve and chest gyro already contribute there. Head IMU supplies block-level tilt correction. Check docs/lidar_imu.md before interpreting older gyro units.

Mode 4 ME450 at 20 Hz only. Recover the 32-bit microsecond phase with a median fit to 60 blocks at 632.2 microsecond spacing. Some stamps shift for several consecutive blocks while the IMU runs. A five-second minimum receive offset estimates clock phase on the Mac. Apply recorded robot clock offsets, or query estimator/time live. Clock uncertainty in the UI describes the Mac to robot exchange only. One-way sensor latency, within-block timing and mechanical flex remain uncalibrated. Interpolate continuous estimator samples and warp each block to the last block's base frame. Partial sweeps and unbracketed, unhealthy or discontinuous estimator windows are excluded. Resets and major timing anomalies abort the run.

Range is slant distance from the LiDAR. Default 1–15 m before registration. The optional .flags file is a NumPy archive indexed by seq and flags[sweep, block, slot]. Mask with 7 to get 0 invalid, 1 below 1 m, 2 from 1 to below 1.5 m, 3 from 1.5 to below 2 m, 4 at least 2 m. Bit 8 marks side rays where absolute lateral exceeds absolute forward direction in base coordinates. Proximity is a review cue only. These masks do not identify humans or change the recording.

## Head tilt and wheel slip

Live SLAM and local obstacle processing require the ME450 IMU at 100 Hz. The estimator provides planar motion. The IMU provides roll and pitch at each firing block. On this fixed mast, stationary specific force averaged about (-4.69, -0.05, 8.46) m/s². The horizontal axes were checked against translation on the December office run. This empirical alignment is specific to the installation. Recheck it if the bracket moves.

The attitude estimate integrates angular velocity using the 100 Hz frame count and a recent lower envelope of host receipts. Accelerometer updates are strongest at rest. Gaps reset the attitude history and sweeps without coverage are skipped. A broad floor patch corrects slow alignment error on following sweeps. The floor fit is bounded and freezes at high tilt. The prototype assumes level indoor floors. A ramp, unusual mounting, wheel lift or sustained acceleration can bias the estimate. The system does not estimate vertical suspension travel.

The nominal roll is −0.56° and nominal pitch is zero. December office replay showed 1.08° maximum deviation. Above a provisional 1.5° deviation and for 300 ms afterwards, the tracker adds displacement and yaw variance and defers ordinary keyframe insertion. Scan acceptance thresholds remain unchanged. State includes tilt_rad in roll, pitch order, tilt_error_rad and slip_risk. A false slip_risk flag does not rule out wheel slip. This affects workstation fusion only. It never commands motion or corrects the robot estimator. Existing camera consistency, controller and reflex limits still apply independently.

Replay uses IMU records when present. Old recordings with no IMU stream remain planar and report null tilt. The December unversioned IMU recordings use degrees/s. The current receiver marks SI samples with its version. Use the Python replay option require_tilt=False only for comparisons.

Run the offline injection benchmark with the matching recording and protected core from the same frame.

```sh
PYTHONPATH=src:.client/slam-deps .client/python benchmarks/lidar_slam/bump.py SESSION_DIRECTORY CORE.npz
```

It compares against the unperturbed trajectory, with an injected pitch change around the front axle, synthetic gyro and gravity, and a persistent odometry offset. It does not simulate contact dynamics, masking, within-sweep distortion, impact vibration or new visibility. The 5° / 80 mm case lost tracking without leveling. With leveling alone the peak discrepancy was 65 mm, with tilt-dependent uncertainty 24 mm. The 120 mm slip-only case peaked at 97 mm either way. Those results characterize one short segment and cannot establish traversability.

## Estimation and outputs

5 cm GICP aligns to recent keyframes, initialized from relative estimator motion. Insert at 24 cm or 0.16 rad. iSAM2 uses SE(3) keyframes with soft roll, pitch and height priors, odometry and scan edges, and robust verified proximity-based loop edges. Gates and noise scales are heuristics. Shared measurements are correlated. Loop counts are graph edges, not distinct trips. Severe drift can prevent candidate retrieval. No surveyed accuracy or safety guarantee.

Between keyframes, a two-pose GTSAM graph combines the previous pose marginal, relative estimator motion, and a robust GICP observation against the current submap. Localize uses this solve on every tracked sweep after acquisition. Each solve carries the new marginal covariance forward. This is a bounded online approximation. The sparse map graph receives the raw registration and accumulated odometry separately at insertions, then the tracker reanchors to its result. It does not feed an odometry-conditioned posterior back as an independent scan factor.

Planar motion variance grows mainly with travel and absolute rotation, plus a small time floor. Heading also allows for gyro drift. The office recording showed about 0.1 degrees per second of stationary heading drift. There is no hard-coded bias subtraction or speed multiplier. Noise values are provisional and the covariance ignores correlation between repeated submap matches. GET /state exposes scan_pose for the raw registration on accepted scans (initial pose on a new map).

GET /state reports the current map-from-base pose and map-from-odometry transform at robot time t. GET /points returns sampled little-endian XYZ float32 triples. GET /trajectory gives robot seconds, XYZ metres and yaw radians. During mapping these estimates are online. On completion each sample follows its optimized anchor. The .client/lidar-maps NPZ stores local float32 XYZ, cumulative exclusive ends, and optimized base-to-map poses. Keep its same-stem JSON with settings and trajectory. View saved map loads a pair. The files contain private spatial data and remain outside Git.

## Overhead evaluation

Run from the checkout with SciPy and the SLAM dependencies. The benchmark uses the December office route's time windows. Weights 0 and 2 omit or duplicate source samples above 2.2 m after voxel filtering, re-estimating source covariances. Reference geometry remains intact. This is a sampling experiment, so covariance changes also affect the results.

```sh
session=.client/recordings/20261221-010345-4e00bf67
out=$(mktemp -d)
for k in 0 1 2; do
  .client/python benchmarks/lidar_slam/overhead.py "$k" "$session" "$out/run$k.npz"
done
.client/python benchmarks/lidar_slam/score.py "$session" "$out"
```

| Overhead sampling | Rejected sweeps | Loop edges | Late points within 10 cm | Median distance |
|---|---:|---:|---:|---:|
| Omit | 20 | 22 | 91.76% | 25.3 mm |
| Normal | 2 | 22 | 98.33% | 21.3 mm |
| Double | 10 | 14 | 97.88% | 23.7 mm |

Every tenth usable sweep common to all variants contributes points 0.25–2.2 m above the base. Compare 300–400 seconds to 0–265 seconds using nearest neighbors without additional alignment. New areas and moving objects count against overlap. This measures internal repeatability on one route. Normal sampling remains the default.

## Live pose

GET /motion returns the last solved pose and an optional live estimate at the most recent healthy estimator sample. The estimate uses the solved map-from-odometry transform multiplied by the estimator pose. Path rows contain robot seconds and map XYZ. This display-only extension never enters the graph or saved trajectory. It stops on clock or estimator discontinuities, unconfirmed tracking, odometry older than 150 ms or a solve older than 500 ms. Replay has no live extrapolation. The orange ring marks the solve and the teal trace leads to the current estimator-based pose. The inset magnifies displacement in plan view.

### Continuous live updates

Live pairing consumes estimator samples without batching and deskews independently of GICP. If registration takes longer than the scan interval, a single-slot handoff replaces waiting sweeps and increments skipped. The recorder and offline replay are unaffected. Estimator schema and time continuity are still required. A genuine disconnect ends the session.

Subscribe to GET /motion/stream for latest-only server-sent events, or GET /motion for a snapshot. pose and t are the last confirmed solve, live.pose and live.t describe the measured estimator update in map coordinates. live.predicted_pose and live.predicted_t advance that pose by up to 80 ms with constant body twist. The page draws the API predicted_pose directly. Browser clock alignment is used only for freshness and age labels. The bound avoids prolonged prediction on stale velocity. The display can deviate during acceleration or abrupt stops. Neither prediction nor unconfirmed matches update the graph. Single rejected scans retain the last confirmed anchor for display within the normal freshness bounds. Loss of localization clears it.

### Office odometry check

On the 399 s office recording (20261221-010345-4e00bf67), fixed-reference replay against its own protected core accepted 7,989 registrations and rejected three. Eight more sweeps lacked bracketing estimator data. These results measure internal agreement. The reference contains the same recording and the registration seed depends on odometry.

Compare the relative estimator transform with the relative raw scan transform, averaging map-from-odom yaw and XY over nine adjacent scans at each endpoint to reduce registration noise. Start every fifth scan and use the first endpoint at least the requested duration later, within 80 ms. For intervals averaging over 0.12 m/s of path travel, median horizontal discrepancies were 7.8, 21.7 and 44.8 mm at 1, 4 and 10 seconds. Median absolute heading differences were 0.13, 0.42 and 1.04 degrees. Overlapping windows are correlated. Most straight drives had similar speeds, so these data cannot isolate a speed effect.

Across six recordings, consecutive healthy estimator samples with under 0.1 micrometre of translation, under 0.01 rad/s of absolute rotation and under 30 ms between samples showed mean signed yaw rates of +0.081 to +0.114 degrees/s. The full office run accumulated about 43 degrees of disagreement. Retain a heading time term even when wheel translation stops. Recheck offsets across cold starts and temperatures before considering a bias model.

## Near-floor evidence

Run the parked benchmark from the checkout with PYTHONPATH=src. Use a fresh local path outside Git. The regions refer to the December mat setup. Check them again at any other pose. The capture contains potentially private spatial data.

```sh
.client/python benchmarks/lidar_slam/mats.py /tmp/parked-cloud.npz --capture
.client/python benchmarks/lidar_slam/mats.py /tmp/parked-cloud.npz
```

The detector compares adjacent 100 mm deep strips in 100 mm lateral lanes every 25 mm forward. Each median needs seven returns. Two adjacent lanes must agree. Insufficient evidence remains NaN in the grid and counts as a miss in the hit totals. These criteria target broad steps and can miss cables or small isolated objects. Sweeps are stacked without motion compensation, so use only while parked.

Over 220 consecutive sweeps, a 12 mm height difference detected the in-path mat in 209/219 two-sweep and 217/217 four-sweep windows. The left wheel line rose about 20–25 mm at 0.73 m from the base centre. The centreline crossed 12 mm only around 0.99 m. At an 8 mm threshold the synthetic 10 mm shift registered in 206/213 eight-sweep and 209/209 twelve-sweep windows. No paired detections occurred in the designated bare patch at these thresholds. Overlapping windows on a single scene are correlated. Synthetic offsets do not validate physical one-centimetre obstacles.

Eight and twelve sweeps took 423 and 623 ms at p95 from first packet receipt to last decoded sweep. This excludes sensor transport before host receipt, visibility phase, decision and braking. Use rolling windows with estimator deskew and accumulated odometry compensation before testing in motion. Preserve unknown space and evidence age. Estimate nearby ground independently of the global map. Validate head IMU orientation and timing before using it to propagate tilt. Neither the benchmark nor the SLAM visualization drives any actuator.
