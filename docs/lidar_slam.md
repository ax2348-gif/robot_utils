# Workstation LiDAR SLAM

Run from the checkout with Python 3.12 and the lidar-slam extra. The office machine has the two native wheels isolated under .client/slam-deps.

```sh
export PYTHONPATH=src:.client/slam-deps
.client/python -m robot_utils.nodes.lidar_slam
```

Open http://127.0.0.1:8196/ or /nodes/lidar_slam/ on a client started with the updated deploy/client.yaml. Start the receiver and client separately for live use. Set --proxy if the local frontend is elsewhere. The node only reads the proxied estimator and raw packet feeds. There is no actuator, estimator feedback, device control or navigation integration. The existing RGB-D SLAM tool is independent.

Select a finished recording or live. New starts at identity by default. Localize registers against a fixed reference without saving changes. Extend pins the reference keyframes and saves a new map. Automatic acquisition checks similar range histograms and verifies alignment by GICP. It assumes a nearby recorded viewpoint with similar heading and can fail in repetitive rooms. Supply a seed in map x and y metres and yaw in degrees on the page, radians in the API or CLI. Loss of tracking requires a restart. Stop saves live mapping and cancels offline replay.

```sh
.client/python -m robot_utils.nodes.lidar_slam --replay 20261221-010345-4e00bf67
.client/python -m robot_utils.nodes.lidar_slam --replay SESSION --mode localize --atlas MAP_STEM --seed 0 0 0
.client/python -m robot_utils.nodes.lidar_slam.proximity .client/recordings/SESSION .client/lidar-maps/SESSION.flags
```

## Data contract

Record LiDAR packets and LiDAR IMU with the workstation recorder. Estimator, swerve and chest IMU are automatic here. Include color for [offline RGB projection](lidar_color.md). Keep session.json, description, all rotated files and gap logs. The prototype uses estimator x, y and theta directly. Swerve and chest gyro already contribute there. Head IMU is archived for future work. Check docs/lidar_imu.md before interpreting older gyro units.

Mode 4 ME450 at 20 Hz only. Recover the 32-bit microsecond phase with a median fit to 60 blocks at 632.2 microsecond spacing. Some stamps shift for several consecutive blocks while the IMU runs. A five-second minimum receive offset estimates clock phase on the Mac. Apply recorded robot clock offsets, or query estimator/time live. Clock uncertainty in the UI describes the Mac to robot exchange only. One-way sensor latency, within-block timing and mechanical flex remain uncalibrated. Interpolate continuous estimator samples and warp each block to the last block's base frame. Partial sweeps and unbracketed, unhealthy or discontinuous estimator windows are excluded. Resets and major timing anomalies abort the run.

Range is slant distance from the LiDAR. Default 1–15 m before registration. The optional .flags file is a NumPy archive indexed by seq and flags[sweep, block, slot]. Mask with 7 to get 0 invalid, 1 below 1 m, 2 from 1 to below 1.5 m, 3 from 1.5 to below 2 m, 4 at least 2 m. Bit 8 marks side rays where absolute lateral exceeds absolute forward direction in base coordinates. Proximity is a review cue only. These masks do not identify humans or change the recording.

## Estimation and outputs

5 cm GICP aligns to recent keyframes, initialized from relative estimator motion. Insert at 24 cm or 0.16 rad. iSAM2 uses SE(3) keyframes with soft roll, pitch and height priors, odometry and scan edges, and robust verified proximity-based loop edges. Gates and noise scales are heuristics. Shared measurements are correlated. Loop counts are graph edges, not distinct trips. Severe drift can prevent candidate retrieval. No surveyed accuracy or safety guarantee.

GET /state reports the current map-from-base pose and map-from-odometry transform at robot time t. GET /points returns sampled little-endian XYZ float32 triples. GET /trajectory gives robot seconds, XYZ metres and yaw radians. During mapping these estimates are online. On completion each sample follows its optimized anchor. The .client/lidar-maps NPZ stores local float32 XYZ, cumulative exclusive ends, and optimized base-to-map poses. Keep its same-stem JSON with settings and trajectory. View saved map loads a pair. The files contain private spatial data and remain outside Git.
