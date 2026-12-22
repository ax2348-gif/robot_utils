# Workstation proxy and local recorder

Use the same robot_utils revision on both hosts. The robot keeps its normal service commands. A workstation needs Python 3.12 with the frontend dependencies and the fiducials and lidar-slam extras. From a recursive checkout on the workstation, set up the environment once and launch from the repository root.

```sh
./install.sh --no-service
.venv/bin/python -m pip install -c constraints.txt -e ".[fiducials,lidar-slam]"
```

For daily use

```sh
./client
# or choose an explicit upstream for this run
./client http://127.0.0.1:8186 --port 8194
```

The first command serves [the dashboard](http://127.0.0.1:8189/) on loopback. All humans and agents on this trusted machine can use that origin. Anyone with loopback access can operate the robot and see local data. Keep the direct robot stop controls available. Run one process per upstream. The URL selects the upstream only. Even a simulator URL starts the physical LiDAR receiver with the shipped registry. For a simulator-only setup use the camera registry described below. Changing the proxy port does not change the child ports.

The launcher loads source from this checkout and uses .venv/bin/python, .client/python (a local symlink is fine), or python3 in that order. It reads deploy/client.yaml unless .client/client.yaml exists. The ignored .client directory holds machine-specific files. Directory settings in YAML resolve relative to the YAML file. The supplied paths work unchanged in either directory.

The default upstream is http://botcore-desktop.local on the robot LAN. An explicit URL wins over ROBOT_UPSTREAM, then .client/upstream, then the default. No environment HTTP proxies or automatic retry over a relay. To select erid or Tailscale supply its origin explicitly. Use **Check link** on [the recorder](http://127.0.0.1:8189/nodes/recorder/) to verify the HTTP peer before a full-rate run. The address class alone cannot prove throughput or identify an interface. The original [/local/](http://127.0.0.1:8189/local/) alias also works offline, including playback when the robot registry is unavailable.

## LiDAR

Connect the workstation to the sensor LAN and grant the terminal Local Network access on macOS. Stop standalone receivers first. Run **one** `./client`. The [shipped registry](../deploy/client.yaml) starts three child processes. The browser can close without stopping them.

| Proxy page | Local port | What to verify |
| --- | --- | --- |
| [ME450](http://127.0.0.1:8189/nodes/lidar/) | 8192 | [Receiver](lidar_node.md) reports live sweeps and IMU samples. [Point cloud](http://127.0.0.1:8189/tools/point_cloud.html) is a browser viewer. |
| [LiDAR SLAM](http://127.0.0.1:8189/nodes/lidar_slam/) | 8196 | For live tracking, check the estimator, map selection, localization and pose age. |
| [Local obstacles](http://127.0.0.1:8189/nodes/lidar_obstacles/) | 8197 | Check [grid freshness and coverage](lidar_obstacles.md). This runs independently of map tracking. |
| [SLAM navigation](http://127.0.0.1:8189/nodes/slam/) | in proxy | Check the live pose and upstream Pose servo state. |

Check HTTP reachability without requesting motion. A health response alone cannot establish that samples are arriving.

```sh
base=http://127.0.0.1:8189
for node in lidar estimator lidar_slam lidar_obstacles pose_servo; do
    curl -fsS --max-time 3 "$base/nodes/$node/health"
    echo
done
curl -fsS --max-time 3 "$base/nodes/pose_servo/curve_stream"
```

- **Navigation cannot enable** — the last command should report protocol version 1. A 404 on that endpoint with a healthy Pose servo usually means the robot still runs an older build. Restarting only the workstation cannot upgrade the upstream servo.
- **Missing tiles or old navigation page** — compare `.client/client.yaml` with `deploy/client.yaml`. A local file replaces the entire registry. Check upstream names and dependencies on the dashboard. With the robot offline, inspect the [receiver directly](http://127.0.0.1:8192/).
- **Startup exits** — read the launching terminal. Check occupied ports with `lsof -nP -iTCP -sTCP:LISTEN`. The proxy refuses to adopt existing listeners. If you intentionally run a child separately, set its `managed` field to `false` and match its port and proxy URL.
- **Restart** — finish motion, disable the base, stop recording and save any temporary map first. Press Ctrl-C in the launcher, wait for shutdown, then rerun `./client`. Reload open tabs. A page refresh alone leaves the running Python code unchanged.

## LiDAR navigation

1. On [LiDAR SLAM](lidar_slam.md), select live input. Use New for a first survey or load a protected core for Automatic tracking. Check the pose against recognizable geometry. Save copy preserves a temporary extension separately from the core.
2. Open **SLAM navigation**. It uses Pose servo directly, independently of Agent MoMa and the camera atlas. Enable base when ready. Click mapped floor and inspect the route, turn space and minimum gap. Planning uses the base footprint. Check arm and overhead clearance separately.
3. **Preferred gap** defaults to 10 cm. In tight passages the planner seeks the largest gap it can find up to that preference. **Proximity cost weight** defaults to zero and increases the cost of passing close to obstacles. The preview reports the gap found and the route cost.
4. **Full** includes low steps. **Reduced** can miss mats and cables. **Off** disables live obstacle braking and limits speed to 5 cm/s. The grid itself never commands a stop. **Travel without a map fix** defaults to 3 m of odometry after losing a fix. This setting does not limit total route length.
5. Confirm the displayed route within 20 seconds. Monitor tracking and keep the stop controls accessible. **Cancel & brake** requests cancellation. Verify the base stopped before disabling or restarting the proxy.

## Record and review

Open **Nodes → Local → Recorder & playback**, give the task a label and choose a duration or manual stop. The default captures both arms, swerve, estimator and camera IMU. For [SLAM replay](lidar_recording.md), select both **Include raw LiDAR** and **LiDAR IMU**. **Include head camera** explicitly adds the full MJPEG color stream. Check the shared space first. The preview uses the current shared feed. No recording starts on launch or on opening any page. Closing a tab leaves a session running. One session at a time belongs to the proxy and any local user can stop it. Check the stream rates and gap counters. Stopping flushes the standard collect files and saves timestamps, model and description. Review a saved run in [/nodes/recorder/browse/](http://127.0.0.1:8189/nodes/recorder/browse/) with the [episode browser](browse.md). Video export requires FFmpeg.

The proxy uses [collect](collect.md) in passive mode. It sends no task, teleop or motion commands, and does not index operator episodes. Files stay under .client/recordings/<id>, with sibling index and exports directories. Session directories use mode 0700. The supplied free-space reserve is 2048 decimal MB, checked at startup and during recording. A disk or upstream failure can leave partial files. No automatic pruning. The viewer skips unfinished manifests. Do not store credentials in task names.

## Agent MoMa

In the default configuration the compact overlay links in **Local** focus the affected cards in **Robot**.
Open [Agent MoMa](http://127.0.0.1:8189/nodes/agent_interface/) on the proxy. Its guide, metadata
and OpenAPI describe the additions. All the following paths are relative to that node.

| Operation | Method and path |
| --- | --- |
| Check the link or inspect a recording | `GET recording/connection`, `GET recording/state` |
| Start or finish the same recording as the local UI | `POST recording/start`, `POST recording/stop` |
| Read active raw inputs without starting a feed | `GET observations/frame.jpg`, `GET observations/window/{name}` |
| Compare visual and kinematic gripper estimates | `GET observations/fiducials` |
| Read the shared perception feed | `GET observations/frame?observe=true`, `GET observations/stream?observe=true`, `GET observations/shared` |

The proxy invokes the local handlers directly. These observations do not produce MoMa snapshot IDs.
Recording is independent of an agent session and its control lease. Check `meta.workstation.paths`
before use. If discovery reports an unavailable or conflicting API, the affected overlay stays off.
See [dependency and ownership checks](frontend.md#dependency-checks).

### Python agent example

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8189/nodes/agent_interface/recording/", trust_env=False, timeout=15) as client:
    print(client.get("connection").raise_for_status().json())
    run = client.post("start", json={"task": "Reach check", "duration_s": 60, "color": False})
    key = run.raise_for_status().json()["id"]
    try:
        # Wait for state == recording and check the counters before beginning a task.
        print(client.get("state").raise_for_status().json())
    finally:
        print(client.post("stop", json={"id": key}).raise_for_status().json())
```

POST start returns 202 while the recorder loads the description. A second start or stale stop returns 409. Check /nodes/recorder/state for starting, connecting, recording, stopping, stopped or failed. Stop waits for finalization. GET /nodes/recorder/docs documents the local API. The browser's API starts at /nodes/recorder/browse/api/library.

## Shared observations

- GET /nodes/recorder/state lists active raw feeds, upstream bytes and subscriber counts. GET /nodes/recorder/frame.jpg?max_age=0.5 returns the latest available JPEG with its original X-Frame-Header. GET /nodes/recorder/window/arm_left?seconds=1 returns binary records including schema. Replace arm_left with arm_right, estimator, swerve, camera.imu or camera.color. Decode with robot_utils.nodes.common.protocol.iter_records. These reads never start streams. Missing or stale inputs return 404. History is in memory for up to five seconds and 16 MiB per active source. Age bounds use local receipt time. Use the original capture and measurement timestamps for alignment.
- The broker shares matching anonymous, unconditional GETs to the configured streams, including the recorder. For the shipped config use /nodes/arm_left/stream?batch_ms=50, /nodes/camera/imu/stream or /nodes/camera/stream?streams=color&mode=jpeg&every=true. Query order is immaterial. A new reader gets the current schema. A slow reader is disconnected at its queue bound. The recorder reconnects and logs gaps. Closing the last reader releases the upstream. Different batch rates, formats, credentials and control requests keep separate semantics.
- Open the **3D perception** card for the local marker view. **Robot depth & settings** opens the original view. Use the /nodes/3d_perception/overlays/hand_view prefix with its /fiducials, /frame?observe=true, /stream?observe=true and /shared endpoints. Color-only preview clients and tag viewers share a single capped feed. Matching snapshots use a fresh frame from the active feed. Concurrent identical cold snapshots and overlay state streams are shared. The original robot operations are still forwarded. Legacy /nodes/hand_view/ API links work and its page links back to 3D perception.
- Full-rate camera recording and the 6 Hz marker feed are distinct. The marker feed carries the robot's synchronized pose, intrinsics and calibration input. For a simple preview during capture use the recorder's own preview to avoid that second feed. An overlay may skip frames. The full-rate recorder uses the ordered camera endpoint.

## Camera-only point and click navigation

This section covers the older RGB-D workflow. For this mode copy the shipped YAML to `.client/client.yaml` if you have no local file yet. Remove the three LiDAR loopback entries and replace the slam entry under `client_nodes` with the following, keeping the other entries and pages intact.

```yaml
  - {name: slam, kind: slam, atlas: ../.client/atlas}
```

Omit `atlas` to use recent observations only. Restart the proxy after editing.

Start the workstation with `./client` and open [Map navigation](http://127.0.0.1:8189/nodes/slam/).
The laptop runs registration, planning, rendering and preview confirmation. It talks to
the configured upstream for 3D perception, estimator history and Agent MoMa. It does
not enable the robot, acquire an arm lease or start a recording. The low-level
controller has no dependency on the workstation.

### Map and observations

The atlas configuration above looks for `.client/atlas/grid.npz` (arrays `state`, `mat`, `origin`,
`resolution`) and `.client/atlas/full-atlas.npy` (XYZ points with normals). These are
untracked. With no atlas directory the node builds a local grid from recent observations.
Survey samples RGB-D while the page is visible. End survey to take a stationary view.
If the near field has never been observed, a local grid may have no valid route.
Unknown cells, the mapped mat and recent obstacles block the swept footprint.

Atlas mode uses a bounded height correlation search and point-to-plane registration,
with recent scans transformed using odometry. If the initial estimate is far away,
set an approximate heading and pick the robot's position on the map. Review the fix.
A bad registration can place a clear path in the wrong aisle. The atlas cannot
predict moved furniture, people, cables, drops or obstacles in the camera blind zone.
Keep the arms parked and empty throughout a move.

### Preview and execution

All routes below are relative to `/nodes/slam/`. See also `docs` at that prefix.

1. `POST observe` with `{}` returns a paired map and color image, pose and frame stamp.
   Optional `seed` is [x, y, yaw] in metres and radians. Survey observations cannot arm a preview.
2. `POST preview` with e.g. `{"view":"rgb","pixel":[640,600],"stamp":123.45,"heading_rad":1.57,"mode":"synchronized"}`.
   Use the actual observation stamp and original image pixels, with the origin at top left.
   Use `"bev"` for a map click. RGB clicks require measured floor depth. Heading is absolute
   counterclockwise from map +X. Omit it to hold the observed yaw. Synchronized aims to
   finish turning near arrival. Independent turns as fast as the controller permits.
3. Inspect both returned images, `path_m`, `spread_m`, `visible_fraction` and `runnable`.
   Gold shows the path and nominal sweep. Blue adds the modeled drift allowance. White
   indicates final heading. Only the map shows the complete route. Run requires an open
   Agent MoMa session with the base enabled and idle. An unavailable base or a route
   exceeding its caps can produce a view-only preview.
4. Confirm with `POST run` and `{"confirm":true}` from the same HTTP cookie jar.
   Browsers echo the displayed preview's ETag in If-Match. The node holds one pending
   preview for 20 seconds. Observing, previewing again, stopping or consuming it clears
   the previous one. Run accepts no coordinates or path overrides. It consumes the preview
   before rechecking localization, camera calibration, arm envelope, map, upstream snapshot,
   session, motion limits and estimator frame. A 202 means accepted for checking.
5. Poll `GET state` for completion. `POST stop` requests braking. A failed acknowledgement
   never causes a second goal. If stopping is unconfirmed, check the robot directly.

The planner fits a clamped cubic B-spline around an obstacle-aware grid search.
Samples roughly 2 cm apart describe **one** reference, with clearance checked along
the sampled chords. Curves and straight runs over 2 m require both updated robot
services. Unsupported requests fail without retrying as a straight drive.
Cautious and normal retain their original limits. For supervised testing the human
can select the survey motion profile in Agent MoMa before enabling. It allows up to
8 m of checked arc length at up to 0.08 m/s. Selecting Survey views on the navigation page only
changes observation cadence.

### Interpreting drift

The initial model combines starting pose and tracking variance, slip proportional
to travel, a scale term, heading error and integrated heading random walk. It charges
the entire requested rotation up front in either timing mode. The grid search uses
a lower bound on travel. Final acceptance uses cumulative path length and the full
modeled width at each sample, plus allowances for cell and sample spacing.
The response lists the coefficients in `noise`. The multiplier is a design margin,
with no calibrated confidence level. Routes over 3 m extrapolate beyond the short
windows examined in the first lab recording. The servo tracks in the estimator frame.
No live atlas correction is applied during a goal. Reobserve after arrival to check
the map-relative result. A network interruption may leave an accepted robot goal
running. The robot's own reflex and estimator checks remain active.


### Supervised trials

Use Get fresh view to verify the location first. Open a test session if needed,
choose 2 m or 3 m and click Enable base only. This selects the corresponding
operator profile and limits speed to 0.08 m/s. This does not enable the arms.
Each move requires a separate confirmation. The page requests a new observation
after success. Trial summaries are kept in the tab until reload and can be exported
as CSV. A lost or interrupted run requires checking the robot before continuing.

A current map match is required with the saved atlas. No recent pose is accepted
as a substitute. A jump beyond the registration gate requires a manual seed.
A plausible wrong match remains possible. This is a fixed reference with temporary
floor and obstacle evidence. It never writes observations back to the atlas.

The projected line can look correct under incorrect camera extrinsics. A floor fit
checks observed tilt and height using a broad patch when available. A discrepancy
above 1.5 degrees or 35 mm median floor offset blocks planning. The floor cannot
verify yaw. While moving, the proxy compares successive depth views by independent
short-range scan matching against relative wheel and IMU pose. A confident disagreement
above 45 mm plus 3.5% of travel or 3.5 degrees requests braking and latches the
planner until restart. Inspect the mount and calibration before restarting.
Weak geometry, long frame gaps and insufficient motion can leave this check
inconclusive. Such readings are displayed and provide no protection against drift.
These thresholds are provisional. Pure translation cannot expose a constant
horizontal lever-arm error. Never treat an overlay as independent proof of clearance.

### Preview troubleshooting

**No map fix** blocks both kinds of destination click. The marker on the map
can be an odometry prediction. A seed is a hint for registration, never an
override. Use Survey only to collect different views of fixed surfaces under
manual control, then turn it off while stationary. Check for a current match.
A narrow match means the inliers have too little spread along one horizontal
axis. Floor tilt and short-baseline movement agreement are separate checks.
Column flex can change the camera transform with arm posture. A stationary
ground fit is a baseline for that configuration.

**Stop route** requests braking for the planner's current route. The shared
header **E-STOP** sends the same latching request to Agent MoMa as its own
button and also asks the local controller to discard any preview and stop.
Verify the latch and that the robot has stopped. Both requests use the network.

### Experimental online mapping

The separate workstation process below reads time-aligned depth and odometry
through the proxy. Run it from the client checkout in an appropriate area.
It fetches the fused camera frame, including colour, but writes only derived
geometry and poses to a new file. It neither acquires controls nor modifies
navigation. It creates additional observation traffic while running.

```sh
PYTHONPATH=src .client/python -m robot_utils.frontend.slam.online \
    .client/atlas/full-atlas.npy .client/trial.npz --seconds 120
```

Supply `--seed X Y YAW` in metres and radians for an approximate starting pose
when the estimator and atlas use different origins. Search is local to that
prediction. The process optimizes a planar pose graph with odometry, point-to-plane
ICP, nearby revisits and matches to the saved atlas. It requires two consistent
atlas matches at least 30 cm apart before proposing changes. New surface cells
need three observations separated by at least 10 cm. The NPZ contains keyframe
`stamps`, `poses`, `odometry`, zero-based `anchors`, `added_xyz_normals` and JSON
`status`. Check `aligned` before interpreting poses in the atlas frame.

This prototype stops at 400 keyframes. A reset, large jump, lost tracking,
calibration change or contradictory fix quarantines the result. It can still
mistake similar locations or stationary clutter for permanent structure. It
does not automatically merge maps, infer new traversable floor, handle arbitrary
pickups or feed corrections back to the robot. The navigation page continues
to use its fixed atlas and temporary obstacle grid.
