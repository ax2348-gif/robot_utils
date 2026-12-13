# Workstation proxy and local recorder

Use the same robot_utils revision on both hosts. The robot keeps its normal service commands. A workstation needs Python 3.12 with the frontend dependencies and the fiducials extra. From the checkout run

```sh
./client
# or choose an explicit upstream for this run
./client http://127.0.0.1:8186 --port 8194
```

The first command serves [the dashboard](http://127.0.0.1:8189/) on loopback. All humans and agents on this trusted machine can use that origin. Anyone with loopback access can operate the robot and see local data. Keep the direct robot stop controls available. Run one process per upstream. The second command is for a local sim. Keep simulation and hardware on different ports.

The launcher loads source from this checkout and uses .venv/bin/python, .client/python (a local symlink is fine), or python3 in that order. It reads deploy/client.yaml unless .client/client.yaml exists. The ignored .client directory holds machine-specific files. Directory settings in YAML resolve relative to the YAML file. The supplied paths work unchanged in either directory.

The default upstream is http://botcore-desktop.local on the robot LAN. An explicit URL wins over ROBOT_UPSTREAM, then .client/upstream, then the default. No environment HTTP proxies or automatic retry over a relay. To select erid or Tailscale supply its origin explicitly. Use **Check link** on [the recorder](http://127.0.0.1:8189/local/) to verify the HTTP peer before a full-rate run. The address class alone cannot prove throughput or identify an interface. The library also works offline.

## Record and review

Open **Recorder & playback**, give the task a label and choose a duration or manual stop. The default captures both arms, swerve, estimator and camera IMU. **Include head camera** explicitly adds the full MJPEG color stream. Check the shared space first. The preview uses the current shared feed. No recording starts on launch or on opening any page. Closing a tab leaves a session running. One session at a time belongs to the proxy and any local user can stop it. Check the stream rates and gap counters. Stopping flushes the standard collect files and saves timestamps, model and description. Review a saved run in [/local/browse/](http://127.0.0.1:8189/local/browse/) with the [episode browser](browse.md). Video export requires FFmpeg.

The proxy uses [collect](collect.md) in passive mode. It sends no task, teleop or motion commands, and does not index operator episodes. Files stay under .client/recordings/<id>, with sibling index and exports directories. Session directories use mode 0700. The supplied free-space reserve is 2048 decimal MB, checked at startup and during recording. A disk or upstream failure can leave partial files. No automatic pruning. The viewer skips unfinished manifests. Do not store credentials in task names.

### Python agent example

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8189/local/", trust_env=False, timeout=15) as client:
    print(client.get("connection").raise_for_status().json())
    run = client.post("start", json={"task": "Reach check", "duration_s": 60, "color": False})
    key = run.raise_for_status().json()["id"]
    try:
        # Wait for state == recording and check the counters before beginning a task.
        print(client.get("state").raise_for_status().json())
    finally:
        print(client.post("stop", json={"id": key}).raise_for_status().json())
```

POST start returns 202 while the recorder loads the description. A second start or stale stop returns 409. Check /local/state for starting, connecting, recording, stopping, stopped or failed. Stop waits for finalization. GET /local/docs documents the local API. The browser's API starts at /local/browse/api/library.

## Shared observations

- GET /local/state lists active raw feeds, upstream bytes and subscriber counts. GET /local/frame.jpg?max_age=0.5 returns the latest available JPEG with its original X-Frame-Header. GET /local/window/arm_left?seconds=1 returns binary records including schema. Replace arm_left with arm_right, estimator, swerve, camera.imu or camera.color. Decode with robot_utils.nodes.common.protocol.iter_records. These reads never start streams. Missing or stale inputs return 404. History is in memory for up to five seconds and 16 MiB per active source. Age bounds use local receipt time. Use the original capture and measurement timestamps for alignment.
- The broker shares matching anonymous, unconditional GETs to the configured streams, including the recorder. For the shipped config use /nodes/arm_left/stream?batch_ms=50, /nodes/camera/imu/stream or /nodes/camera/stream?streams=color&mode=jpeg&every=true. Query order is immaterial. A new reader gets the current schema. A slow reader is disconnected at its queue bound. The recorder reconnects and logs gaps. Closing the last reader releases the upstream. Different batch rates, formats, credentials and control requests keep separate semantics.
- For local tag detection use /nodes/hand_view/ and its /fiducials, /frame?observe=true, /stream?observe=true and /shared endpoints. Color-only preview clients and tag viewers share a single capped feed. Matching snapshots use a fresh frame from the active feed. Concurrent identical cold snapshots and overlay state streams are shared. The original /nodes/3d_perception/ API is still forwarded. Only HTML navigation is redirected.
- Full-rate camera recording and the 6 Hz marker feed are distinct. The marker feed carries the robot's synchronized pose, intrinsics and calibration input. For a simple preview during capture use the recorder's own preview to avoid that second feed. An overlay may skip frames. The full-rate recorder uses the ordered camera endpoint.
