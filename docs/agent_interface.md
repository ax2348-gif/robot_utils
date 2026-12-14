# Agent MoMa node (`agent_interface`)

Through the [workstation proxy](client.md#agent-moma), check `GET meta` for
`workstation.paths`. The proxy can supply `recording/` and `observations/` tools
at this same node. Its guide and OpenAPI list the active tools. The robot service
runs independently and a recording can outlive the agent session.

Started on 2026-11-11 as a copy of agent_nav (docs/agent_nav.md, now frozen). The plan is
docs/plans/agent_node_v1.md. On top of agent_nav's design (below):

- **One enable for the robot.** `POST /enable {base?, arm?}`: the base (pose_servo + the swerve
  lease) and the arm (this node takes the arm lease, renews it itself and enables the arm).
  `/disable`, the human's hold and the e-stop cover both.
- **The arm, forwarded** (`/arm/enable`, `/arm/disable`, `/arm/servo`, `/arm/home`, `/arm/gripper`,
  `/arm/cancel`; read-only `/arm/ik`, `/arm/geometry`, `/arm/state`). Each call is a transcript turn;
  the reply is the arm node's, unchanged (`ArmReply` passes its keys through; their schema is the arm
  node's), and refusals keep their status and fields. Not forwarded: track, chunk, profiles, TCP
  offset, limits.
- **Defensive wheel alignment** on `/arm/servo` (`align_wheels`, default true; the human's
  `POST /alignment?force=` overrides): along the grippers' mean horizontal velocity in base axes (each
  arm frame's rotation from its `GET /geometry` `arm_in_base`): this move's (measured TCP to the target
  over the duration the arm will plan: the requested one, else its soft TCP limits with min-jerk peaks)
  and every other arm's move still executing (its goal from the measured TCP over the rest of its
  planned duration). Moving arms under 0.02 m of horizontal travel don't count; all under it, a mean
  under 0.25 of the fastest arm's (opposite moves), or within 15° of the alignment in force (axis, no
  sign): nothing changes; otherwise pose_servo `/align` with that unit translation twist (drives
  coasting), waiting ≤ 1 s for `aligned`. Only an idle base, enabled here. The reply's `align` has
  `arms` (each moving arm's `travel_m`, `duration_s`, `v_xy`) and `mean_v_xy` on a robot with several.
- **Arm targets and waiting.** `/arm/servo` (and `/arms/{name}/servo`) also takes `delta` ({pos, rpy?, frame: arm |
  tool}: from the measured pose) and `point: fingertips` (the pose, or the delta's turn, is the fingertips' centre =
  end_link; the TCP is `tcp.offset_in_end_link` from it): resolved here into the TCP pose the arm node takes, from the
  arm's `GET /geometry` (reply `target`). `GET /arm/wait?timeout=` (≤ 60 s; `/arms/{name}/wait`) long-polls the arm's
  state every 0.1 s until its motion leaves executing / settling.
- **Bounded trajectories.** `POST /arm/trajectory` (`/arms/{name}/trajectory`): waypoints {t, pos, rpy?} as offsets
  from the measured pose of `point` (tcp | fingertips), in the arm frame's axes at the start (`world`, the teleop
  clutch) or the start pose's own (`tool`); straight between the waypoints at constant speed (rotations as rotation
  vectors, linearly), checked at every 20 ms and at every waypoint, refused whole (422, `code`) if any sample leaves the
  human's limits (`node.traj_limits`; `POST /trajectory/limits` as `X-Operator: human` or the page, within
  `TRAJ_CAPS`; in memory, reset at restart): `radius_m` 0.15 (sphere around the start), `max_speed` 0.10 m/s,
  `max_ang_speed` 0.5 rad/s (no acceleration limit: the owner's choice, 2026-12-12: at these speeds the velocity
  limit bounds every step, and an agent's uniform samples starting and stopping at full speed are valid), `max_rotation_deg` 45, `max_duration_s` 10, `min_tcp_past_front_m` 0 (every TCP sample
  at base x ≥ the frame's front edge + this: keeps the hands off the column and the camera mast; −0.3..0.3). Then
  defensive alignment along the TCP path's principal horizontal axis, and one arm-node `/chunk` (dt 0.02, `relative`:
  planned in full, then started from its first sample, blend 0.1 s; the arm plans it per sample with IK and refuses
  joint-speed or branch problems; it used to be sent with a fixed 0.6 s lead, and planning, 1.2-2.5 s on the Pi, ate
  the start). `preview: true`: nothing moves (a session, no enable); the TCP (yellow) and fingertip (magenta)
  paths drawn into the latest snapshot over the robot (`_robot_view` paths), and `trajectory.paths_base`.
- **The arms are not obstacles.** Depth points inside an arm's boxes (from its `GET /geometry`, grown 4 cm for the
  calibration) are the robot itself: a snapshot keeps the arms' boxes at capture and its path checks leave those
  points out (`check.own_points_excluded`); the reflex masks them with boxes the arm thread re-reads every 0.5 s while
  the base moves (and fresh at each goal), and uses no mask when they are over 2 s old (fail safe). Only as good as the
  camera and arm-mount calibration: an arm's points outside its grown boxes still count. The swept footprint is still
  the base's alone: the guide has the arms `home`d to drive.
- **Alignment waits for the wheels.** pose_servo's `align.aligned` counts only once the swerve reports the new steer
  twist (right after a new `/align` its rows still carried the previous one, already matched: re-alignments read
  aligned at once and the arm moved while the wheels turned; 2026-12-12).
- **Stop reflex: force / opt-in.** The human's `POST /reflex?force=` (default on) arms it for every
  goal; with it off, a goal's `reflex: true` arms it.
- **`since_last_call`** first in every agent reply (not the human's): the robot turns of the
  session since the agent's previous reply (a cursor over the transcript). Robot turns now carry a
  `source`: base (goal ends, anomalies, outside disables), reflex, arm (jams, a lost lease),
  estimator.
- **Arm jams** are polled from the arm node's `GET /jam` (4 Hz, while the lease is held here);
  the first read is the baseline.
- **Base anomalies:** the estimator pose departing > 1 cm or 1° from where an idle stretch began.
  Checked only with a session open, no goal running, pose_servo not moving / braking / holding,
  ≥ 1 s after that (or a stop), and the swerve lease pose_servo's or nobody's (`GET /lease` on the
  swerve when pose_servo is disabled). One event per push: crossing the threshold starts a push, and it is
  reported when the base has been still for 0.5 s (under 1 mm / 0.1° per 0.1 s) with the whole displacement and
  duration (or at once, if the idle stretch ends first); the rest pose is the next reference. (The first
  version reported every centimetre of a sustained push: 9 events in 3 s in the 2026-11-11 Codex MoMa run.)

The fake arm node for tests and offline trials is `sim.fake_arm_app()`.

- **`POST /view {camera}`** (2026-11-16): the selected camera node's latest colour frame, returned at
  once as base64 JPEG with its size, frame number and age. It is the camera node's own JPEG (`GET
  /snapshot/color`; MJPEG cameras' frames pass through unchanged): no capture, depth, registration or
  overlay, so it works for a camera with no robot-frame pose yet, such as the wrist camera. Cameras are
  `camera` (head) and `wrist_camera` by default (`--cameras`, names or name=URL). Read-only and needs no
  session; it is logged as a turn with the image, and the JPEG is also kept at `images/<name>`.


`python -m robot_utils.nodes.agent_interface` is the boundary between an AI agent and the robot. The agent
looks, measures and plans through read-only calls, and moves the base only with explicit goals. A
human can watch, and take part in, the exchange on the node's page.

- **For agents:** `GET http://<robot>/nodes/agent_interface/guide.md` is the whole briefing. Its
  source is `src/robot_utils/nodes/agent_interface/guide.md`. Give an agent that URL before a
  session; no agent-specific wrapper is needed.
- Page: `http://<robot>/nodes/agent_interface/`: the dialogue, the live view (image + BEV), controls, a
  command line for humans.
- API docs: `http://<robot>/nodes/agent_interface/docs`

## Personas and session avatars

**Persona** in the Agent MoMa page selects the field memory for everyone using this node.
The initial selection is `Codex_Ink`. Changes persist in `persona.txt` in the node data
directory. An unknown saved selection falls back to Fresh.

- `GET /persona` returns the active ID, choices, default avatar and relative memory URL.
- `POST /persona/fresh` or `POST /persona/Codex_Ink` selects a persona with
  `X-Operator: human`. This follows the operator convention and provides no authentication.
- `GET /memory/persona.md` returns the selected Markdown before or during a session.
  Fresh has a null memory URL and the route returns 204. There are no per-persona
  download routes. Add reviewed files under `agent_interface/personas/` and register
  them in `node.PERSONAS`. The [development journal](codex/journal.md) stays offline.

For a zero-shot comparison, select Fresh **before** starting a new chat and robot session.
Switching changes future reads. It preserves current session notes, prior transcripts,
and everything an agent has already seen. Session metadata records the opening persona
and avatar. Changes during a session appear in its log. Rapid starts in the same second
get a numeric suffix to keep transcripts separate.

**New session** previews a persona default, emoji, text or local picture. The browser
crops a picture to a 96 × 96 square before sending it. API clients can omit `avatar`
or pass up to 16 characters or a `data:image/…` URI up to 64 KiB. The session stores
the chosen avatar, including in exports.

## Principles (agreed 2026-11-08)

1. **Agent nav means agent nav.** No call ingests perception and moves the base on its own.
   - Perception (`/look`, `/query/*`) and planning (`/plan/*`) are read-only: they return data,
     proposals and overlay images.
   - Only `POST /goal` moves the robot, plus `/stop` and `/estop`, which stop it, and only when
     the agent or a human issues them.
   - There is no "go to what I clicked" endpoint: the agent queries, decides and issues the goal.
2. **Stopping is the only automatic action.** The stop reflex brakes, through pose_servo
   `/stop`, when registered depth shows obstacle points within the braking distance ahead of
   the motion. It is a guardrail, not obstacle avoidance; avoidance is the agent's job.
3. **Path checks are loud, never binding.** Goals and `/plan/check` report:
   - obstacle points in the swept footprint;
   - the clearance;
   - the share of the swept area the snapshot never saw (the blind zone);

   as `OBSTACLE` / `UNVERIFIED` / `STALE` warnings. The goal still executes as issued.
4. **Code for math and reflexes; the agent for decisions.**
   - Code does the unprojection, plane fits, transforms, the 50 Hz servo, the limits and the
     stops.
   - The agent decides what matters, where to go, and whether a path is acceptable (cardboard on
     the floor, a cable, a person).
   - Every tool shows its work: overlays and BEVs let the agent check that a selection or fit is
     what it meant.
5. **Asynchronous by default.** `POST /goal` returns at once, and `GET /goals/{id}/wait` is a
   long-poll the agent runs in the background. Meanwhile it can look, think, stop or replace the
   goal.
6. **The human is in charge.** A disable or e-stop from the page latches: the agent gets `423`
   until the human releases it. The human picks the safety profile, and the agent can only
   lower caps.

## Lessons folded into the guide

- **Selection purity (remote trial, 2026-11-08).** An agent watched by a collaborator reached for
  loose bounding boxes and got badly skewed 3D measurements. Floor and background pixels inside
  the box dominate centroids, extents and plane fits, especially for surfaces seen at an angle.
  The guide now tells agents to accept a box only when it contains just the desired pixels, and
  to prefer polygons, small inner boxes or disks, sequences of point / disk queries and
  exclusions. It also lists the sanity checks (`depth_fraction`, `inlier_fraction` / `rms_m`, the
  5–95 % spread, the overlay and BEV outline).

- **From the collaborator's logs (four sessions: parking at a whiteboard, then beside a table
  with the cable on the right):**
  - **Plane fits used for edges.** The guide now says planes give normals and lines give
    headings, and `/query/line` was added.
  - **Pixel coordinates reused after moving.** The guide now says pixels belong to one snapshot.
  - **The first park was not parallel.** The guide now has an alignment pattern with a
    measure-move-verify loop.
  - **Warning fatigue.** `STALE` now means "moved since the snapshot" (more than 0.10 m or
    0.35 rad) or older than 5 min, instead of older than 30 s. `UNVERIFIED` combined the last 6
    snapshots in the same world frame (since 2026-11-11: only the checked snapshot, plus those the agent names in
    `also_use`; an older view held the raised arm and blocked every path), and a turn in place gets a plain `note` instead of a
    percentage.
  - **Enable failed when the page held pose_servo.** Enable now adopts agent's own idle hold,
    re-applying the caller's caps.

## Robot description (`GET /robot`)

Read-only. It combines the description node (footprint, wheel modules, camera calibration source)
with the calibration 3d_perception uses (`base_to_color`), and derives:
- the camera's position, optical axis, pitch, yaw and roll in the base frame;
- the field of view at the colour resolution;
- the nearest visible floor (the blind zone) and where the image centre meets the floor;
- the active caps and hard limits.

`diagram` is a PNG with a side view (camera, vertical field of view, blind floor in red) and a
top view (footprint, wheels, visible floor to the horizon, blind wedge), to scale. The session's
opening reply includes a one-line camera summary. Without the description node the body falls
back to built-in constants, with a warning. The chat command is `robot`.

## Architecture

```
agent (curl) ──HTTP──► agent ──► 3d_perception  /frame, /calibration, /settings   (snapshots)
                          │     ──► estimator      /stream                          (pose at capture)
                          │     ──► description    /description                     (body, camera calibration)
                          │     ──► pose_servo     /enable /goal /stop /estop /state (motion)
                          │                         └─► swerve (lease, twists)
                          └── data dir: <session>/session.json, log.jsonl, thumbs/*.jpg
```

- **Snapshot:** one fused frame from 3d_perception, with the colour JPEG at 1280x720 and the
  registered depth (640x360 by default; `scale` up to 1.0). It carries the estimator pose
  interpolated at `t_color`, the camera-in-base transform, and the estimator `reset_id`. The
  last 30 are kept in memory at full resolution.
  - `look {scale}` changes 3d_perception's `scale` for one frame and restores it, so other
    viewers briefly see that resolution too.
- **Frames for goals, checks and places:**
  - `local`: x forward, y left; theta literal;
  - `global`: the estimator's world frame; theta takes the shortest turn;
  - `snapshot:<id>`: the base at that capture; refused after an estimator reset;
  - `place:<name>`.

  agent resolves every goal to a literal local goal for pose_servo, so multi-turn rotations
  in snapshot frames are kept.
- **Geometry** (`geometry.py`, pure):
  - Selections are point, disk, box or polygon in colour pixels, with exclusions. They are
    rasterised onto the depth grid.
  - Unprojection uses rays with the lens distortion removed.
  - `region` gives percentiles and the centroid in the base and world frames.
  - `plane` is a RANSAC + SVD fit. It reports the centre at the middle of its extent, a normal
    toward the camera, width and height for vertical planes, and `touches_image_edge` (with a
    warning that the centre and width may be biased).
  - Path check: the footprint (0.43 m + 0.05 m margin) is swept along the straight move with
    the heading interpolated. It counts points 0.04–1.6 m above the floor inside the sweep.
    Coverage is the share of floor samples in the sweep whose projection into the snapshot sees
    the floor (or something in front of it). The robot's own footprint is excluded.
  - BEV: top-down in the snapshot's base frame. Floor points are grey; obstacles orange to
    yellow by height; the nearest-visible-floor line is blue; the selection footprint has a thick
    magenta border; the swept path is green or red; never-seen samples are grey.
- **Stop reflex:** active while pose_servo is moving and a goal is armed.
  - About 6 times a second it registers a fresh frame and looks along the commanded velocity's
    direction for points in the band beyond the front edge. The band's length is the stopping
    distance plus a margin: `v·(tick + 0.35 s) + v²/(2·max_accel) + v·max_accel/(2·max_jerk) + margin`,
    where `tick` is the measured interval between checks (≥ 1/6 s; about 0.21 s in practice) and
    the jerk term covers pose_servo's deceleration ramp. Its width is the footprint plus 3 cm.
  - The margin is the gap left in front of what it sees: 0.12 m by default, or any value in
    (0, 1] m per goal (`reflex_margin_m`), so a slow final leg can end a few cm from a wall
    (sim, 0.05 m/s, margin 0.02: 4-5 cm) without touching it.
  - 25 or more points there → pose_servo `/stop` (it brakes within the caps), then a `Reflex stop`
    event in the dialogue with the counted points (`points_base`: 5/50/95 % x, y, z) and a `mask`
    image of them, and the goal ends `stopped`. The points can be false positives (the robot's own
    arm or load, depth noise): the mask shows what was counted. It re-arms on the next goal.
  - It is blind when the motion points more than 40° off the camera's view (it says so in
    `/state`), and within the camera's near blind zone.
- **Profiles** (server side; the human chooses, the agent may only lower):
  - `cautious` (default): 0.15 m/s, 0.5 rad/s, 0.2 m/s², 0.8 rad/s², jerk 0.8 / 3.0, goals ≤ 2 m / 3.2 rad.
  - `normal`: pose_servo's defaults, goals ≤ 3 m.
  - `survey` is an operator-selected profile for supervised navigation. It uses cautious
    acceleration and rotation limits and a speed cap of 0.08 m/s. Goals beyond 2 m
    require a checked reference. The maximum arc length is 8 m.
- **Continuous navigation** accepts the same optional `curve` on `POST /plan/check`
  and `POST /goal`. Use a global goal with the current estimator `reset_id` and sampled
  world XY in `curve.xy` as described in [pose servo](pose_servo_node.md).
  A curve needs a fresh, clear snapshot check and an active reflex. Curves execute
  as a single goal. Use the [workstation planner](client.md#point-and-click-navigation)
  for map and camera previews, drift margins and single-use confirmation.
- **Transcript:** every call is a dialogue turn: caller (agent, human or robot), kind, request
  (selections stay vector), reply, comment, images. It goes to memory (the last 1000) and to
  `<data dir>/<session>/log.jsonl`, with a 320 px thumbnail per image in `thumbs/`. Robot events
  are turns too: goal results, reflex stops, external disables, estimator resets. The page shows
  the live session at full resolution (images in memory) and falls back to thumbnails.
- **Human identity:** the page sends `X-Operator: human`. It is an honour-system header on a
  trusted network: the guide tells agents never to send it. It is not an authentication
  mechanism.

## Sessions on the page

The bar above the dialogue shows the live session and offers:
- **New session** (the human drives, avatar 🧑) and **End session**;
- **Clear view**: hides the turns shown so far, deleting nothing;
- **Export**: a zip of `session.json`, `log.jsonl` and `thumbs/`;
- **Sessions ▾**: the stored transcripts, newest first, with turns and size, each with **View**
  (read-only replay from the thumbnails, with a "Back to live" banner), **Export** and
  **Delete** (human only, confirmed, never the live session).

Every turn carries its `session` id, so a new session starts a fresh dialogue. The API side is
`GET /sessions`, `GET /sessions/{id}` (metadata + turns), `GET /sessions/{id}/export.zip`, and
`DELETE /sessions/{id}` (human).

## Chat commands (page, human)

`help` lists them:
- `look [scale] [grid] [step=N] [values=x|y|z|range|xz|xyz]` (e.g. `look grid step=50 values=xz`)
- `zoom [box u0 v0 u1 v1] [on sN] [step=N] [values=…]`
- `region <shape> [exclude <shape>…] [on sN]`
- `plane …`, `line u,v u,v …`
- `approach qN [standoff]`
- `check x y [θ] [frame] [arm x,y,z[,roll,pitch,yaw]] [gap=MM]` (draws the robot, with the arm as now or at that
  TCP pose)
- `goal x y [θ] [frame] [key=value…]`
- `geometry`, `geometry camera|arm dx dy dz [roll pitch yaw]` (degrees), `geometry reset`
- `stop`, `enable`, `disable`, `release`, `estop [reason]`
- `note …`
- `place name [x y θ [frame]]`

Shapes are `point u v`, `disk u v r`, `box u0 v0 u1 v1` or `poly u,v u,v u,v…`. Angles take
radians, or degrees as `90d`. Commands run exactly like the agent's calls and appear in the
dialogue as the human's turns.

## Zoom, grid values, the robot drawn, session geometry (2026-11-11)

- **Zoom** (`POST /zoom`) enlarges a held snapshot (no capture) with grid labels in the full image's
  pixels, so a point read off a zoom is a query coordinate as is. `look` and `zoom` take a grid `step`
  and `values` (x | y | z | range | xz | xyz): the base-frame depth value at each grid intersection, drawn on
  the image and returned as `samples`. It replaces the agents' local depth-grid scripts with the numbers
  drawn where they were measured.
- **`/plan/check` draws the whole robot** (base boxes from swerve.constants, the arm's boxes from the arm
  node's `POST /geometry`, the L/R fingertips) at the goal into the snapshot. The arm as it is now, or at a
  TCP pose (IK) or joint angles. It also returns the fingertips (goal base, snapshot base, world) and the
  depth points inside the arm's boxes. Planning only: nothing moves. Without an arm node it draws the base
  and says so.
- **Session geometry** (`GET`/`POST /session/geometry`): placements only (the colour camera in base, the
  arm frame in base), as described (via 3d_perception and the arm node), the session's corrections
  (≤ 5 cm, ≤ 3° per axis, reset per session, logged, saved as `geometry.json` with the session) and the
  effective result. The corrections apply to look, zoom values, queries (held snapshots are
  re-derived) and the robot drawn by check. The stop reflex reads the calibration fresh and never uses
  them; motion nodes never see them. Shapes (footprint, arm boxes) stay code constants. Making a correction
  permanent is the operator's change on the description node.

## Endpoints

See `guide.md` (Reference) and `/docs`. In addition:
- `GET /log?since=` (live turns), `GET /events` (SSE);
- `GET /sessions`, `GET /sessions/{id}/log.jsonl`, `GET /sessions/{id}/thumbs/{file}`;
- human only (`X-Operator: human`): `POST /release`, `POST /profile/{name}`, `POST /reflex?enabled=`.

Several arms (a bimanual robot, `--robot rebot_bimanual`): `/arm/*` is the first arm (`arm_left`), and
`/arms/{name}/*` (enable, disable, float, servo, home, gripper, cancel, ik, geometry, state, wait, trajectory) drives each arm with its own
lease held here; `GET /arms` lists them; `POST /enable`, `/disable` and the e-stop cover every arm (`arms` in the
replies and in `/state`). Replies and refusals name each arm (`arm_left: ...`); `/plan/check` draws every arm
(`robot.arms`; `arms: {name: {pose | q}}` imagines each; `arm` is the first's); `q` takes one angle per joint
(7 on the OpenArm). On the robot the landing page starts it with `--robot openarm_bimanual`
(deploy/openarm_bench/nodes.yaml; without it, it drove the reBot's `arm`).

## Options

`--pose-servo`, `--perception`, `--estimator`, `--description`, `--arm` (instance names or URLs; `none` to
skip the last two; `--arm` takes several, comma-separated, default the `--robot` profile's arms), `--profile cautious|normal|survey`,
`--data-dir`, `--no-require-imu` (simulation only: lets goals proceed without an IMU-fused heading).

## Simulation

`robot_utils.nodes.agent_interface.sim` holds a synthetic scene: floor, vertical rectangles (whiteboard)
and boxes in the world frame, rendered through the robot's real colour calibration and camera
mount. It also has `fake_perception_app(scene, pose_fn)`, which serves `/calibration` and `/frame`
like 3d_perception. tests/test_agent.py runs the whole stack on it: swerve sim, estimator
(odometry only), pose_servo, the fake perception and agent. Tests cover the plane fit to the
board, loud path checks, an approach plus goal reached, human holds and chat, and the reflex
stopping before a box.

## Known limits

- The reflex and path checks see only the camera's forward view, beyond the blind zone (about 0.8 m from the base centre; `GET /robot`).
  Depth misses glass, black or shiny surfaces and thin objects.
- Images other than the session thumbnails live in memory only (the last 200 renders); a
  restart keeps only the transcript and thumbnails.
- `look {scale: 1.0}` costs 3d_perception about 4× the registration time while it lasts.
