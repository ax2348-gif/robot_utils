# Bimanual robot and robot swap (plan, 2026-11-24)

Goal: the stack and the sim run a robot chosen by configuration: today's single-arm reBot, a bimanual robot
(first a mirrored second reBot arm in the sim, then the OpenArm torso), and later simulators and benchmarks that
are not our robot. Robot-specific knowledge sits behind one interface where that is cheap.

Status: step 1 (the robot profile, the mirrored bimanual variant through the description, the sim world, the arm
nodes and the sim stack) is built on `feat/bimanual`. The WBC's model and QP work with two end effectors (tested),
but the WBC **node** and the teleop still run one arm; see "Order" below.

## What is robot-specific today

Verified by reading the code (file:line as of `fix/sim-reset-arm-enable`); "assumed" marks what I did not check
end to end.

**Description node** (`nodes/description/`)
- `default_description.yaml`: the robot. Frame `arm` (front-right mount), components `base` (swerve_base),
  `arm` (rebot_ctl `ReBot_Arm_DM_mount_right.urdf`, prefix `arm_`), `camera`, `wrist_camera` (parent
  `arm_end_link`). `store.py` loaded only this file (plus the data dir's overrides).
- `model.py`: generic over components (any number of URDF components, each prefixed). reBot-specific: the
  `boxes` variant (`ARM_BOXES`, falls back to capsules for other URDFs), `package_root` knows `rebot_ctl` only.
  `model_version` hashes the description, calibrations and files: a robot swap changes it, as it should.
- Visual / collision element names of a URDF were not prefixed: using one URDF twice gave duplicate geom names in
  MuJoCo (fixed).
- `page.py` / `page_viz.py`: draw one arm (`frames_in_base.arm`, `../arm/links`).

**Sim** (`nodes/sim/`)
- `world.py`: `ARM_JOINTS = arm_joint1..6`, `has_arm`, one `Arm`, actuators `arm_joint*` / `arm_finger`, `_jaws`
  on `arm_finger_*`, `arm_op`, `_arm_reading`, `arm_lost`, snapshot `arm`. The arm model itself (`Arm`,
  `_arm_control`: reBot gripper constants, 6 joints, a kinematic servo) is reBot-specific.
- `node.py`: one backend socket `arm.sock`; robot_state.v1 overlay `arm`. `default_sim.yaml`: `components.arm`
  (start_q, servo, gripper speed, latency, watchdog), cameras by link name (`wrist_camera_*`).
- `limits.py`: arm joint speed / finger force from `arm/config.py` (the reBot's), swerve limits from
  `swerve/constants.py`. `stack_nodes.yaml` / `stack.py`: one `arm` instance.
- robot_state.v1 (`viz.py`): joints by model name: already generic.

**Arm node** (`nodes/arm/`): one reBot arm per process (the right design: one node instance per arm, one bus).
- Kinematics from rebot_ctl's hardware config URDF (`kin.py` `load_robot_model()`), the planner process
  rebuilds it by (limits, tcp) only. Its arm frame is the description frame `arm` (`queries.arm_in_base`,
  fallback the shipped yaml). `--sim world` always used `arm.sock`. `lock_names = {"arm"}` (both instances
  share the admin lock: conservative, kept). Gripper geometry, gains, `N = 6` are reBot facts.

**WBC** (`nodes/wbc/`): the math is per end effector, the node is one arm.
- Per-EE already: `model.py` `EESpec` / `WbcModel(urdf, ees)` (dicts keyed by EE), `controller.py`
  (`Snapshot.ees`, `Output.dq/qd` dicts, one QP over all EEs + the base, per-EE caps / kp / lead), `spec.py`
  (`Hints.ees`, `parse_hints`), datagrams `{"ees": {name: ...}}`, stream columns `<ee>_*`, `TargetBuffer` per EE.
- One arm: `WbcModel(urdf, (EESpec(...),))` with the default `"arm"` (`node.py:264`, `proc_node.py:136`);
  `--arm` = one arm node; single `arm_http`, `channel`, `arm_state`, `arm_lease_id`, `gap_max`, `Peers`,
  e-stop fan-out; the literal key `"arm"` in ~110 places of `node.py` and ~30 in `proc_node.py` /
  `control_proc.py` (commands, resync, gripper, lead bound, enable, limits, `/state`); `POSTURES` and stream
  columns `q_cmd1..6`; one `arm_age`; no arm-arm collision row (`controller.py` LIMITED).

**Quest teleop** (`nodes/quest_teleop/`, `tools/quest_teleop/`): `Config(hand="right", ee="arm")`: one
`Engagement` clutched by that hand's grip, gripper = that hand's trigger, output `{"ees": {cfg.ee: ...}}`,
`RobotState.from_row(row, ee="arm")`; the base reference (head walk, stick offset) is anchored to that one
engagement; e-stop to one `--arm`; oplog one `ee_*`. Hands telemetry already has both hands; buttons (Y/X arm,
A/B episodes) are global.

**Frontend / pages / recording**: instances are `{name, kind, start}`; two `kind: arm` instances work (sockets,
units and proxy paths come from the name). `page.html` `byKind("arm")` shows the first arm only; `viz_scene.py`
draws one arm. `collect` stream specs come from node names (`arm_left/stream` -> `arm_left.bin`): only the
default list says `arm/stream`. `agent_interface`: one `--arm`, `/arm/*` routes, geometry key `arm`.
`pose_servo`, `perception3d`, `estimator`: no arm assumptions found.

## The robot profile

A **robot profile** (`src/robot_utils/robots/<name>.yaml`, built) is what changes when the robot changes:

| key | what |
|---|---|
| `description` | the description YAML the description node starts from: `file: <pkg>:<path>`, or `extends: <profile>` + `overlay` (deep merge, `null` deletes). It holds the frames, components (URDF / procedural), cameras, **and the arms**. |
| `description.arms` | `{name: {component, joints, ee_link, gripper, tcp, base_link}}`; reBot defaults. Absent: the one arm `arm` if there is an `arm` URDF component (the robot as it was). |
| `sim` | merged over `default_sim.yaml` (per-arm `components.arms.<name>`, cameras, ...). |
| `stack` | `without`: registry instances that cannot run this robot yet. |
| `sim_only` | nodes refuse hardware. |

Decisions in the prototype (flagged for the user below):
- **One name per arm, everywhere**: the arm's name is its arm node instance, its description component (links and
  joints `<name>_*`), its description frame, its sim backend socket `<name>.sock` and its WBC end effector. No
  mapping tables.
- **The arms live in the description**, so they travel with the model: `GET /model` (and the bundle's model.json)
  has `arms` (`ModelArm`: name, prefix, joints, ee_link, base_link, gripper, mirror, frame, tcp). The sim world
  reads them from the bundle; the WBC would too. Consumers never need the profile file, only the description node.
- **Selection**: `--robot NAME` on the description, sim and arm nodes and on the sim stack; default
  `$ROBOT_UTILS_ROBOT`, else `rebot`. The stack writes a registry for the robot (`robot_registry`): description and
  sim get `--robot`, the `arm` entry becomes one entry per arm, `stack.without` instances are left out, and the
  start list's `arm` becomes the arm names. On the robot, `frontend/nodes.yaml` would list the instances the same
  way (not done: no bimanual hardware yet).
- **Per-arm node instances** take `--robot` and pick their arm by instance name (`Profile.arm(name)`; a one-arm
  robot's arm serves any name, so `--name arm2` still works on the default robot).

## The mirrored bimanual variant (built)

`robots/rebot_bimanual.yaml` (sim only): `arm_right` = today's arm (same URDF, same mount, renamed), `arm_left` =
its mirror image across the sagittal (x-z) plane at the front-left corner; the wrist camera stays on `arm_right`.

Mirroring (`robots/mirror.py`, description component key `mirror: true`): every frame is conjugated by
`M = diag(1, -1, 1)` (origins: y and roll / yaw negated; revolute axes `-M a`, prismatic `M a`; inertia `M I M`;
mesh scale y negated, which MuJoCo 4 and pinocchio accept). Consequences, all tested:
- the same joint values give the mirror-image pose ("mirrored convention"); joint limits, `start_q`, named poses
  and the arm config's `q_min_deg` carry over unchanged; gravity torques are identical at the same q;
- the left arm node loads the mirrored URDF for its own kinematics (`ArmSpec.urdf_path()`, a cache file in the
  temp dir; `ArmKinematics(urdf=...)`, also in the planner process), so its Cartesian API (IK, track, servo,
  geometry) is correct in its own arm frame;
- real hardware would need a per-joint sign map in the driver (the motors turn one way): the arm node refuses
  hardware for a mirrored arm or a `sim_only` robot.

Sim world: one `Arm` per arm (`arms` dict, `ArmIndex` per arm: qpos / qvel / actuators), per-arm config
(`components.arm` + `components.arms.<name>`), per-arm jaw collision boxes (mirrored for a mirrored arm), one
backend socket per arm (`<arm>.sock`; the one-arm robot keeps `arm.sock`), `/state` `arms` (and `arm` = the primary
arm: `arm`, else the first), robot_state.v1 overlay `arms`. `WorldArmBus(arm=...)`.

Default robot unchanged: same `model_version`, same joints and sockets; the existing sim, description and arm tests
pass. One visible change: URDF visual / collision names are now prefixed (`arm_finger_left_body`); nothing reads
them.

## Order to get there

1. **Profile + description + sim + arm nodes + stack** (built, this branch).
2. **WBC node, N arms** (the math is done and tested with two EEs on the bimanual model): build the model with
   `ee_specs(robot)` / the model's `arms` (`EESpec.from_arm`, built); turn `arm_http`, `channel`, `arm_state`,
   `arm_lease_id`, `gap_max`, `Peers`, the e-stop fan-out into dicts by EE; loop over EEs in enable / disable /
   send / resync / `_measured` / gripper (node.py, and the control process's pending enable: one `ArmChannel` per
   arm); per-EE `arm_age`; `--arm` becomes the profile's arms. Add an arm-arm minimum-distance row (two reBot arms
   can collide in front of the robot; the QP has none). Datagram, hint and stream formats need no change.
   Conflict note: node.py / proc_node.py / control_proc.py are the tuned real-time path; do this as its own branch
   with the WBC tests plus a two-arm sim run.
3. **Teleop, two hands**: `hand -> ee` map (`{"left": "arm_left", "right": "arm_right"}`), one `Engagement` per
   hand merged into one datagram, each hand's trigger its gripper; the base reference (head walk, stick offset)
   anchored to the head or to the first engaged hand (decision); oplog columns per EE; e-stop to every arm.
   Buttons stay global.
4. **Pages, agent_interface, collect**: landing page and `viz_scene` draw every `kind: arm` / every model arm;
   description page per arm; `agent_interface` routes `/arms/{name}/...` with a lease and geometry per arm;
   collect's default streams from the profile's arms.
5. **The real bimanual robot**: its profile, `frontend/nodes.yaml` instances, per-arm hardware config (serial
   bridge / CAN channel per arm node: the `--channel` already exists).

## How the OpenArm torso slots in

- A profile `openarm_torso.yaml` with its own description file: the torso as the root (or on the swerve base), two
  OpenArm URDF components (`arm_left`, `arm_right`, probably the vendor's own left / right URDFs, so `mirror: false`),
  `arms:` entries with its joint names (7 joints), `ee_link`, `gripper`, `tcp`, `base_link`.
- What is reBot-only and must become per-arm-type (assumed from reading, not verified against OpenArm): the arm
  node's bus / gains / gripper geometry (`arm/config.py`, `N = 6`, rebot_ctl), the sim's arm model (`Arm`,
  gripper constants, 6-vectors, `limits.py` from `arm/config.py`), `ARM_BOXES`, the WBC's 6-joint postures /
  `KP_FALLBACK` / `lead_torque` length and stream columns `q_cmd1..6`. The clean cut: an **arm type** registry
  (reBot, OpenArm) giving the driver, the gripper model and the limits, chosen by the arm entry (`type:`), with
  the node and sim code looping over `len(joints)` instead of `N`.
- Base: the torso may be fixed or on the swerve base; `Options.base` (fixed / planar / swerve) and the sim's
  swerve backend already handle "no swerve modules" for the model; the WBC needs a base-less mode (lock base joints).

## Other simulators and benchmarks

The profile + description node are the seam: a benchmark robot is a profile whose description names its URDF;
the arm / base backends are the per-node `--sim world` sockets (protocol.py), so a different simulator can serve
the same sockets (arm protocol: hello, enable, disable, gripper_motor, check_gripper, send, read). Cheap next step
(not done): document the arm and swerve socket protocols as the integration contract, and let `ArmSpec` carry a
`backend` (world socket name) so a non-MuJoCo simulator can stand in per arm.

## Decisions for the user

1. **Naming**: `arm_left` / `arm_right` (prefix-sorted with `arm`) vs `left_arm` / `right_arm`. The single-arm robot
   keeps `arm` (unchanged), so `arm_right` is a rename of today's arm on the bimanual robot.
2. **Selecting a robot**: `--robot` + `$ROBOT_UTILS_ROBOT` (built). Alternative: the description node is the only
   place that knows, everything else asks it (`GET /model` `arms`): the sim already does; the arm node uses its
   own `--robot` because it needs its URDF before the description node is up (could fetch it instead).
3. **Which hand drives which arm**: left hand -> `arm_left`, right -> `arm_right` (natural for third-person
   facing the robot's back), or mirrored when facing the robot. And which arm the current single-hand teleop
   drives on the bimanual robot until two-hand teleop exists.
4. **Mirrored convention**: same q = mirrored pose (built; shares limits, postures, gravity tuning). The real
   OpenArm likely ships left / right URDFs with its own convention; the profile takes either.
5. **Admin lock**: both arm instances share the `arm` lock (locking one locks both). Per-arm locks are a small change.
