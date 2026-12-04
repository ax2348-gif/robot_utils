# Split IK teleop (experimental, v1)

Status: plan (2026-12-03); steps 1 and 3 built (the node: docs/ik_teleop.md; its settings are `/ik/settings`, not
`/config`; the controller selector: docs/quest_teleop_node.md "The controller"). An alternative to the whole-body QP for Quest teleop: **the operator drives the base
directly** (head walking, sticks) and **each arm tracks its world target by IK on top of the base pose, which the arm
cannot move**. A separate node, `ik_teleop`, beside the WBC (not inside it); the Quest teleop node picks one.
Prompted by Anvil's SDK (docs.anvil.bot, developer.anvil.bot/sdk; anvil-web `drivers/quest.py`, its settings page and
API schema), whose static bimanual teleop feels more responsive than ours on the same arms.

## Why

Measured or seen on the robot (2026-12-02/03):

- the hand waits at a target while the joints catch up: our tracking is one velocity-level QP step per tick
  (`k_pos` 4/s, τ ≈ 0.25 s behind the feedforward), with acceleration limits twice (WBC, then the arm node), at
  50 Hz datagrams;
- base and arm share one QP: a released arm can block the base (bug-riding-arm), the reach rows tie the base's rate
  rows (the 12-02 "QP infeasible (base rate fallback)", fixed in b78a2bf, not deployed), the start charge and bands
  shape the base in ways the operator does not command;
- the operator already commands the base: the engaged base hint is the head's motion + the sticks (body_frozen.py).
  The QP mostly decides how much of the hand's motion the base takes, which teleop does not need: the human is the
  planner (coordinated walking-engaged manipulation matters; arm-during-stick-navigation does not).

## What transfers from Anvil

| Anvil | Here |
| --- | --- |
| Position-level IK, damped least squares iterated to convergence each tick (≤ 50 iterations, 1 mm / 0.01 rad, λ² = 4e-4 + \|e\|², limits in the solve, warm-started) | **yes**: the arm law (below). Fewer iterations per tick (warm start; 100 Hz, Python) |
| Elbow: a null-space lean toward a fixed per-arm **rest posture** (`rest_gain` 0.02 of each joint's distance per iteration, "as far as the arm can go without moving its tip"; while the clutch is held the arm leans to it within about a second); a solve that dead-ends on a joint limit restarts from the rest posture. No operator elbow input | **yes, selectable**: `elbow_mode: anvil` replicates it (below); the default `humanlike` keeps our swivel model + the operator's elbow hint |
| Joint targets walk toward the solution no faster than the hand speed + a floor | **yes**: settles without snapping, replaces our acceleration limits for teleop |
| Speed caps scaled uniformly from the last target, no acceleration limit | **yes** (joint_vel 5 / 3.5 / 8 rad/s); the arm node's soft acc cap stays as the net |
| Commands older than 100 ms are dropped and held | yes: the same staleness and armed latch as the WBC's client contract |
| Per-joint gravity scales | done: 9d41dbd (measured; not deployed) |
| Reseed the IK from the measured joints on clutch | **yes**: on engagement and on arming |
| 500 Hz RT loop, USB link to the headset | not now: hardware / rates are a later step |
| Static base, no base controller | **no**: ours is the base tracker below |
| No contact bound | keep ours: the lead bound as a per-joint clamp of the IK target around the measured joints |

## World-frame targets and base motion

The EE targets stay in the world frame, so the arm absorbs base motion within its workspace: a base that lags its
reference, sways, or slips a few cm leaves the hand where the operator put it. The arm does this through the base
pose the node uses (the estimator's latest, extrapolated by the commanded twist, as the WBC): it compensates real
motion as well as that pose follows it (latency: the estimator row's age; the extrapolation covers the commanded
part). Only the estimate's own noise, motion that did not happen, is reproduced at the hand. If that shows (sub-mm
expected from the 12-02 rows: check in step 2), smooth the pose between estimator rows with the commanded twist.

## Architecture

```
quest_teleop ──(the WBC's datagram contract, unchanged)──► wbc        (whole-body QP)
             └─────────────────────────────────────────────► ik_teleop (base tracker + per-arm IK)
                                                               ├─ base: the reference ─► twist ─► swerve
                                                               └─ per arm: T_base⁻¹ · target ─► IK ─► q_cmd ─► arm node
```

### The `ik_teleop` node (`src/robot_utils/nodes/ik_teleop/`)

A node of its own (FastAPI on a unix socket, `frontend/nodes.yaml`, the sim stack). It serves the **client side of
the WBC's contract** that quest_teleop uses, so quest_teleop talks to either the same way:

- `/lease`, `/enable` (the arm and swerve leases together), `/disable`, `/session`, `/hints`, `/disarm`, `/estop`,
  `/slots` (read), `/state`, `/stream`, `/fields`;
- the datagrams (target, chunk, alive; `armed` / `arm_seq`, `est_reset`, the swivel block) and the armed latch with
  its arming far-check, holds, staleness, stop paths;
- the stream columns quest_teleop reads (`base_x/y/yaw`, `base_vx/vy/w`, `<ee>_cmd_*`, `<ee>_meas_*`, `est_reset`,
  `armed`, `<ee>_limited_by`, the error columns); the QP-only columns are absent.

The control loop in its own SCHED_FIFO process, one thread, as the WBC's (docs/wbc.md "Processes"). The WBC is not
modified. The new node imports the WBC's stateless helpers where they fit unchanged (datagram parsing, the target /
chunk buffers, the arm joint channel client, `humanlike.py` / `swivel_geom.py`, the model); if one needs changing it
is copied, not edited in place, until the experiment is decided. The two exclude each other through the arm and swerve
leases: only one is enabled at a time.

**Base.** It follows only the base reference the client sends; the arms never move it.

- `commanded` (sticks, released): the velocity, within speed / accel / wheel limits.
- `hint` (engaged): `v = v_ff + k · e` (pose + heading), within the same limits; the feedforward already arrives (the
  60 ms LS slope of the head + stick).
- `locked`, a hold, disarmed: brake to zero within the rate limit.
- v1: that tracker (closed form, pose_servo's jerk-limited velocity law). v2 if the base visibly lags its reference:
  a short-horizon base MPC (0.5–1 s), the hint's feedforward extrapolated over it.

**Arms**, each tick per active arm:

1. **Target in the base frame:** `T_b = T_world_base⁻¹ · T_target` (the section above).
2. **IK:** DLS from the previous solution (warm start), position + masked orientation (the EE weights), λ² = λ0² +
   \|e\|², joint limits clamped in each iteration, until 1 mm / 0.01 rad or `ik_iters` (10); a dead end on a joint limit
   restarts from the rest posture (Anvil). Unreachable: best effort (the damping), `limited_by` reach.
3. **Elbow (null space)**, `elbow_mode` per node (page / API, below):
   - **`humanlike`** (default): the humanlike swivel target ψ* (`humanlike.py`) **plus the operator's elbow hint**
     (the datagram's `swivel`: `dpsi` since the engagement, `conf`; the WBC's semantics, docs/wbc.md "The operator's
     elbow"), as a swivel attractor projected into the IK's null space.
   - **`anvil`**: Anvil's rule, replicated (next section). The elbow hint is ignored (Anvil has none; `/state` says
     so).
   A 6-DOF arm has no null space: neither applies.
4. **Step toward the solution:** the vector scaled uniformly so the fastest joint moves at most at its share of
   `hand_speed + floor`, capped by `joint_vel`; `qd` = the step / dt as the velocity feedforward.
5. **Lead bound:** the new q_cmd clamped to the window around the measured joints (the WBC's window, as a clamp).
6. **Riding (released):** the target is base ∘ a fixed relative pose, so `T_b` is constant: the arm holds still in
   the base frame (the riding-arm bug cannot happen).

### Anvil's elbow rule (`elbow_mode: anvil`)

From Anvil's SDK reference (developer.anvil.bot/sdk: `anvil.kinematics.solve_ik`, `IkParams`, `EePoseController`,
`ArmTarget`; read 2026-12-03). Their solver is compiled Rust, not public; what the reference states is replicated
exactly, and every constant or detail it leaves open is marked below, a setting, and named in `/state`.

Stated, replicated:

- `IkParams` defaults: `max_iterations` 50 (1–200), `residual_m` 0.001, `residual_rad` 0.01, `damping_lambda_sq`
  4e-4 (≥ 1e-6), `rest_gain` 0.02 (0–1), `rest_q` zeros (the posture; "configure refuses a rest pose outside the
  arm's travel").
- Each solve step: a damped least-squares step toward the target pose with λ² = `damping_lambda_sq` + the squared
  pose error (meters and radians), **then** a lean toward `rest_q`: each joint `rest_gain` of its distance to rest,
  "as far as the arm can go without moving its tip".
- No joint leaves its limits: one that would is held on its limit and the others make up for it; a seed outside them
  starts from the nearest configuration inside.
- A target farther than any reach is stepped toward as one 10 m off the same way. No joint moves more than π/4 in one
  step. Stops within both residuals or at `max_iterations`, returning the last configuration (`converged` false).
- Ends short with a joint on its limit: start over from `rest_q`, and return that answer if it reaches the target.
- The controller: each new target solved from the previous solution, or from the measured joints when the target
  says `reseed_ik` (a clutch closing); the arm walks toward the solution no faster than `hand_speed_mps` plus a
  floor; **every tick while a pose is tracked, one posture step** (a lean toward `rest_q`, tip fixed, no faster than
  the floor: a still hand's elbow settles within about a second, then nothing moves); a held arm does not lean; a
  command older than 100 ms holds, posture too.

Not stated, our reading (settings, flagged):

- "Without moving its tip": the lean projected into the null space of the 6-row tip Jacobian (damped pseudo-inverse,
  the same λ²).
- "Held on its limit and the others make up": the joint clamped and its column removed, the step redone.
- The floor speed: unknown. "Settles within about a second" at 2 % a tick fits their 500 Hz loop (0.98⁵⁰⁰ ≈ 4e-5);
  at our 100 Hz, 2 % a tick leaves 13 % after 1 s. `rest_gain_per_s`: the per-tick gain scaled to keep their time
  constant (0.02 × 500 Hz ≈ 10 /s, about 0.096 a tick at 100 Hz) by default, Anvil's literal 0.02 a tick selectable.
  The floor: a setting (default 0.05 m/s, unknown to them).
- `rest_q` for the OpenArm: Anvil's robot description sets it and is not public; default zeros (their SDK default),
  editable per arm on the page.
- `hand_speed_mps`: the hand's translation speed, from the client's EE twist (their QuestTeleop computes it inside the
  SDK).

### The Quest teleop node: choosing the controller

No command-line flag: the page, the API, or automatic.

- `POST /controller {"use": "auto" | "wbc" | "ik_teleop"}` and a selector on the page; `auto` (default): whichever of
  the two is running (its socket answers / the landing page lists it); both: the last explicit choice (persisted in
  its data dir), else `wbc`.
- Switching: only while disarmed. It disables the one in force (its leases released), opens the other (lease, hints,
  enable, session) and stays disarmed: Y arms as usual. Refused (with the reason) during an episode.
- `/state.controller`: in force, available, the choice. Recording: the episode metadata names it.

### Settings: page and API only

`ik_teleop` takes no tuning flags (its node flags are the usual: name, instances, socket). `POST /config` while
disabled for `elbow_mode`, the IK parameters, `rest_q` per arm, the hand-speed floor, `rest_gain_per_s` / literal,
`ik_iters`, the base gains; the page edits them; persisted in its data dir.

## Steps

1. **`ik_teleop` node** with the IK and base laws in a pure module (`ik_teleop/control.py`) and tests
   (`tests/test_ik_teleop*.py`): converges on reachable targets, a still target gives no self-motion, the joint box,
   speed caps and lead clamp hold, the base ignores the EE, a riding arm stays constant in the base frame, a base
   shift is absorbed at the EE, the elbow hint turns the swivel without moving the EE; the contract tests the WBC's
   client tests use (latch, staleness, e-stop) against it; solve ≤ 3 ms for two 7-DOF arms on the Mac.
2. **Sim comparison** (both nodes in the sim stack; dynamic arm with Anvil's friction, the stiction boost): replay
   the 12-02 zip-tie session's headset records through quest_teleop to each; per hand: EE lag behind the target,
   steady error on fine moves, overshoot, joint-speed saturation, base tracking of the hint, hand motion from base
   motion and from estimator noise.
3. **The controller choice** in quest_teleop (page, API, auto, persisted); both elbow modes compared in step 2.
4. **Datagram rate back to the stream rate** (72 Hz; 50 Hz was the single-process CPU stopgap) if the Pi allows.
5. **Robot trial** (owner present, on request only): the two on the same fine and fast tasks.
6. Later, if worth it: base MPC (v2), a faster arm loop (CAN, 200–500 Hz) with the IK in it.

## Risks / open

- Python IK cost on the Pi: 2 arms × ≤ 10 iterations × a pinocchio Jacobian (~20–40 µs) ≈ 1 ms: fine at 100 Hz.
- No base help at full reach: the operator walks (the head drives the base); reach saturates, it is not extended.
- No collision check (as today).
- A contract drift between the two nodes: one shared client test suite run against both.
