# IK teleop node (`ik_teleop`)

`python -m robot_utils.nodes.ik_teleop` runs the split IK teleop (docs/plans/split_ik_teleop_v1.md) beside the WBC:
**the base follows only the client's base reference** (head walking, sticks), **each arm tracks its world target by
IK on top of the base pose**, which the arm cannot move. The controller is `ik_teleop/control.py` (`IkController`,
Anvil's documented DLS IK, the walk at the hand's speed + a floor, the two elbow modes; tests
`tests/test_ik_teleop_control.py`). quest_teleop drives either node (its page: **controller**,
docs/quest_teleop_node.md "The controller").

```bash
python -m robot_utils.nodes.ik_teleop                       # instance ik_teleop, UDP 127.0.0.1:9411
python -m robot_utils.nodes.ik_teleop --udp-host 192.168.8.209 --robot openarm_bimanual
```

Options: the WBC's instance and socket ones only: `--model`, `--robot`, `--arm`, `--swerve`, `--estimator`,
`--empty`, `--udp-host`, `--udp-port` (default **9411**; the WBC's is 9410), `--control process|thread`, `--name`,
`--port`. **No tuning flags**: the IK settings are the API / page (below); the WBC's `Config` keys (caps, timeouts,
gains the plumbing uses) are `/config`, as on the WBC. On macOS the sim's lenient stall limits apply (the WBC's
`--timing auto`). Registered in `frontend/nodes.yaml` and `nodes/sim/stack_nodes.yaml` as `ik_teleop`; the sim
stack starts it after the WBC (`DEFAULT_NODES`; with `--wbc-udp-port N` its port is N + 1).

## The WBC's node, another controller

The node is the WBC's framework unchanged (`WbcNode`, `ProcNode`, the control process `ControlCore`, the server
`create_app`, docs/wbc.md), with `IkController` plugged in through the WBC's only two hooks:

- **the controller factory**: `controller` (a dotted path, `robot_utils.nodes.ik_teleop.control:IkController`;
  default None = the QP) passes `ProcNode` → the control process's params → `ControlCore` → `WbcNode._setup_control`
  (`wbc.node.make_controller`);
- **controller settings**: `ctl_settings` (applied whenever the controller is built, a slot change too) and
  `set_ctl_settings(dict)` (the control process's `ctl_settings` command: `ctl.configure(dict)`; 404 for a controller
  without settings, 422 when refused).

So the **client contract is the WBC's** (docs/wbc.md "Using it"): `/lease`, `/enable` (the arm and swerve leases
together), `/disable`, `/session`, `/hints`, `/disarm`, `/estop` (+ `/estop/clear`), `/slots`, `/state`, `/stream`,
`/fields`, `/config`; the datagrams (target, chunk, alive; `armed` / `arm_seq`, `est_reset`, the `swivel` block), the
armed latch with its arming far-check, staleness, the holds and stop paths; the same stream columns (the QP-only ones
carry what the IK fills: `solves` = IK iterations, `manip` / `reach` NaN). The WBC and ik_teleop exclude each other
through the arm and swerve leases: one is enabled at a time. `tests/test_ik_teleop_node.py` runs the contract tests
against both.

The elbow: `elbow_mode` **humanlike** (default) uses the WBC's human-like swivel model **plus the operator's elbow
hint** (the datagram's `swivel`, as on the WBC); **anvil** leans to `rest_q` and ignores the hint (`/state`
`ik.elbow_hint` says which).

## IK settings: `GET` / `POST /ik/settings`

`IkSettings` (control.py): `elbow_mode` (humanlike | anvil), Anvil's IK parameters (`max_iterations` 1–200,
`residual_m`, `residual_rad`, `damping_lambda_sq` ≥ 1e-6, `rest_gain` 0–1, `rest_gain_match`), `rest_q` per arm
(rad; missing = Anvil's OpenArm v2 rest: left (0, −10, 0, 90, 0, 0, 0)°, right (0, +10, 0, 90, 0, 0, 0)°, read from
their SDK's shipped workcell; refused outside the arm's travel), `floor` (m/s, the walk above the hand speed; Anvil's
0.09, measured), `tcp_max_mps` (the walk's TCP speed cap; Anvil's 1.5), `vel_ff` (0–1), `k_base` (1/s), `base_deadzone_m` (0.02: the
base's position dead zone, in place of the hint's own `tol`, 0.10 from quest_teleop) and `base_ff_min` (0.02 m/s: the
hint's linear feedforward is zero below it), so head sway while clutched does not make the swerve re-steer back and
forth (the owner, 2026-12-04: it chattered with the hint's 10 cm and the raw feedforward). `base_ff_min_omega` (0.05 rad/s: the
yaw-rate feedforward likewise; head yaw jitter had the base yawing back and forth on 43 % of armed ticks, ~0.05
rad/s, twice a second: faster than the world-frame arms can compensate), `walk_acc_scale` (1: the walk's joint
acceleration within the arm's own caps, braking to the solution relative to its own motion; 0: none, Anvil's walk.
Unlimited, the walk outran the arm node's limiter, the command got > 0.25 rad ahead and was re-synced to the measured
joints dozens of times: a sawtooth, seconds to re-track; 2026-12-04). Presets keep the base keys; `anvil` sets
`walk_acc_scale` 0.

**Anvil mode is measured, not guessed** (2026-12-03): the owner's OpenArm is an Anvil robot, and their
`anvil-robotics` 2.1.0 SDK was run black-box (its public API only; no decompiling, per its license 2(d)). Its
`solve_ik` is reproduced to < 1e-9 on 1466 of 1500 random single steps (the rest: a nearly straight elbow with a
joint on its limit), and its EePoseController's walk (joint-origin chords ≤ (hand speed + 0.09 m/s) dt), posture step
(capped at 0.09 m/s, 1e-6 rad deadband) and speed caps by ticking it. The algorithm is in control.py's docstring.
Ours runs at 100 Hz (theirs 500): `rest_gain_match` keeps their posture time constant.

- `GET /ik/settings`: `settings`, `defaults`, `notes` (`source`: how Anvil's rule was measured; `ours`: where ours differs), `editable` / `why_not`, `elbow_hint`, `arms` (per arm slot: `dof`, `active`, joint limits `lo` / `hi`),
  `file`, `load_error`.
- **Presets:** `POST /ik/settings {"preset": "anvil" | "defaults", ...}` (the page's buttons): a whole set over the
  current settings, the other keys over it; `k_base` (the base's) is kept. `anvil`: Anvil's teleop arm layer as
  their SDK runs it: `elbow_mode` anvil with their rest pose, the IK defaults, floor 0.09 m/s, TCP cap 1.5 m/s, and
  `vel_ff` 0 (their QuestTeleop sends no velocity target: kd damps the measured velocity). Not in it: their joint
  speed caps (the URDF's top speeds, 10.5 / 3.8 / 12.6 rad/s; ours are the arm node's, arm_type.yaml), their MIT
  gains and gravity scales (the arm node's profile). `GET` lists them under `presets`.
- `POST /ik/settings` (any subset, no lease): **only while disabled** (409 while enabled or enabling); 422 with the
  reason when invalid (nothing changes); applied by the control process's controller, then saved.
- **Persisted** in `~/.local/share/robot_utils/ik_teleop/settings.json` (loaded at start over the defaults; a bad
  file: the defaults, `load_error`).
- `/state` adds `controller: "ik_teleop"` and `ik` (`elbow_mode`, `elbow_hint`, `settings`, `load_error`).

## The page

The WBC's page (state, plots, control, slots, config) with an **IK settings** card: the elbow mode selector, rest_q
per arm in degrees (their limits in the tooltip), the other settings, Apply / Revert (disabled while enabled), and the
"our reading" notes. `/meta` kind `ik_teleop`.

## Code

`src/robot_utils/nodes/ik_teleop/`: `control.py` (the controller), `node.py` (`IkProcNode` / `IkThreadNode`: the
WBC's node classes with the IK settings), `server.py` (the WBC's app + `/ik/settings`, its page, `/meta`,
`/health`), `page.py` (the WBC's page + the settings card), `__main__.py`.

## Velocity reference (2026-12-04)

The MIT velocity reference sent with each command is the operator's **hand twist** (the target's feedforward:
quest_teleop's 60 ms least-squares slope of the hand, the base's rigid-body motion at the hand subtracted) through the
arm's damped Jacobian pseudo-inverse at the current command, times `vel_ff`, within the joint speed caps: zero for a
still hand. It is never derived from the position steps: the walk chases the IK solution within a tick, so its rate
was the solution's noise times 1/dt; sent as the reference it shook the arms (jumps of 0.5-1.3 rad/s a tick,
saturating the arm node's slew limit on most ticks). The QP never shook: its velocity was the target's twist plus
`k_pos` (4/s) times the error. The position command (kp) corrects every error. The twist's quality (the 12-04
recording): still, 0 mm/s p50 and 13-16 mm/s p95; between datagrams it changes 3-5 mm/s p50 (p95 ~45 mm/s), the
angular part 0.5 rad/s p95. quest_teleop's `twist_source` `native` (from the next grip) takes the hand's part from
the controllers' own velocity instead (no window lag; needs a headset build that sends it). **The elbow default is
`anvil`** (the owner, 2026-12-04: it works better).

**Speed fade (2026-12-04, the owner):** the feedforward is scaled by `ff_scale(speed) = (σ((speed − ff_mid) / ff_width) −
σ(−ff_mid / ff_width)) / (1 − σ(−ff_mid / ff_width))`, σ the logistic: exactly 0 for a still hand, ½ at `ff_mid`
(0.10 m/s), ~1 above `ff_mid` + 3 `ff_width` (0.03 m/s); speed = the fingertips' linear speed from the relative hand
twist, `|v + ω × R (−tcp)|`: the gripper's own fingertip point (`robots/grippers.py`: end_link's origin, 0.2026 m
ahead of the OpenArm's wrist-centre TCP), so a wrist turn counts by how fast it moves the tips. Fine manipulation gets (almost) no velocity reference,
fast moves keep up. `ff_mid` 0: always full. `diag.ff_scale` per arm.

## The step limiter (the default, 2026-12-04; `walk`: `step` | `anvil`)

How the command follows the IK solution each tick, per joint, with `e0 = q_sol − q_cmd` (the owner's rule):

```
step = qd_hand·dt + c·e0 + walk     # qd_hand = J⁺ · the relative hand twist (full, not faded); c = 1 − 0.5^(dt / gap_half_life);
                                    # walk = e0 · min(1, floor·dt / chord(e0)): Anvil's floor walk as a boost (every joint
                                    # origin within floor·dt): small gaps crossed at once, large ones at least at the floor
step = clip(step, ±v_max·dt)        # the joint speed caps
|step| ≤ (|qd_meas|⁺ + a·dt)·dt     # speed-ups within walk_acc_scale × the arm's acceleration caps, from the arm's
                                    # measured joint velocity (⁺: in the step's direction; against it from 0); slowing never limited
step = clip(step, ±|e0|)            # last: lands on the solution, never crosses it
```

then the lead bound clamp and the joint limits (both only shrink it). With the hand's motion `s` per tick (≈ `qd_hand·dt`)
the gap after a tick is `(1 − c)·(gap + s) − …`: it halves every `gap_half_life` (0.1 s) however the hand moves, and a
reversing hand is followed (the command may move with it, away from the solution, never across it). A lagging command
recovers as fast as the arm's caps allow: Anvil's walk (`walk: anvil`, the `anvil` preset) crawled back at hand speed
+ 0.09 m/s once the hand slowed. The acceleration block it replaces was buggy (it limited slowing down too and allowed
the solution's own velocity on top: the command could cross the solution).

**State:** the controller keeps the last IK solution (the next solve's seed) and reads the arm's state (measured
joints and velocities) each tick; no cached command drives a decision. (The node framework integrates the command
`q_cmd`: the setpoint the MIT loop holds, as for the WBC; the base's rate limit starts from its last commanded twist;
the human-like elbow mode keeps its swivel filters.)
