# IK whole-body control node (`ik_wbc`)

`python -m robot_utils.nodes.ik_wbc` runs the split IK teleop (docs/plans/split_ik_teleop_v1.md) beside the WBC:
**the base follows only the client's base reference** (head walking, sticks), **each arm tracks its world target by
IK on top of the base pose**, which the arm cannot move. The controller is `ik_wbc/control.py` (`IkController`,
Anvil's documented DLS IK, the walk at the hand's speed + a floor, the two elbow modes; tests
`tests/test_ik_wbc_control.py`). quest_teleop drives either node (its page: **controller**,
docs/quest_teleop_node.md "The controller").

```bash
python -m robot_utils.nodes.ik_wbc                       # instance ik_wbc, UDP 127.0.0.1:9411
python -m robot_utils.nodes.ik_wbc --udp-host 192.168.8.209 --robot openarm_bimanual
```

Options: the WBC's instance and socket ones only: `--model`, `--robot`, `--arm`, `--swerve`, `--estimator`,
`--empty`, `--udp-host`, `--udp-port` (default **9411**; the WBC's is 9410), `--control process|thread`, `--name`,
`--port`. **No tuning flags**: the IK settings are the API / page (below); the WBC's `Config` keys (caps, timeouts,
gains the plumbing uses) are `/config`, as on the WBC. On macOS the sim's lenient stall limits apply (the WBC's
`--timing auto`). Registered in `frontend/nodes.yaml` and `nodes/sim/stack_nodes.yaml` as `ik_wbc` (`ik_teleop` before 2026-12); the
sim stack starts it after `qp_wbc` (`DEFAULT_NODES`; with `--qp-wbc-udp-port N` its port is N + 1).

## The WBC's node, another controller

The node is the WBC's framework unchanged (`WbcNode`, `ProcNode`, the control process `ControlCore`, the server
`create_app`, docs/wbc.md), with `IkController` plugged in through the WBC's hooks:

- **the controller factory**: `controller` (a dotted path, `robot_utils.nodes.ik_wbc.control:IkController`;
  default None = the QP) passes `ProcNode` → the control process's params → `ControlCore` → `WbcNode._setup_control`
  (`wbc.node.make_controller`);
- **controller settings**: `ctl_settings` (applied whenever the controller is built, a slot change too) and
  `set_ctl_settings(dict)` (the control process's `ctl_settings` command: `ctl.configure(dict)`; 404 for a controller
  without settings, 422 when refused);
- **controller status**: the controller's `info` (plain data; the QP has none) goes with the control snapshot to
  `/state` `controller_info` ("The compiled core").

So the **client contract is the WBC's** (docs/wbc.md "Using it"): `/lease`, `/enable` (the arm and swerve leases
together), `/disable`, `/session`, `/hints`, `/disarm`, `/estop` (+ `/estop/clear`), `/slots`, `/state`, `/stream`,
`/fields`, `/config`; the datagrams (target, chunk, alive; `armed` / `arm_seq`, `est_reset`, the `swivel` block), the
armed latch with its arming far-check, staleness, the holds and stop paths; the same stream columns (the QP-only ones
carry what the IK fills: `solves` = IK iterations, `manip` / `reach` NaN). The WBC and ik_wbc exclude each other
through the arm and swerve leases: one is enabled at a time. `tests/test_ik_wbc_node.py` runs the contract tests
against both.

The elbow: `elbow_mode` **humanlike** (default) uses the WBC's human-like swivel model **plus the operator's elbow
hint** (the datagram's `swivel`, as on the WBC); **anvil** leans to `rest_q` and ignores the hint (`/state`
`ik.elbow_hint` says which).

## IK settings: `GET` / `POST /ik/settings`

`IkSettings` (control.py): `elbow_mode` (humanlike | anvil), Anvil's IK parameters (`max_iterations` 1–200, default
5 (2026-12-10; 10 on 2026-12-05, 2 on 2026-12-07), the anvil preset 50,
`residual_m`, `residual_rad` (null: one weighted residual), `damping_lambda_sq` ≥ 1e-6, `rest_gain` 0–1,
`rest_gain_match`), `rot_weight` (m per rad, null = |tcp|: the position/rotation cost; "The step limiter"),
`walk` (step | anvil), `step_ik_iters` (1–50, 5), `gap_half_life`, `limit_mode` (smooth | hold), `limit_margin`
(0.15 rad), `limit_damping` (2.0; "Joint ranges"), `rest_q` per arm
(rad; missing = Anvil's OpenArm v2 rest: left (0, −10, 0, 90, 0, 0, 0)°, right (0, +10, 0, 90, 0, 0, 0)°, read from
their SDK's shipped workcell; refused outside the arm's travel), `floor` (m/s, the walk above the hand speed; Anvil's
0.09, measured), `tcp_max_mps` (the walk's TCP speed cap; Anvil's 1.5), `vel_ff` (0–1), `k_base` (1/s), `base_deadzone_m` (0.05, the owner's setting; 0.02 at first: the
base's position dead zone, in place of the hint's own `tol`, 0.10 from quest_teleop) and `base_ff_min` (0.05 m/s; 0.02 at first: the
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

- **Defaults = the deployed configuration** (2026-12-05, EXPERIMENTAL; tag `openarm-tuning-2026-12-05-experimental`):
  `walk` step, `limit_mode` smooth, `elbow_mode` anvil, `max_iterations` 5 (2026-12-10; 10 until 2026-12-07, then 2: under `walk` step the full solve only gives the elbow's reference, the seed and the reach flags, and it converges over ticks, but with 2 the elbow reference trailed on compound moves near a limit and the hand arrived up to twice as late), `walk_acc_free` every joint (the
  speed-up limit off: only the joint speed caps and the lead bound; with the arm's TEMPORARY 10000 rad/s² caps,
  nothing limits acceleration), `base_deadzone_m` / `base_ff_min` 0.05. The `anvil` preset keeps Anvil's binary
  limit rules: with a joint on its range its posture lean chattered in a 3-tick (33 Hz) null-space cycle that the
  arm felt as a buzz (left J5 on its range, 2026-12-05); the defaults' smooth limits do not.
- `GET /ik/settings`: `settings`, `defaults`, `notes` (`source`: how Anvil's rule was measured; `ours`: where ours differs), `editable` / `why_not`, `elbow_hint`, `arms` (per arm slot: `dof`, `active`, joint limits `lo` / `hi`),
  `file`, `load_error`.
- **Presets:** `POST /ik/settings {"preset": "anvil" | "defaults", ...}` (the page's buttons): a whole set over the
  current settings, the other keys over it; `k_base` (the base's) is kept. `anvil`: Anvil's teleop arm layer as
  their SDK runs it: `elbow_mode` anvil with their rest pose, the IK defaults in their metric (`rot_weight` 1,
  `residual_rad` 0.01), `walk` anvil, floor 0.09 m/s, TCP cap 1.5 m/s, and
  `vel_ff` 0 (their QuestTeleop sends no velocity target: kd damps the measured velocity). Not in it: their joint
  speed caps (the URDF's top speeds, 10.5 / 3.8 / 12.6 rad/s; ours are the arm node's, arm_type.yaml), their MIT
  gains and gravity scales (the arm node's profile). `GET` lists them under `presets`.
- `POST /ik/settings` (any subset, no lease): **only while disabled** (409 while enabled or enabling); 422 with the
  reason when invalid (nothing changes); applied by the control process's controller, then saved.
- **Persisted** in `~/.local/share/robot_utils/ik_wbc/settings.json` (loaded at start over the defaults; a bad
  file: the defaults, `load_error`). The old `ik_teleop/` dir moves there once, when `ik_wbc/` does not exist.
- `/state` adds `controller: "ik_wbc"` and `ik` (`elbow_mode`, `elbow_hint`, `settings`, `load_error`, `core`:
  `controller_info`, which numeric path runs: "The compiled core").

## The page

The WBC's page (state, plots, control, slots, config) with an **IK settings** card: the elbow mode selector, rest_q
per arm in degrees (their limits in the tooltip), the other settings, Apply / Revert (disabled while enabled), and the
"our reading" notes. `/meta` kind `ik_wbc`.

## Code

`src/robot_utils/nodes/ik_wbc/`: `control.py` (the controller), `nbcore.py` (its numba kernels: "The compiled
core"), `node.py` (`IkProcNode` / `IkThreadNode`: the WBC's node classes with the IK settings), `server.py` (the
WBC's app + `/ik/settings`, its page, `/meta`, `/health`), `page.py` (the WBC's page + the settings card),
`__main__.py`.

## The compiled core (numba; 2026-12-10, EXPERIMENTAL: branch `exp/numba-ik`)

On the Pi under teleop the control thread was ~89 % busy, the arms' IK 63 % of it, and ~90 % of that Python / numpy
call overhead on 6x7 arrays. `nbcore.py` has numba versions of the per-tick numerics; `control.py` runs them when
numba imports, else the pure path (the code above, unchanged). **No flag or env var**: `/state` `controller_info`
(and `ik.core`) says which: `core` numba | numpy, `why` (numpy: no numba, a kernel that failed, or results that
differ), `fallbacks` (kernel calls that raised and ran the pure path instead), `cache`, `warmup_s`, `numba`.

- **What is compiled** (limit_mode smooth, the default): the full solve's step (`_step` without the lean) and the
  stepped solve's loop body (the tube clamp, the smooth limit cost, both damped solves), the posture step's
  `g (I - J⁺J)(rest - q)` (anvil), the velocity reference's damped pseudo-inverse, the elbow's null pull, and the step
  walk from the hand's step to the clipped command (`_step_limits`, `_uniform_scale`, `_headroom`, the lead backstop,
  the damper, the range clip). Kinematics stay pinocchio's (`WbcModel`), in Python: each solve iterate runs one
  `computeJointJacobians`, which gives the pose (the convergence test) and the next step's Jacobian (the pure path
  places the joints twice, then the Jacobian). Not compiled: limit_mode hold and the rest lean (the anvil preset), the
  anvil walk, the human-like elbow, the chord caps (pinocchio).
- **Bit-identical to the pure path**: each kernel is the numpy code's operations in its order (np.maximum's NaN rule,
  Python's min / max, `x ** 2` as `x * x`, numpy's array layouts before every BLAS call); BLAS / LAPACK (dot, gemv,
  gemm, gesv, gesdd, gelsd) through scipy's bindings, the same routines; `JᵀJ` and `JJᵀ` come in from numpy (numpy
  computes them by syrk, numba has only gemm: other roundings). No fastmath (below).
- **Checked on the machine itself**: the controller's construction runs three ticks of each path (in reach, a longer
  move, out of reach; every arm; the default settings) and keeps the core only if every dq and qd is the same bit for
  bit; else the pure path with the reason. This covers another BLAS: on the Pi numpy's bundled OpenBLAS and scipy's
  are separate builds, and numba's linear algebra needs scipy at all. The same ticks are the **warm-up**: every kernel
  is compiled (or loaded) with the ticks' own types, then `disable_compile`: a type a tick was not compiled for
  raises instead of compiling, and that call runs the pure path (`fallbacks`). Scalars are passed as floats (an int
  setting would be a new type).
- **Cache** (`cache=True`): `__pycache__/nbcore.*.nbi|nbc` beside `nbcore.py` when writable, else numba's user cache
  (`~/.cache/numba`, or `$NUMBA_CACHE_DIR`); keyed by the source file's path and mtime, so a pull that changes
  `nbcore.py` recompiles once, at the next controller construction (the control process's start or a slot change:
  before any tick; the start timeout is 60 s). Mac (M-series): cold 6.9 s, cached 0.15-0.3 s (import numba 0.1 s),
  a second controller in the process 0.02-0.06 s (the check).
- **Measured** (Mac, `tests/test_ik_wbc_control.py`'s replay, the controller's step alone, both arms, per arm and
  tick, best of 7 x 600 ticks): in reach 293 -> 147 us (-50 %), out of reach (0.5 m) 598 -> 212 us (-65 %),
  bit-identical. The Pi is not measured yet.
- **fastmath** (same replay): off -25 % / -64 % (that run's pure path 295 / 901 us), `{'contract', 'arcp', 'nsz'}`
  -28 % / -63 %, full -26 % / -59 %: no gain beyond the noise, and not bit-identical (max |diff| 3.9e-15 in reach,
  4.8e-3 rad out of reach: the iterations diverge). Off. Never 'nnan' / 'ninf' (LLVM may drop the isfinite tests).
- **Not taken**: the whole solve in one compiled call with the arm's own chain kinematics and log3 (FK and J within
  7e-16 of pinocchio, log3 3e-10 near pi): -35 % in reach (slower than the above), -71 % out of reach, not
  bit-identical (max |diff| 4.3e-3 out of reach).
- **Tests**: `test_compiled_core_is_bit_identical` (replays, in / out of reach / a lagging arm at the edge, each
  limit mode, walk, elbow mode; no fallback, no new signature), `test_compiled_solves_are_the_pure_ones`,
  `test_without_numba_the_pure_path_runs`, `test_a_core_that_differs_or_fails_is_turned_off`,
  `test_a_kernel_failing_in_a_tick_falls_back_to_the_same_result`.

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
(0.10 m/s), ~1 above `ff_mid` + 3 `ff_width` (0.03 m/s); speed = `|v| + |ω|·|tcp|` of the relative hand twist: a
sphere of fingertip radius around the wrist centre (the OpenArm's TCP is the wrist centre, J6/J7's common origin; the
fingertips, `robots/grippers.py` end_link's origin, are |tcp| = 0.2026 m from it), so a turn about any axis counts by
how fast it could move the tips (the owner, 2026-12-05). Was the tip point's own speed, `|v + ω × R (−tcp)|`: a roll
about the gripper's axis counted as still, and v could cancel ω × r. Fine manipulation gets (almost) no velocity reference,
fast moves keep up. `ff_mid` 0: always full. `diag.ff_scale` per arm.

## The step limiter (the default, 2026-12-04; `walk`: `step` | `anvil`)

How the command follows the target each tick (the owner's rule), in Cartesian space so a step is straight at the hand:

```
⟨a,b⟩ = a_p·b_p + w² a_ω·b_ω                      the explicit cost: w = rot_weight (m per rad; None: |tcp|,
                                                  0.2026 m on the OpenArm: rotation counted at the fingertips)
e    = target ⊖ FK(q_cmd)                         6D pose gap (world; position, log-map rotation)
λ    = ⟨v_hand, e⟩/⟨e, e⟩·dt                      the hand's twist projected onto the gap
     + c                                          the decay: c = 1 − 0.5^(dt / gap_half_life), 0.1 s
     + min(1, floor·dt / ‖e‖)                     Anvil's floor walk as a boost (floor 0.09 m/s at the tips)
λ    = clip(λ, −1, 1)                             never crosses the target, never more than the gap away
q_st = IK(FK(q_cmd) ⊕ λe) from q_cmd              the stepped solve (solve_step): position + λe_p, rotation
                                                  exp(λe_ω)·R_cmd; solve_ik's step and damping in the same metric,
                                                  no restart, no rest lean, ≤ step_ik_iters (5) steps, converged
                                                  within 0.1 % of ‖λe‖; joint ranges as a cost ("Joint ranges")
Δq   = (q_st − q_cmd) + k·N c (q_sol − q_cmd)     N: exact null space of J(q_cmd) (limit-weighted: "Joint
                                                  ranges"); the elbow toward the full solution's
                                                  (Anvil's lean lives in q_sol), k ∈ [0, 1]: only the headroom the
                                                  hand leaves, the largest k with every joint within its limits
                                                  below, solved per joint (no bisection: 13 % of the Pi's control
                                                  thread on 2026-12-10)
step = s Δq                                       ONE scale s ∈ [0, 1] for the hand's part: every joint within its
                                                  speed cap, its speed-up limit (walk_acc_scale × the arm's
                                                  acceleration cap, from the measured velocity, the wrist exempt:
                                                  walk_acc_free; slowing never limited); hold: and its range
```

Then the lead bound clamp (the contact-force net), the range damper (smooth) and the range clip.

**Lead bound (2026-12-05):** on the latest reading only: the next command within `lead_torque` / kp (0.30 rad on
J1–J4, 0.25 on the wrist with the soft gains; at most the arm's `max_lead`) of the measured joints, inside the
uniform scale (the step keeps its direction) and as the per-joint backstop. Nothing extrapolated: the readings are
under a tick old. The WBC's window (`controller._lead_bounds`) adds the measured joints carried along their velocity
over age + `lead_delay` (80 ms): ~0.4 rad past a 5 rad/s wrist, beyond the node's old resync (0.244 rad), so the
command was snapped back every ~65 ms with J6 on its range and J5/J7 at the speed cap: a 15 Hz sawtooth, the
"vibration". The node's resync now sits outside the bound (docs/wbc.md). The stepped solve is the best pose for this tick
under the explicit cost, a local minimum: when `FK(q_cmd) ⊕ λe` is reachable it lands there (a straight step); when it
is not (out of reach, an orientation the wrist cannot take, a joint on its range) it moves as close as the arm can, so
the hand slides along the boundary as the target moves. **Why (2026-12-05):** the version before mapped `λe` through
the exact pseudo-inverse and took the step only if the joints could make it within 0.1 % ("straight or stop"); in 6D
that is all-or-nothing, and it froze the hand at reach and orientation limits. With one scale a limit slows the hand
along its path; per-joint clipping (before 12-04) bent the path at joint limits (cos down to 0.18 at the 10th
percentile). Every term of λ lies along `e`; the part of the hand's motion across `e` enters through the next tick's
`e`.

**The metric** (`rot_weight`) is the same everywhere: the full solve's error, its damping `λ² = damping + |e_w|²` and
its convergence (`‖[Δp; w·Δθ]‖ ≤ residual_m`; `residual_rad` set: Anvil's two separate tests), the stepped solve, and
the step's `e`, λ and norms. The `anvil` preset sets `rot_weight` 1 and `residual_rad` 0.01: Anvil's own metric, so
its solve stays an exact replica (a test checks it bit for bit against the frozen pre-`rot_weight` solver). A saved
settings file from before carries `residual_rad` 0.01: the old split test until it is emptied on the page (or the
`defaults` preset).

**Kept:** `walk: "anvil"` (Anvil's walk) and the anvil preset, the velocity reference (the hand twist through J⁺,
faded by fingertip speed), `walk_acc_free`, `walk_acc_scale`, the lead bound. `diag.step[arm]`: `lambda`, `gap` (‖e‖,
m), the stepped solve's `iterations`, `converged`, `residual` (weighted, m, from `FK(q_cmd) ⊕ λe`) and `dq` (max |Δq|
of its step, rad, before the scale).

**Measured (Mac, 2026-12-05):** two arms tracking (`test_two_arms_solve_fast`'s path) 0.58 ms p50 a tick (0.49 before);
both arms out of reach 7.9 ms (7.4 before: the full solve's 50 + 50 iterations dominate). Near a straight elbow a few
cm of Cartesian step can ask 0.3–0.8 rad of the stepped solve (going out of reach); the uniform scale bounds the
command to the speed caps, so the hand's path is only first-order straight there (a trust region is the open
question).

**Trust region (`step_tube`, 1 mm; 2026-12-05):** the stepped solve's pose stays within `step_tube` of the straight
segment from the command's pose to the stepped pose (a tube, in the weighted metric: rotation through `rot_weight`,
every axis alike, roll included: 1 mm ≈ 0.28° at the OpenArm's fingertip length) and between its two ends. Each
damped least-squares step's predicted pose change is clamped into the tube (along the segment to [0, L], across it to
the radius) and the joints re-solved for the clamped change: directions that lead out are walled off, not searched.
A step the arm cannot take straight becomes the best move inside the tube (a gentle slide that adds up over ticks),
never a far local minimum (unconstrained, it landed up to 3 cm off in large swings). A final check halves the step
back toward the command if the linearisation left the pose outside (rare). A tube, not a box: no arbitrary basis for
the five directions across the segment.

**Joint ranges (`limit_mode`, smooth; 2026-12-05):** inside the optimisation, not as holds and clips. Each damped
least-squares step (the stepped solve and the full solve) solves `(JᵀJ + λ²I + diag μ) Δq = Jᵀe` with
`μ_j = limit_damping · x_j²`, `x_j` rising from 0 to 1 over the last `limit_margin` before joint j's range in the
direction the step moves it (two passes: the plain step names the direction). Motion toward a range eases off
continuously and the other joints take it over; a joint moving away pays nothing. The elbow's null-space pull is the
closest null-space motion in the metric `W = diag(1/(1 − x_j)²)` (it eases off a joint approaching its range too).
The uniform scale leaves the range out (a joint near it no longer freezes the whole step); a damper lets a step cover at
most half the room left (`LIMIT_GAIN`), then the range clip as the backstop; no restart from rest. **Why:** the
owner, after the tube: "the solution appears to be unstable when the robot is close to a joint limit". The binary
rules (a joint held when a step pushes it out, the pull's joint fixed, the scale's room term) switched on and off tick
to tick. The hand pushed at 5 cm/s toward J1's upper range from 0.12 rad away (`test_smooth_joint_ranges_no_chatter`):
hold, ~300 joint reversals in 3 s and 93 mrad/tick² peaks; smooth, none, 0.4 mrad/tick². `hold`: the binary rules,
Anvil's (the anvil preset). `diag.ik[arm]` and the stream are unchanged.

**State:** the controller keeps the last IK solution (the next solve's seed and the elbow's reference) and reads the
arm's state (measured joints and velocities) each tick; no cached command drives a decision. (The node framework integrates the command
`q_cmd`: the setpoint the MIT loop holds, as for the WBC; the base's rate limit starts from its last commanded twist;
the human-like elbow mode keeps its swivel filters.)
