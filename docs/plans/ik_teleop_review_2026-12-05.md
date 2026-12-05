# ik_teleop review, 2026-12-05

Reviews `6a269b2^..b72642f` (feat/openarm-hw; ~40 commits): `nodes/ik_teleop/`, the WBC's controller hook and
`_resync_at`, quest_teleop's native twist / slope fix / controller selector, the OpenArm config, their tests and docs.
Read-only review: nothing here is applied yet.

**Evidence.** `tests/test_ik_teleop_control.py`, `test_ik_teleop_node.py`, `test_quest_native_velocity.py`,
`test_wbc_node.py`: 111 pass. "Measured" = two probe scripts driving the tests' `Rig` (two OpenArm arms) on a Mac
(M5, load ~2.7). Nothing was run on the Pi or the robot. `control.py` = `src/robot_utils/nodes/ik_teleop/control.py`;
line numbers at b72642f.

Severity: **bug** (wrong now), **risk** (wrong in a plausible scenario), **cleanup**, **question**.

## Findings, ranked

### 1. Risk (real-time): the tick's cost when a target is out of reach

- **Where:** `control.py:756` (the full `solve_ik` every tick, up to `max_iterations` 50 per arm; hold mode restarts
  from rest: 100), `control.py:395-425`.
- **Measured (Mac), both arms:**

  | settings | tracking p50 | out of reach p50 / p99 | IK iterations a tick |
  |---|---|---|---|
  | defaults (smooth) | 1.22 ms | 6.5 / 6.9 ms | 100 |
  | humanlike elbow | 1.37 ms | 7.0 / 8.2 ms | 100 |
  | anvil preset | 0.42 ms | 10.8 / 12.8 ms | 200 |

  `test_two_arms_solve_fast`'s path: 1.22 ms p50, 3.0 ms p99; faster hands (0.16 m/s circles): 2.3 ms p50, 3.0 p99.
- **Scenario:** the operator reaches past the workspace with both hands. On the Pi (several times slower on this
  kind of code; not measured) every tick plausibly exceeds 10 ms. `late_tick` 0.1 s does not disarm, but the loop rate
  drops and the arm stream's stale watchdog is 30 ms (`nodes/arm/config.py:259`).
- **Fix:** budget the warm-seeded solve per tick (5-8 iterations; they add up over ticks since the seed is the last
  solution), or stop when the residual stops improving (out of reach detected). Measure on the Pi.
- **Test:** `test_two_arms_solve_fast` asserts p99 < 10 ms on the development machine: no guard for the Pi, and no
  out-of-reach case.

### 2. Risk (contact force): the velocity feedforward ignores the limiter

- **Where:** `control.py:876-887`: `qd = k J⁺ twist`, whatever the uniform scale, the lead bound or the range did to
  the position step.
- **Measured:** arm blocked (measured joints frozen), target moving down at 0.3 m/s. After 20 ticks: scale 0, the
  command frozen at the lead bound (J4 dev −0.200 rad = lead), and the feedforward still −1.62 rad/s on J4, +1.38 on
  J6, −0.23 on J1, for as long as the hand moves.
- **Scenario:** the servo adds kd × qd on top of the `lead_torque` budget the lead bound exists to enforce (kd ~3 on
  J1-J4: ~5 Nm over a 12 Nm budget). Same at a joint range and out of reach. The WBC's q' is its step / dt, so it
  stops with the step.
- **Fix:** scale `qd` by the hand step's scale; zero the joints the lead or range backstop clipped.

### 3. Risk + bug (diag): one lead-saturated joint freezes the whole hand, unreported

- **Where:** `control.py:683-685` (the lead window inside `_uniform_scale`: a joint at its bound with any step
  component into it, > 1e-15 rad, gives lim 0, so s = 0 for every joint); `control.py:850-857` (`limited = "lead"`
  and `diag["lead_binding"]` only when the backstop clip changes `dq`).
- **Measured:** pressed into a blockage, then the target moved 30 cm sideways in 1 s: the commanded hand moved
  0.2 mm (only the elbow pull moved joints). `limited_by` `none` (then `reach`), `lead_binding` unset.
- **Scenario:** the hand cannot slide along a surface while pressing on it: the stepped pose always has a component
  into the surface. And the stream, `limited_by` and the node's `lead_binds` say nothing is limiting.
- **Fix (diag, a bug):** report lead when the lead window is the binding term of `_uniform_scale`.
- **Fix (behaviour, a design question):** hold the saturated joint inside the stepped solve (as hold mode holds a
  joint on its range, or as a cost) so the others keep moving, instead of one scale to zero.

### 4. Risk: `_extrapolated` rewinds the target after a datagram gap

- **Where:** `control.py:617-628`: offset = `tg.v` (already faded by the buffer's `ff_scale`) × min(age, 0.1).
- **Measured (1 m/s hand, ff_timeout 0.1):**

  | age (s) | 0.02 | 0.05 | 0.10 | 0.12 | 0.15 | 0.19 | 0.20 |
  |---|---|---|---|---|---|---|---|
  | offset (m) | 0.020 | 0.050 | 0.100 | 0.080 | 0.050 | 0.010 | 0 |

- **Scenario:** a Wi-Fi gap of 100-250 ms (before `hold_timeout` 0.25 s): the target runs 10 cm ahead, then comes
  back at −1 m/s while the twist still says forward. Also an operator who stops during a gap: up to v × 0.1 s of
  overshoot.
- **Fix:** cap the extrapolation at 2-3 datagram periods (30-40 ms); make the offset monotone (integrate the faded
  twist, hold the peak) so the pose never moves backwards.

### 5. Risk: `walk: step` has no Cartesian speed cap

- **Where:** `tcp_max_mps` is used only in the anvil walk (`control.py:779-781`); the step limiter
  (`control.py:792-809`) has none. docs/ik_teleop.md calls it "the walk's TCP speed cap".
- **Scenario:** a target jump (a tracking glitch that passes quest_teleop's guards) of 30 cm: the decay alone asks
  gap × 6.9 /s ≈ 2 m/s at once, bounded only by the joint speed caps (5 rad/s at the shoulder). With the temporary
  10000 rad/s² cap the speed-up limit and the arm node's limiter do not slow it.
- **Fix:** clamp `step_norm` (λ‖e‖) to `tcp_max_mps · dt` at `control.py:805`.

### 6. Risk: the elbow's null-space pull has no speed cap of its own

- **Where:** `control.py:813-848`: `c (q_sol − q_cmd)` projected, taken "in the headroom left" (the joint speed caps).
- **Measured:** hand still, the solution displaced to another null-space configuration (+0.6, +0.5, −0.8, 0, +0.5
  rad): the elbow swings at 3.50 rad/s peak (J3/J4's cap), hand error 0.2 mm.
- **Scenario:** `self.sol` is hidden state seeded from itself; the command follows by tube steps. After an
  out-of-reach episode (smooth mode: no restart from rest; up to π/4 a joint per iteration × 50) the two can differ
  by a lot; when the target returns the elbow sweeps at the speed cap with the hand still. The wrist is always
  exempt from the speed-up limit; with the temporary cap so is everything.
- **Fix:** a null-space speed cap (the WBC has `null_posture_speed`); optionally reseed `sol` from `q_cmd` when it
  is far.

### 7. Risk (WBC consistency): `_resync_at` changes the WBC too

- **Where:** `src/robot_utils/nodes/wbc/node.py:1412-1423`; docs/wbc.md "so it never fires while the bound holds".
- **a.** True for ik_teleop's bound (latest reading). The WBC's window (`controller._lead_bounds`, intentionally
  unchanged) is around the reading carried along `qd × (age + lead_delay 0.08 s)`: its commands may legitimately be
  beyond the resync point (and beyond the arm's gate) at speed.
- **b.** The resync now depends on `lead_torque / kp`. For the reBot, by docs/wbc.md's numbers (lead ≈ 0.083, 0.083,
  0.0625, 0.083 ×3 rad; gate 0.349): 0.244 → ≈ 0.216 (J3 0.206) rad: tighter, and tighter still whenever
  `lead_torque` is lowered. Not measured on a reBot rig.
- **c.** `lead()` is capped at `max_lead`, not below it. With the default-profile wrist kp 10 (the test Rig:
  lead = 0.349 rad on J5-J7) bound = resync = gate: no layering. On the robot's soft gains (0.30 / 0.25 rad) it holds.
- **d.** Thin margins: wrist 0.25 / 0.30 / 0.349 rad against up to 0.08 rad of travel a tick at the 8 rad/s cap;
  J1-J4 0.30 / 0.3245 / 0.349 against 0.05. A fast reversal can cross both within a tick.
- **Fix:** cap the lead below the gate (~0.8 ×); derive the resync from the controller's own window (a controller
  hook), or keep `min(resync, 0.7 max_lead)` for the QP; correct the doc's claim.
- **Test:** `test_resync_sits_outside_the_lead_bound_and_inside_the_arms_gate` checks the formula, not that the QP's
  commands stay inside it.

### 8. Bug (minor): wrong-typed settings answer 500, not 422

- **Where:** `IkSettings.check` / `updated`, `control.py:130-203`; the server maps only `ValueError`
  (`nodes/wbc/server.py:105`).
- **Measured:** `{"floor": "abc"}`, `{"vel_ff": "x"}`, `{"max_iterations": null}`, `{"gap_half_life": null}`,
  `{"walk_acc_free": 5}` raise `TypeError`. `{"vel_ff": true}` is accepted. (`load_settings` catches `TypeError`:
  a bad file is handled.)
- **Fix:** coerce each number with `float()` inside try/except → `ValueError`; refuse bools.

### 9. Docs vs code

- docs/ik_teleop.md:42: "`elbow_mode` **humanlike** (default)"; the code and line 111: anvil.
- docs/ik_teleop.md:179-183: 0.58 ms tracking, 7.9 ms out of reach: from before the tube and the smooth cost (now
  1.2 ms; 6.5 ms smooth, 10.8 ms anvil preset).
- docs/ik_teleop.md, the settings list: `tcp_max_mps` does not say it is the anvil walk's only (finding 5).
- `control.py` module docstring, step 3 ("a joint on its limit held", "one uniform scale (speed caps, speed-ups,
  range)") and step 4, line 39 ("the WBC's window around the measured joints"): superseded.
- `control.py:784-791` (the `_arm` comment: "a joint on its range held inside it", "range" in the scale): superseded.
- `_lead_window` docstring: "(lo, hi)"; it returns (lo, hi, diag).
- `nodes/wbc/node.py:1012` comment: "well inside the arm's lead bound": now outside the controller's.

### 10. Tests

- Sound: the limiter's maths (half-life, never crossing, straight capped steps, catching up), the tube (geometric),
  the chatter test, the anvil preset bit for bit, the feedforward fade, the contract tests against both nodes, the
  selector.
- Gaps: `Rig` tracks perfectly except in one test (`lag`), so the lead bound is exercised once. No test of a blocked
  arm (findings 2, 3), a datagram gap (4), a target jump (5), `q_meas` None / NaN, a varying `snap.dt` (always None
  in `Rig`), out-of-reach timing (1).
- Tautologies: `test_step_limiter_never_crosses_the_target`'s λ ∈ [−1, 1] assert (it is the clip; the `worst`
  assert is the real one); `test_arm_gravity_scale.py` / `test_openarm_hw.py` repeat the YAML's vectors.

### 11. Cleanup

- `control.py:336` `free[:] = True` (no effect); `control.py:816-819` `free[:] = False` to skip hold mode's loop:
  leftovers of the hold design; split the two modes.
- `LIMIT_GAIN` damper (`control.py:860-862`): per tick (dt-dependent) and per joint: it bends the hand's path near a
  range, as the per-joint clip did. Acceptable as a backstop; say so in the doc.
- `posture_gain` uses `cfg.dt`, not the tick's measured dt.
- The pull's bisection (`control.py:839-847`): up to 14 `_uniform_scale` calls, each rebuilding the lead window and
  limits. Cheap on the Mac (rarely entered in the probe); hoist the per-joint limits for the Pi.
- `set_controller` (`nodes/quest_teleop/node.py`): the `_switching` check and `_switch` are not atomic; `step_lock`
  and the re-check in `_control_switch` make a double switch harmless.
- No reading (`q_meas` None / non-finite): `_lead_window` returns None and the lead bound is silently off for that
  tick; worth a diag flag.
- `IkController.configure` clears `sol`, not `_vp` (only while disabled: harmless).
- A persisted settings file with an unknown key is refused whole (`load_error`, the defaults). No key was removed in
  this range (27 keys, all additive), so files load; a future removal needs a tolerant load.

### 12. Question: base twist source

`_hand_twist` (`control.py:630-641`) subtracts the base's motion from `snap.base_prev`, the last commanded twist.
If the estimator's measured twist is available it fits the owner's rule (no cached command where measured state
exists) better; the commanded one leads the real base during acceleration.

### 13. The temporary acceleration cap (f06f6cf; known, kept)

`joint_acc` 10000 rad/s² disables: ik_teleop's speed-up limit, the WBC's braking term in `_lead_bounds` (`toward`),
the QP's acceleration box, and the arm node's own slew. While it stays, findings 4-6 are bounded by the speed caps
alone, and a resync snap or target jump reaches the motors unsmoothed.

### 14. Gravity scales (c12dbe6; the owner's choice)

Anvil's vector (0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8) in place of the measured fit: J4 +6 % over the fit (it floats
slightly), J3 −11 to −14 % under. The measured vectors are kept in the files' comments.

## Sound

- **The λ law:** `e_next = (1 − c) e + v⊥ dt` exactly: the gap decays, the hand's motion along it is followed;
  negative λ is velocity following, not a sign error; the clip bounds injected noise by the gap.
- **The hand twist:** the base's rigid-body motion at the hand subtracted with the right signs; the velocity
  reference from the twist, never from position steps.
- **The weighted metric:** one `rot_weight` in the solve's error, damping and convergence, the stepped solve, the
  tube and λ; |tcp| is a sensible default. (The feedforward's J⁺ is unweighted: harmless.)
- **The tube:** clamp, re-solve, then the halving backoff; the test checks it geometrically.
- **The smooth limit cost:** direction-aware, continuous through dq = 0 (the cost multiplies the step); the pull's
  weighting is a proper constrained minimum; the bisection is valid (per joint the feasible k is an interval
  containing 0).
- **The lead bound on the latest reading:** the right diagnosis of the 15 Hz sawtooth; continuous as the bound is
  approached.
- **The controller hook:** two generic hooks, nothing IK-specific in `nodes/wbc`; settings only by page / API, only
  while disabled, written atomically.
- **quest_teleop:** the slope's summed spatial increments (the spatial angular velocity at any orientation); the
  native twist through Q, analytic, with the per-frame fallback and the glitch limits; the selector re-checks the
  armed state under the lock and reopens the old controller when the switch fails; `WbcStream.retarget`'s
  generation counter.
- **Failures:** a controller exception is a fault and a hold, not a crash; non-finite targets are refused.

## Probe scripts

Not in the repo (session scratch, may be gone):
`/private/tmp/claude-501/-Users-aves-Documents-code-robot-utils/04abf4d1-0ecc-4e2b-aeac-fbc75bc0a075/scratchpad/review/probe.py`
(validation types, the extrapolation table, the blocked arm, timing + profile) and `probe2.py` beside it (out of reach
per settings, the sideways move while blocked, the displaced solution). Both build `Rig` from
`tests/test_ik_teleop_control.py`; the blocked arm is `Rig(m, lag=(1e9, 0.0))`.
