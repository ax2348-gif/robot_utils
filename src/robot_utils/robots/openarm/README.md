# OpenArm v2 arms (vendored): Anvil's URDF and gripper, Enactic's J1 window

The arms of the `openarm_bimanual` robot profile (`../openarm_bimanual.yaml`): the OpenArm v2 7-DOF arm, left and
right, with Anvil's gripper, taken from **Anvil's own OpenArm v2 bimanual URDF**, in our conventions; J1 keeps
Enactic's window (the one deliberate change). The arm node also drives the real arms ("Running the real arm").

## Known problems

- **The 2026-12-05 tuning is EXPERIMENTAL** (tag `openarm-tuning-2026-12-05-experimental`): the best so far in use
  (no tactile buzz, almost no sticking: slow-move hand error p90 under 0.7 mm at the encoders), with loose limits to
  revisit. Risks: (1) the arm's acceleration caps are a TEMPORARY 10000 rad/s² (arm_type.yaml, f06f6cf), so the arm
  node does not limit acceleration; (2) ik_teleop's speed-up limit is off on every joint (`walk_acc_free` 1–7), so
  only the joint speed caps and the lead bound (lead_torque / kp) bound a commanded step; (3) the stiction boost sits
  at ~0.95 × the measured static friction, above Anvil's figure: a joint whose friction drops (warm, worn) can be
  driven by it alone (none seen in five scans), plus up to 0.3 × from the integral; (4) ik_teleop's full IK runs at
  most 10 iterations a tick (out of reach it is the tick's cost; not timed on the Pi); (5) the open review findings
  (docs/plans/ik_teleop_review_2026-12-05.md): the velocity feedforward ignores the limiter, step mode has no
  Cartesian speed cap, the target extrapolation reverses after a datagram gap; (6) all of it measured on the motor
  side (next item).
- **Joint state and gravity use the MOTOR-side position, not the output encoder** (open, 2026-12-05; not being
  fixed yet). The design is output-side proprioception: the arm node reads Damiao's output-shaft register 81 (`xout`)
  for `q` when `position_source: output` (the reBot's setting; motorbridge_2ec f6954e6 made the read cheap, rebot_ctl
  33f5768 / afd97f0 and the arm node 344d07c / 7148a16 wired it, gravity included). Both OpenArm hardware files set
  `position_source: feedback` (3d2e464, 2026-11-27, the day the arms arrived: "OpenArm's own driver uses it", register
  81 "not yet checked on these motors"); it was never tried. So `q == q_mot`: gravity compensation
  (`kin.gravity(r.q)`), the IK / track seed, FK, the joint stream's lead check and the state sent to the WBC /
  ik_teleop all see the motor encoder, gearbox backlash invisible. Every OpenArm tuning since (gains, the gravity
  `tau_scale` fit, the stiction boost and its integral term, the 2026-12-05 step scans) was measured on it.
  **Unknown:** whether these DM8009 / DM4340 / DM4310 joints are 2EC (dual encoder) variants (the gripper's
  DM-J4310-2EC is), whether their firmware answers register 81, whether `xout` is a real second encoder, and whether
  its zero matches. **Before switching:** a read-only probe (status refreshes and register 80 / 81 reads only, the
  arm's node stopped, the arm supported: it goes limp) comparing `xout` with the feedback position while each joint is
  moved by hand; a motor that does not answer 81 would fault every read (no silent fallback); a constant output/motor
  offset would become a standing hold error; then re-check the gravity fit and the stiction settings.

## Running the real arm

The arm node drives a real OpenArm through rebot_ctl's RebotArm from the arm's hardware file (`hw/`, named by the
profile's arm entry, `hw:`):

```
python -m robot_utils.nodes.arm --name arm_left --robot openarm_bimanual      # or ROBOT_UTILS_ROBOT=openarm_bimanual
```

- **Bus:** SocketCAN, classic CAN 1 Mbit/s: the left arm `can_arm_l`, the right arm `can_arm_r` (each a CANable2,
  gs_usb, on the Pi). `tools/can_setup/can_setup.py` names each adapter by its USB serial and brings it up whenever it
  appears (once per adapter: `sudo python3 tools/can_setup/can_setup.py --assign arm_l`, then replug). `--channel`
  overrides (e.g. `can0` before that setup).
- **Motors** (Damiao, standard OpenArm numbering): ESC_ID 0x01-0x08, feedback 0x11-0x18; J1-J2 `8009`, J3-J4 `4340`,
  J5-J7 `4310`, motor 8 the gripper `4310` (motorbridge's model strings; `4340P` maps the same, `4310P` has VMAX 50).
- **On connect** (no enable): every CAN watchdog at 100 ms (register 9 = 2000), every motor's PMAX / VMAX / TMAX
  equal to its model's (`verify_mapping`: a wrong model string scales every frame), every joint within its URDF
  limits. The first enable closes the gripper to check its zero (rebot_ctl: 0.5 s of a velocity drive, ~0.6 N m stall).
- **Positions:** the feedback frames (`position_source: feedback`, the default here: OpenArm's own driver uses
  them); `output` (xout, register 81, as on the reBot) is selectable in the file once the motors are known to answer
  it. Reads are synchronous on SocketCAN (docs/arm.md "Transport and position source").
- **Limits:** the per-arm URDF's (J1 Enactic's window, J6 Anvil's per side); torques `arm_type.yaml` `torque_max`,
  never above the models' (DM8009 40 N m, DM4340 27, DM4310 7).
- **Gravity:** the per-arm URDF, gravity -z in base_link (the torso mount); `tau_scale` per joint (the hardware
  file). **In force (2026-12-04, the owner): Anvil's legacy `[0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8]`** on both arms. The
  measured alternative (kept in the files' comments for a trial), 2026-12-03 from the 12-02 recordings (~4.8 h, soft profile, then 0.85 everywhere): left
  `[0.90, 0.90, 0.91, 0.94, 0.86, 0.80, 0.80]`, right `[0.92, 0.90, 0.94, 0.94, 0.80, 0.86, 0.80]`. Method: still
  periods while servoing (234 / 188 runs, ~100 poses per arm), residual `kp e + kd (qd_ff - v) + tau_s` fitted as
  `(s - 0.85) g(q) + b · approach sign` (b absorbs friction: single poses sit inside ±friction 40-95% of the time);
  Anvil's legacy `[0.9, 0.9, 0.8, 1.0, 0.8, 0.8, 0.8]` kept wherever the run-bootstrap 95% interval includes it.
  Where the data moved it: J3 0.91 / 0.94 (Anvil 0.8), J4 0.94 (Anvil 1.0; both arms [0.90, 0.97]), right J1 0.92,
  left J5 0.86, right J6 0.86. **Right J2** is a near-constant +0.45 N m residual at every |g| (0.9-3.4 N m), not a
  scale (likely the 12-02 J2 sag): kept at 0.9; its cause is open. The 0.85 of 2026-11-28 was the owner's estimate.
- **Stiction boost and integral term** (EXPERIMENTAL, 2026-12-05; docs/arm.md): each hardware file's `stiction:`.
  Boost ≈ 0.95 × each joint's measured breakaway friction (step scans; 1.2–2 × Anvil's identified figure), full at
  1 mm of fingertip error per joint (wrist 3 mrad), cut between 0.03 and 0.1 rad/s of joint speed (20 ms filter);
  integral up to 0.3 × static friction in 0.1 s, drained as the error falls, dropped on motion. The soft kp alone left
  the hand ~6 mm short of fine moves (2026-12-02); 0.8 × Anvil's figure still left joints stalled on 16–66 % of 0.5 mm
  steps.

Gains (the hardware file; the sim keeps `arm_type.yaml`'s): two profiles, `soft` (production, the default on hardware,
2026-12-01) and `safe` (the file's own gains, the fallback: `--profile safe` or the arm page). `soft` is the file's
`profiles:` block, per-joint overrides of `safe` (robots/arm_types.py `hw_config`). kd: Anvil's (anvil-loader); the
reBot-mapped kd 8 / 2 chattered (8 is beyond the MIT kd range 0..5).

| joints | motor | soft kp / kd | safe kp / kd |
|---|---|---|---|
| J1-J3 | DM8009, DM4340 | 50 / 5.0, 5.0, 4.0 (EXPERIMENTAL, 2026-12-05; was 40 / 3.0) | 12 (the reBot safe's) / 2.75, 2.5, 0.7 (Anvil's homing) |
| J4 | DM4340 | 40 / 3.0 (Anvil's teleop kd) | 12 / 0.4 (Anvil's homing) |
| J5-J7 | DM4310 | 18 / 1.2, 1.1, 0.9 (EXPERIMENTAL, 2026-12-05; was as safe) | 18 (the reBot safe's) / 0.7, 0.6, 0.5 (Anvil's homing) |
| gripper | DM4310 | 4.78 (the sim's) / 0.04 (Anvil's teleop) | 2.39 / 0.1 (Anvil's homing) |

**Before the first enable:**

1. **Joint directions**, motors disabled (power on, nothing enabled): `python -m robot_utils.robots.openarm.watch_joints
   --arm left` prints each joint live (read only: status refreshes only, never enable / mode / write / store / zero).
   Move each joint by hand and check its sign against the printed `+ =` direction (the URDF's); every joint reads
   within ±3° of 0 hanging straight down. A wrong sign means the motor turns against the URDF (a per-joint sign map in the driver: not built): stop.
2. **Gripper**, the same readout: closed reads 0, open by hand negative (fully open -2.783 rad measured). Calipers:
   the gap against the printed mm (35.0 mm per rad, the Anvil law; not yet caliper-checked).
3. **Safe gains** (the default; `--profile soft` is refused), the arm hanging, clear of people, one hand on the
   power. Enable, check it holds against gravity (`tau_scale` per joint, measured 2026-12-03), then small moves.

**Zeroing a gripper** (the gripper only; not `rebot_zero`, which zeroes every joint at its current pose). The gripper
motor's encoder is single-turn and the open position (-2.78 rad) sits near -π, so after a power cycle a reading can
come up 2π off and the first enable's gripper check fails (retry once first: the check itself retries). One arm at a
time, on the robot, with **that arm's node stopped** (the tool needs the bus; refused while the node's socket answers;
the arm sinks in damping meanwhile):

    python -m robot_utils.robots.openarm.zero_gripper --arm left            # drive closed, show the reading
    python -m robot_utils.robots.openarm.zero_gripper --arm left --zero     # then write that position as zero

It runs rebot_ctl's `rebot_zero_gripper` (`rebot_ctl/README.md`) on the arm's generated hardware config (rebot_ctl
cannot read the raw file's `robot_utils:` URDF path): the gripper motor only, an MIT velocity loop closing against
the stop for 0.5 s (kp 0; the DM4310 clips the 36 rad/s target to its 30 rad/s VMAX, so the stall push is ~0.6 N m,
not the 0.72 it prints), then with `--zero` disabled and its position written as zero (closed, backlash taken up;
it should then read ~0). The arm motors stay disabled; it ends by disabling every motor of that arm. Afterwards
restart the arm node (its first enable re-checks the gripper) and put the arm back as the work needs.

## Source and licence

- **Anvil's package** (`anvil/`): `openarm_v2_bimanual.urdf` (2774 lines, 34 links, 33 joints; SHA-256
  `8caacc3b8cde929a2ba041b0b20ca587f09b038d16a7943f1db888b46f8e80f7`), unchanged, and the 224 meshes its arms and
  gripper use (OBJ visuals, STL collisions), at their original relative paths. The torso's meshes (`body_link0_*`) are
  not vendored. Obtained by the owner on 2026-11-25 (`~/Downloads/openarm_v2_bimanual/`). **No licence file was
  included**: the terms are unknown. Keep it out of every collaborator release (the `collab` branches).
- Earlier vendoring, now unused by the URDFs: Enactic's `openarm_description` (commit
  `c710e19a4789ff04bae6ae9a04b1aa39130b649f`, Apache License 2.0, `LICENSE`), its collision meshes in
  `meshes/collision/` (kept: the comparison below measures them).

## What is here

| File | What |
|---|---|
| `urdf/openarm_v2_left_arm.urdf`, `urdf/openarm_v2_right_arm.urdf` | one arm each, generated by `build_urdf.py` |
| `anvil/` | Anvil's URDF and meshes, unchanged |
| `build_urdf.py` | the generator: `python -m robot_utils.robots.openarm.build_urdf` (no arguments) |
| `arm_type.yaml` | what the arm node, the sim and the WBC need of this arm type (`../arm_types.py`) |
| `meshes/collision/*.stl`, `LICENSE` | Enactic's earlier meshes and licence (unused) |
| `hw/openarm_v2_left.yaml`, `hw/openarm_v2_right.yaml` | the real arms' hardware files (rebot_ctl's format) |
| `watch_joints.py` | read-only live joint readout (motors untouched) |

## What was changed (relative to Anvil's URDF)

- **One arm per file**, prefixes stripped (`right_joint_3` -> `joint3`, `right_link3` -> `link3`); the J6 linkage
  keeps its names (`link6_crank`, `link6_bar`, joints `link6_crank_joint`, `link6_bar_joint`).
- **`link0` is `base_link`**, its axes turned to the body's (x forward, z up): Anvil's torso mount rotates link0 by
  (-+pi/2, 0, 0) (its 1.5708); that rotation is folded into base_link's geometry and joint1's origin, so link1..link7
  keep Anvil's frames and our profile mounts base_link with rpy 0. Anvil's link0 has no visual (its torso covers it): its
  collision mesh is drawn.
- **Joint origins slid onto the joint centres** (`AXIS_SNAP`): Anvil offsets joint2's origin 30.1 mm and joint4's
  31.5 mm along their own axes (differently on the two arms). They are slid back so joint2's origin is the shoulder
  centre, joint4's the elbow (the WBC's human-like model uses the joint origins); the child links' geometry, inertials
  and the next joint move back by the same amount: physically Anvil's model.
- At q = 0 every joint origin and axis coincides with Enactic's (our previous URDFs; FK, 1e-9 m;
  `test_urdfs_are_anvils_in_our_conventions`): **the same q is the same arm pose** as before. Our previous left arm had
  the right arm's base_link and link1 meshes unmirrored (the old generator dropped upstream's mirroring): its shoulder
  was drawn, and collided, on the body side. Anvil's model fixes that.
- **The gripper** onto our convention (`hand_frames`): Anvil's hand (fixed on link7) is `end_link`'s geometry and
  inertia. end_link sits at the fingertips (the fine tips' far end, 0.1025 m along the hand's z: their farthest
  vertices are at 0.1027 / 0.1023 m), midway between the jaws, on the hand's centre plane (where Anvil's `hand_tcp`
  lies); x out of the fingertips, **y = -hand y**, z = hand x, so end_link has the orientation our previous end_link had
  at every q (1e-5 rad; Anvil's 1.5708 roundings), the jaws along y, the wrist camera on +z. It is 7 mm nearer the wrist
  than before (joint-7 axis to fingertips 0.2026 m, was 0.2096). `finger_left` is Anvil's actuated `finger_joint1`
  (its "right_finger", moving along end_link +y), `finger_right` its mimic (-1); each finger link's frame is end_link's at
  q = 0 (the jaw boxes and the arm node's finger frames assume it). Travel, effort and velocity as Anvil's.
- Kept as Anvil's: joint axes, limits (but J1), efforts (40, 40, 27, 27, 7, 7, 7 N m), velocities (10.47, 3.77,
  12.57 rad/s), inertials, visual meshes and their materials (several OBJs per link, one per material: the colours come
  through MuJoCo's URDF import into the rigid scene), the J6 crank / bar as mimic joints of joint6 (multipliers +1 / -1;
  MuJoCo makes them joint equalities, so they move with J6 in the sim; pinocchio models them as two more joints after
  the fingers, at 0.1 g each).
- **Collisions** (below): Anvil's convex decompositions for base_link..link7 and the linkage; the gripper as its type's
  boxes (`../grippers.py` `anvil`, bounded from Anvil's visual meshes).

### J1: Enactic's window, not Anvil's (the one deliberate change)

Anvil's J1 is +-140 deg (+-2.4435); ours is Enactic's, **right -80..+200 deg (-1.3963..3.4907), left -200..+80
(-3.4907..1.3963)**: 200 deg of forward flexion on both arms. The owner's choice, 2026-11-25: the window is a mounting
choice, not a joint property (both span 280 deg, centred 60 deg apart; re-clocking the J1 housing or another mounting
plate shifts it), and Enactic's keeps the overhead forward reach (200 vs 140 deg forward), which matters more for human
teleop than Anvil's 60 deg more backward (140 vs 80). Mapped **physically**: Anvil's joint1 axis is its link0 +z on
both arms, which the mount turns into the body's +y (left) and -y (right), exactly Enactic's axes, and both zero poses
hang the arm straight down; so the same numbers are the same arm poses. `test_j1_window_is_enactics_mapped_physically_by_fk`
swings the hanging arm to each edge: 200 deg forward (over the top) and 80 deg back, on both arms. The generated URDFs
carry the note at joint1.

### J6: Anvil's numbers; our earlier sign inference was wrong

Anvil's URDF: **left -45..+70 deg, right -70..+45**. Our previous README inferred the reverse (right -45..+70, left
-70..+45) from a human analogy: a hanging hand with the palm facing the body, ulnar deviation tilting the fingertips
backward. By FK, Anvil's 70 deg side tilts the fingertips **forward** at the zero pose on both arms, toward the wrist
camera's side (end_link +z), and up with the forearm forward (`test_j6_wider_side_tilts_the_fingertips_toward_the_wrist_camera`).
A symmetric two-jaw gripper has no thumb, so "ulnar" is not defined by the hardware; Anvil's URDF is authoritative.

The profile's nominal posture was re-solved for this range (`../openarm_bimanual.yaml`): the previous one left the
wrist at 9 % of its range.

### The gripper (`../grippers.py` `anvil`)

- Stroke: **0..0.05 m per finger, 100 mm of gap** (Anvil's URDF); Anvil's docs say 0-110 mm (perhaps the standard
  fingers': the URDF carries the fine tips). The fine tips meet at q = 0 (their pads overlap 1 mm at the very tip and are
  3 mm apart at the root). The motor law keeps Anvil's documented 0 .. -2.858 rad, so 35.0 mm of gap per motor rad (an
  equivalent pinion of 17.5 mm; 19.25 mm with 110 mm); the MIT gains scale with it.
- Masses and inertias: the hand 0.7 kg (with the wrist camera), each finger 0.036 kg, the URDF's tensors.
- The TCP: the wrist centre, 0.2026 m behind the fingertips, where J5, J6 and J7 meet (a spherical wrist). The Quest
  side tracks the operator's wrist (a per-operator offset from the controller's grip pose), so an operator's wrist
  rotation moves only the robot's wrist joints (2026-11-28; before: -0.15, and Anvil's `hand_tcp`, 22.5 mm behind the
  fingertips).
- Force: Anvil's 150 N rated / 350 N max (docs, both fingers) as before: the arm node's squeeze 75 N per jaw by default,
  175 N at most. The URDF's finger effort (10 N) and velocity (1 m/s) are placeholders; nothing in our stack limits by
  them (the sim lifts the URDF's finger effort).
- The wrist camera: Anvil's `wrist_cam` frame, in end_link (-0.0935, -0.001, 0.074) m, looking out along end_link x
  tilted 47 deg down onto the jaws (the profile's `wrist_camera` mount).

### Anvil data to check (kept as Anvil's)

- `link7`'s centre of mass is 73 / 81 mm (left / right) behind its frame, toward link5, outside link7's own geometry
  (its meshes span -18..+95 mm): likely expressed in another frame. 0.24 kg x 8 cm is ~0.19 N m at the wrist; the sim
  and the arm node use the same URDF, so they agree with each other.
- The hand's centre of mass is 10 mm ahead of its housing (between the fingers), its inertia very anisotropic
  (iyy 1.8e-5 vs 2.5e-4 kg m^2).
- The left and right links' inertials differ slightly (e.g. link3 1.111 / 1.128 kg).

## Collisions: measured

MuJoCo collides each mesh geom as its convex hull. Our previous model had one upstream mesh per link (Enactic's);
Anvil's are convex decompositions (`*_symp_cNN.stl`: 11-12 pieces on link2, link4, link5, 5 on link3, 4 on link7, one
on base_link, link1, link6). The robot never collides with itself in the sim (`world.py`: contype 2 / conaffinity 1),
so no adjacent-link exclusions are needed: only robot-world contact matters.

- **Fidelity** (right arm, Monte Carlo in each link's frame): the single hull's volume outside Anvil's pieces is 54 %
  on link2 (the L-shaped shoulder bracket), 42 % on link4 (the elbow), 27 % on link5, 13 % on link3, 1-2 % on
  base_link, link1, link6; it reaches 38 / 35 / 34 / 27 mm beyond them (p95 28 / 27 / 27 / 21 mm). Anvil's pieces
  stick out of the old hulls by 1-8 % of their volume. At the 0.70 m table this did not limit the workspace: over
  sampled poses with the fingertips 0-5 cm above it, the arm links' lowest point is the same with either set (with the
  tool within 45 deg of down neither touches; within 100 deg, 6.0 % vs 6.1 % of poses dip into the table). The
  overreach matters for side contact (doors, handles, a held object against the forearm).
- **Cost** (the dynamic OpenArm config, tabletop, both arms holding their posture, in process, 1 ms steps): no arm
  contact, 152-154 us per step with the old hulls (30 arm collision geoms) vs 157-161 us with Anvil's (160 geoms);
  mj_collision 15-17 us both. Both hands buried in a fixed slab (the worst case): 808-887 us old, **1397 us with
  Anvil's hand decomposition** (24 pieces), 989-1037 us with Anvil's arm pieces and the hand as 4 boxes.
- **Grasping** (`tests/openarm_grasp_run.py`: 30-95 mm boxes, lift, shake): the jaw boxes hold (slip <= 0.39 mm,
  lifted 85 mm, gap within 0.7 mm of the width); Anvil's 24 + 24 finger pieces with the same contact parameters hold the
  same (slip <= 0.40 mm) and close 1.3 mm wider (the fine tips' real lean). No gain for 48 more geoms per hand: the jaw
  boxes stay (`world.py` `_jaws` replaces the fingers' collision geometry in every variant).
- **Decision**: Anvil's decompositions for base_link..link7 and the J6 linkage (up to 38 mm less overreach, +3-5 % step
  time without contact); the gripper as its type's boxes in the URDF (hand: housing, guide, camera arm, camera; fingers:
  the jaw boxes), the same boxes the sim's grasp contact and the block views use. Four of Anvil's 28 hand pieces
  (`hand_collision_c00..c03`) are a 168 mm wide rail that matches no visual mesh (the hand is 108 mm wide): another
  reason not to use them as they are.

## The headset (scene3d)

The headset draws the robot's visual meshes from the sim's rigid scene (`nodes/sim/rigid.py`), clustered at `cell`
(default 2 mm). Both arms with grippers: **140.6 k triangles / 136.9 k outline edges** raw (OBJ, per-material colours
from MuJoCo), **83.1 k / 56.1 k at the default 2 mm** (60.6 k / 44.9 k at 3 mm, 36.2 k / 28.9 k at 5 mm), against the
measured budget of ~400 k triangles / ~350 k edges for the whole scene (docs/scene3d.md): under a quarter at 2 mm, under
half raw. No decimated copies: the cell is the level-of-detail path (the previous arms: 12.6 k triangles).

## The arm type (`arm_type.yaml`)

- MIT gains: OpenArm's own (Enactic's `control_gains.yaml`).
- Torque limits: the joint efforts above, the peak torques of the Damiao motors they match (DM8009 joints 1-2, DM4340
  3-4, DM4310 5-7; inferred from the efforts).
- The arm node's speed / acceleration caps: our policy (2 rad/s on joints 1-4, 6 rad/s on 5-7), below Anvil's
  velocity limits.
- Jam bands, the sim's per-joint friction / armature (in the robot profile): ESTIMATES.
- `geometry`: the shoulder / elbow / wrist points (joint origins 2 / 4 / 6) and the upper-arm / forearm capsules of the
  WBC's human-like posture and arm-proximity term (`nodes/wbc/humanlike.py`); the radii (0.05 / 0.045 m) still bound
  Anvil's links (90 % of their visual vertices within 0.043 / 0.042 m of the segments).

## Not used: Anvil's torso

Anvil's `body_link0` (13.9 kg, 10 visual OBJs, 14 collision pieces, chest and waist camera frames) mounts the arms at
0.698 m; we keep our human-scale mount (1.074 m) on the swerve base and its procedural column and shoulder block.
