# robot_utils

One place to set up the robot's software: the motor-control repos as submodules, installed
together into a single Python environment alongside [LeRobot](https://github.com/huggingface/lerobot).

```bash
sudo apt install python3.12-venv  # once, on Ubuntu (the robot ships Python 3.12 without venv support)
git clone --recursive https://github.com/ax2348-gif/robot_utils.git
cd robot_utils
./install.sh                     # creates .venv; see ./install.sh --help
source .venv/bin/activate
```

For the [workstation proxy, LiDAR mapping, navigation and recording](docs/client.md), use `./client` on the workstation. Use `./install.sh --no-service` when setting up that host.

| Submodule | Tracks | Python package | What it is |
|---|---|---|---|
| `rev_ctl` | `main` | `sparkcan` (+ `sparkcan_py`) | REV SPARK Flex/MAX over CAN; swerve base |
| `rebot_ctl` | `robot_utils` | `reBotArm_control_py` | reBot arm kinematics, dynamics and control |
| `motorbridge_2ec` | `feat/nonblocking-register-read` | `motorbridge` | Rust motor ABI + Python SDK (Damiao/Robstride); fork with fast non-blocking shaft-encoder reads |

`rebot_ctl`'s `robot_utils` branch is `feat/joint-safety-and-diagnostics` (motor CAN watchdog,
joint-limit check, output-shaft reads) plus the packaging fix that makes it pip-installable on
Python ≥ 3.10. Submodules clone over HTTPS, so the robot needs no SSH key.

## Command-line tools

With the venv active, `rebot_ctl` provides (details: `<tool> --help`, `rebot_ctl/README.md`):

- `rebot_setup` — read-only check of the arm's one-time setup (motor CAN watchdog, feedback,
  joint limits); `--store-watchdog` writes the watchdog to motor flash.
- `rebot_zero` — set the current pose as every joint's zero (motors stay disabled). This
  zeroes the gripper too, wherever it is.
- `rebot_zero_gripper` — drive the gripper closed against its stop (MIT velocity loop, gains
  hard-coded in `rebot_ctl/reBotArm_control_py/cli/zero_gripper.py`); `--zero` then sets that
  closed position as its zero.
- `rebot_vis` — all joints slack (MIT, zero gains), live pose in MeshCat reachable from other
  devices on the network; `-g` adds gravity compensation (still zero stiffness).

The Damiao configs find the arm's serial bridge by its stable name
(`serial_by_id: usb-HDSC_CDC_Device_00000000050C-if00`): `/dev/serial/by-id/...` on the robot,
matched by USB serial number on macOS. No `--channel` needed; it remains available to override.

## Robot nodes (HTTP)

The robot's hardware is served over HTTP by one process ("node") per hardware bus, plus a
landing page that indexes them. Start each on the robot from this checkout, with the venv
(`source .venv/bin/activate`); none of them needs the others:

| | command | URL | docs |
|---|---|---|---|
| camera (Orbbec Gemini 336L: color, depth, IR, IMU) | `python -m robot_utils.nodes.orbbec` | `/nodes/camera/` | [docs/orbbec_node.md](docs/orbbec_node.md) |
| swerve base | `python -m robot_utils.nodes.swerve` | `/nodes/swerve/` | [docs/swerve_node.md](docs/swerve_node.md) |
| arm (reBot Arm B601-DM: gravity-compensated Cartesian control, gripper) | `python -m robot_utils.nodes.arm` | `/nodes/arm/` | [docs/arm.md](docs/arm.md) |
| qp_wbc (whole-body control by a QP: the arm and the base together so the end effector follows world targets) | `python -m robot_utils.nodes.wbc` | `/nodes/qp_wbc/` | [docs/wbc.md](docs/wbc.md) |
| ik_wbc (whole-body control split: the base by its reference, each arm by IK; the same client contract) | `python -m robot_utils.nodes.ik_wbc` | `/nodes/ik_wbc/` | [docs/ik_wbc.md](docs/ik_wbc.md) |
| quest_teleop (Meta Quest whole-body teleop through the WBC; see [Teleoperation](#teleoperation-meta-quest)) | `python -m robot_utils.nodes.quest_teleop` | `/nodes/quest_teleop/` | [docs/quest_teleop_node.md](docs/quest_teleop_node.md) |
| estimator (pose from swerve odometry + camera IMU) | `python -m robot_utils.nodes.estimator` | `/nodes/estimator/` | [docs/estimator_node.md](docs/estimator_node.md) |
| pose servo (drive the base to a pose: jerk-limited, uses the estimator) | `python -m robot_utils.nodes.pose_servo` | `/nodes/pose_servo/` | [docs/pose_servo_node.md](docs/pose_servo_node.md) |
| robot description (frames, camera calibration) | `python -m robot_utils.nodes.description` | `/nodes/description/` | [docs/description_node.md](docs/description_node.md) |
| 3d_perception (depth registered into the colour image, motion-compensated; pixel → 3D point) | `python -m robot_utils.nodes.perception3d` | `/nodes/3d_perception/` | [docs/perception3d_node.md](docs/perception3d_node.md) |
| agent_interface (Agent MoMa: mobile manipulation for AI agents: read-only perception, explicit goals for the base and the arm, dialogue transcript; agents read `/nodes/agent_interface/guide.md`) | `python -m robot_utils.nodes.agent_interface` | `/nodes/agent_interface/` | [docs/agent_interface.md](docs/agent_interface.md) |
| landing page | `python -m robot_utils.frontend` | `/` | [docs/frontend.md](docs/frontend.md) |

Everything is one origin on port 80: nginx (`robot-proxy.service`) serves the landing page at `/`
and each node instance at `/nodes/<name>/` from the node's unix socket, so a second instance
(`--name camera2`) needs no configuration change ([docs/nodes.md](docs/nodes.md), Routing).
Node ports are only for debugging (`--port`).

Then open `http://<robot>/` (on the robot's Wi-Fi, `botcore/`): a tile per node linking to
its own page, a global E-STOP, and a Tools section (swerve teleop). Every node also serves its
own page and interactive API docs (`/nodes/<name>/docs`), and keeps working without the landing
page. The shared conventions (routing, record framing, time sync, `/meta`, lease, e-stop) are in
[docs/nodes.md](docs/nodes.md).

- Camera: keep the robot still for about 2 s after starting it (startup IMU calibration).
- Swerve: holds the CAN adapter while it runs, so the legacy root scripts (`quest_teleop.sh`,
  `teleop_base.sh`, [below](#teleoperation-meta-quest)) cannot drive the base at the same time. One-time SPARK setup (already done on this robot):
  `python -m robot_utils.nodes.swerve.setup_sparks slcan:/dev/ttyACM0` shows the differences,
  `--apply` writes and saves them.
- Port 80 needs, once per machine, `sudo tools/enable_low_ports.sh` and the `nginx` package
  with the system `nginx.service` disabled (`install.sh` prints what to run).
- The landing page and the port-80 proxy run as systemd user services (`robot-frontend.service`,
  `robot-proxy.service`), installed and started by `./install.sh` and started at boot
  ([docs/frontend.md](docs/frontend.md)). It can
  also **start and stop the nodes** (Start/Stop on each tile; each runs as a systemd user unit
  `robot-node-<name>`); a node started in a terminal shows as "running (not managed)".

The older single-file camera viewer (`python examples/orbbec_web_viewer.py`, port 8080) still
works; design notes in [docs/orbbec_viewer.md](docs/orbbec_viewer.md).

## Teleoperation (Meta Quest)

Whole-body teleop: the operator walks and reaches with a Meta Quest headset (worn on the neck as a torso
proxy) and its controllers; the robot's arm and base follow together. Third person: the operator watches the
robot (or the simulator), and the headset is only an input device.

```
Quest headset                         this repo (the robot's Pi, or a Mac running the sim)
quest_env native app  --TCP 9391-->   quest_teleop node  --datagrams-->  qp_wbc node  -->  arm node + swerve node
(poses, buttons, sticks,              (arming, clutch,                    (QP: arm and base       (or the sim world)
 control_intent)                       body-frozen mapping, episodes)     together)
```

| piece | where |
|---|---|
| Headset app: telemetry and control intent over TCP 9391, the `quest` script (`quest run`, `quest status`) | [quest_env](https://github.com/ax2348-gif/quest_env) (cloned onto the headset) |
| Headset runtime: the APK that gives the Quest an SSH server, terminals and a native XR process | [quest_dev](https://github.com/ax2348-gif/quest_dev) (`quest-dev-runtime`) |
| Teleop client core: arming (Y / X), clutch, body-frozen mapping, headset stream gate, `quest_up` / `quest_down` | [tools/quest_teleop/](tools/quest_teleop/) ([README](tools/quest_teleop/README.md)) |
| The node: page, Start / Stop, headset up / down, episodes, event log, top speed | [src/robot_utils/nodes/quest_teleop/](src/robot_utils/nodes/quest_teleop/) ([docs](docs/quest_teleop_node.md)) |
| Whole-body controller | [src/robot_utils/nodes/wbc/](src/robot_utils/nodes/wbc/) ([docs](docs/wbc.md)) |
| Recording episodes (on a laptop, not the Pi) | [src/robot_utils/collect/](src/robot_utils/collect/) ([docs](docs/collect.md)) |

**Setting up a headset:** plug it in and run the wizard, `python3 tools/quest_teleop/quest_setup.py`. It installs
Tailscale and the runtime on the headset, authorises an SSH key, adds `Host quest` to `~/.ssh/config` and copies
quest_env over; it is safe to rerun after a failure. The checklist and a troubleshooting table are in
[docs/quest_setup.md](docs/quest_setup.md). Once set up, the headset is reached over Tailscale with no cable.

The node reads the headset's stream at that address, port 9391. **Using it:** open the node's page
(`/nodes/quest_teleop/`, also under Tools on the landing page), **Quest up** (starts the headset app over ssh),
**Start** (takes the WBC). Nothing moves until **Y** arms. The controls:

| input | released | engaged (grip held) |
|---|---|---|
| Y (left) / X (left) | arm (enables first) / disarm and disable | the same |
| right grip | engage: the arm follows the controller | release: the arm rides with the base |
| right trigger | gripper (0 open – 1 closed) | the same |
| left stick, right stick X | drive the base (headless: along your facing), turn it | offset the base hint |
| walking, turning | nothing | the robot mirrors you |
| right stick click | register: face where the robot faces and click (third person) | |
| A (right) / B tap (right) | start / stop an episode (the sim stack resets the sim first) | the same |
| B held 2 s | the headset stops its telemetry (the episode is aborted) | |

Top speed: 0.8 m/s, 0.9 rad/s (`--max-speed` / `--max-omega`, or the page). Details and the arming rules:
[tools/quest_teleop/README.md](tools/quest_teleop/README.md). Record with
`python -m robot_utils.collect --task "..." --start-teleop` ([docs/collect.md](docs/collect.md)).

The root scripts `quest_teleop.sh` and `teleop_base.sh` are the earlier two-process teleop (the arm through
`rebot_ctl`, the base through `rev_ctl`); the node replaces them.

## Simulator

A MuJoCo world that the same nodes attach to through their hardware backends: every page, the WBC and the
Quest teleop work against it unchanged. Runs on a Mac or Linux machine, never on the robot.

```bash
./install.sh --no-service                 # the venv (on a Mac: no systemd services)
source .venv/bin/activate
pip install -e '.[sim]'                   # MuJoCo
python -m robot_utils.nodes.sim.stack --no-pull                  # http://localhost:8080/
python -m robot_utils.nodes.sim.stack --no-pull --host 0.0.0.0   # reachable from a headset (Quest teleop)
```

The stack starts the landing page and the nodes in order (description, sim, arm, swerve, cameras, power,
estimator, pose servo, qp_wbc, ik_wbc); the sim page is `/nodes/sim/`. Ctrl-C stops everything. `--no-pull` skips copying
the robot's camera calibrations over ssh (only possible with access to the robot); without them the camera
mounts are nominal.

**With the Quest** (set up with the wizard above): `python -m robot_utils.nodes.sim.stack --quest --no-pull` is the
one-step launcher. It serves on every interface, starts the `quest_teleop` node too, brings the headset up with
the AR view (the simulated robot drawn over passthrough, served by this machine on port 8080), retrying while the
headset sleeps, and starts teleop; put the headset on and press Y. Ctrl-C also stops the headset's telemetry.
By hand: `--host 0.0.0.0`, then on the pages **Start** the `quest_teleop` tile, **Quest up**, **Start**. A (right)
resets the sim before each episode. Collaborator walkthrough: [docs/quest_setup.md](docs/quest_setup.md). Docker, the GPU option and the details:
[docs/sim.md](docs/sim.md).

## Administration

SSH access to the robot is key-only and managed from a config file on the robot (GitHub accounts
and extra keys): `python -m robot_utils.admin.ssh_access`, see [docs/ssh_access.md](docs/ssh_access.md).
Chocks (actuators stop and can't be enabled) and covers (the camera captures nothing and serves
procedural frames) are placed from the landing page or over SSH and removed only over SSH:
`python -m robot_utils.admin.locks`, see [docs/locks.md](docs/locks.md).
Page themes: a robot-wide default (`python -m robot_utils.admin.theme default <name>`) that each viewer
can override from the landing page; see [docs/frontend.md](docs/frontend.md#themes).

## The environment

**One env, Python ≥ 3.12.** LeRobot ≥ 0.5 requires Python 3.12 and is not capped. The robot
(Ubuntu 24.04, aarch64) ships Python 3.12.3, so `install.sh` uses a plain `venv`.

**`robot_utils` is itself a package** (`src/robot_utils`, empty for now). Its dependencies are
the three submodule packages and `lerobot` (no extras), so installing it defines the
environment, and it is the home for shared robot code later.

**Nothing compiles on the robot.** `install.sh`:

1. installs `motorbridge` from the `motorbridge_2ec` fork's prebuilt wheels
   ([releases](https://github.com/ax2348-gif/motorbridge_2ec/releases), chosen to match the
   interpreter and platform);
2. installs `rev_ctl[slcan]` and `rebot_ctl` editable from the submodules (pure Python);
3. installs `robot_utils` editable, which pulls `lerobot`, `torch`, `pin`, … from PyPI wheels;
4. installs the Orbbec camera SDK (`pyorbbecsdk2`, imported as `pyorbbecsdk`) with `--no-deps`:
   it needs only numpy, and its declared dependencies serve its examples (`pynput` → `evdev`
   would compile; `opencv-python` would overwrite lerobot's `opencv-python-headless`);
5. runs `pip check` (ignoring the SDK's skipped example dependencies) and an import check that
   the fork's motorbridge is the one installed.

On Linux the camera also needs Orbbec's udev rule, once per machine; `install.sh` prints the
`sudo` commands if it is missing.

Every step runs under `constraints.txt`, which pins `motorbridge==0.5.6+2ec.1`. That version
exists only on the fork's releases, so nothing can replace it with PyPI's `motorbridge 0.5.6`,
which has a similar number but lacks the fast non-blocking shaft-encoder reads.

`rebot_ctl` must stay editable: it reads `config/` and `urdf/` relative to its repo.

## Tests

On a development machine, in the `robot_utils_test` conda env (robot_utils installed editable;
no hardware needed, every node has a sim or fake mode):

```bash
conda activate robot_utils_test
python -m pytest -q tests                 # whole suite, ~6 min
python -m pytest -q tests/test_arm_node.py
```

`pyproject.toml` sets `testpaths = ["tests"]`, so a bare `pytest` from the repo root runs the
same suite and never collects the submodules' scripts. Lint config (`[tool.ruff]`) is there too:
fix what you touch, no mass reformatting.

## Updating

- **Submodules:** `git submodule update --remote`, test, commit the new pointers here.
- **motorbridge fork:** bump `bindings/python/src/motorbridge/_version.py` (e.g. `0.5.6+2ec.2`)
  in `motorbridge_2ec`, push a tag `2ec-<version>`; its *Fork wheels* workflow builds Linux
  aarch64/x86_64 and macOS arm64 wheels (cp312, cp313) into a GitHub release. Then update
  `constraints.txt` here to the same version.
