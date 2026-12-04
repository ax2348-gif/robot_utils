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
(rad; missing = zeros, Anvil's SDK default; refused outside the arm's travel), `floor` (m/s, the walk above the hand
speed), `vel_ff` (0–1), `k_base` (1/s).

- `GET /ik/settings`: `settings`, `defaults`, `notes` (`documented`; `our_reading`: what Anvil's reference leaves
  open), `editable` / `why_not`, `elbow_hint`, `arms` (per arm slot: `dof`, `active`, joint limits `lo` / `hi`),
  `file`, `load_error`.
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
