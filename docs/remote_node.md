# Remote node (prototype)

`robot_utils.nodes.remote`: one process holds a BLE HID remote exclusively (prototype: the AtomRemote, an M5Stack
Atom Matrix, `tools/atom_remote/`). Not actuated.

```bash
python -m robot_utils.nodes.remote [--name remote] [--device AtomRemote] [--drive-config FILE]
```

- **Finding it:** by its HID name in sysfs: the input event node, the hidraw node and the Bluetooth address. While
  it is away the owner thread looks again every 0.5 s (bonded and trusted, it reconnects by itself).
- **Exclusive:** the input node is grabbed (`EVIOCGRAB`): no other reader, the desktop and logind included, gets its
  events.
- **Link loss is one event:** the input node disappears (`ENODEV`), after the BLE supervision timeout (Linux's default
  420 ms; measured 427 ms from a reset of the remote to the node's report). A lost link is never a held button.
- **The LEDs:** see "The LEDs" below. The output report: bits 26-31 a sequence number (1..63, echoed back on Ry once
  applied: the write → shown latency), bit 25 the mode (status, or the debug pixel mask in bits 0-24).
- **Orientation, raw:** the remote's filter quaternion (world z up), its roll, pitch and yaw, and gravity in the body
  frame. No magnetometer: yaw has no absolute origin and drifts slowly. Nothing re-zeroes it.

## Clutch

`nodes/remote/clutch.py`. The rule is Quest teleop's: **an engagement change without hand movement moves nothing**,
for all three axes. The drive (below) sends it to the controller.

- **Engage:** at the press, with the orientation q0 of the report the press came in (the node waits for that report's
  `EV_SYN`). **Release:** at the release, and at a link loss.
- **Known orientation only:** evdev reports changes only, so at every (re)connect the node reads the kernel's current
  axes and button (`EVIOCGABS`, `EVIOCGKEY`). Unreadable: unknown until the remote has reported every axis; a press
  meanwhile does not engage (a red X, an event).
- **Never a held button:** the button down when a session starts, or a key-down within 0.5 s of it (the remote's
  first report after a reconnect), is not a press: ignored, a red X, until released.
- **Never with no LEDs:** without write access to the remote (hidraw), nothing drives: it would show "no node"
  while driving.
- **The command** comes only from the rotation since engagement, q q0⁻¹ (world frame). At engagement it is the
  identity, so every command is exactly zero: not merely inside the deadband. Swing-twist splits it into:
  - the **twist** about the vertical: turn counter-clockwise → `wz > 0`;
  - the **swing**: forward edge down → `vx > 0`; right side down → `vy < 0` (left positive). Forward is the remote's
    +Y (its back edge), projected level. Its frame follows the yaw mode:
    - **angle:** the heading frame turned by the yaw since engagement (the robot's heading follows the remote's 1:1,
      so a tilt held while the remote turns keeps the same body-frame command, whichever came first);
    - **rate:** the heading frame at engagement (the remote's yaw is a rate, not where the robot points).
- **Shaping:** deadband 4° tilt and 5° yaw; full scale at 25° and 45°. Unitless, in [−1, 1]: a share of the base's
  limits.
- **Disengaged** there is no command (`null`), never a zero command standing in for one.

## The LEDs

Every layer shows on the remote, and the node writes only on events (no refresh traffic):

| the matrix | means | drawn by |
|---|---|---|
| a yellow segment chasing round the border | no link (advertising, connecting, not yet encrypted) | the firmware |
| blue border | linked, no node holding it (or the node gone: below) | the firmware |
| green border | the node holds the remote | the node: on its start and on every reconnect |
| white interior | a press acknowledged; auto-drive off (or its outcome not known yet) | the node, at the press |
| green interior | driving: the controller enabled base-only and armed | the node, on the drive's outcome |
| red X | the drive refused (the controller busy, an e-stop, ...) or dropped (disarmed or disabled on the controller's side) | the node |
| interior off | released | the firmware at once, then the node |

- **Every press is answered** with a write. No write within 300 ms (`ACK_MS`) → the firmware takes the node as gone:
  the border back to blue and a red X for 1 s. This catches a dead node at the moment it matters, without heartbeats.
  A clean node shutdown writes "no node" (blue) itself.
- **Latest wins:** the firmware keeps only the newest write and draws it in its 10 ms loop.
- A press's outcome is its own: a red X from one press never shows on the next.
- **pixels** mode (`POST /grid {display: "pixels"}`, or any pixel edit): the debug grid of before, the press echo dot
  included; `{display: "status"}` returns to the UI.

## Driving

`nodes/remote/drive.py`. With **auto-drive** on, the clutch drives the base through a whole-body controller
(default `ik_wbc`: its base follows only its reference; a config naming `ik_teleop` or `wbc`, from before the
rename, reads as `ik_wbc` / `qp_wbc`), on its own (no Quest, no page):

- **Press:** lease the controller (client `remote`), `POST /enable {"parts": ["base"]}` (the swerve lease only,
  docs/wbc.md "Using it"), open a session, arm with a new `arm_seq` (above the session's floor, rising). A refusal
  (the swerve leased by Quest teleop, an e-stop, the controller down) refuses that press only: nothing moves, the
  page and the event log say why; the next press tries again. A press is never resumed: each is a new session and
  arming.
- **Engaged:** each clutch command goes out as a target datagram with no EE targets and
  `base: {mode: commanded, velocity: {vx, vy, omega, frame: base, ttl: 0.3}}`: the tilt times `max_speed` (the
  translation's norm capped at it). The yaw, by `yaw_mode`:
  - **angle** (default): the Quest's body hint in one dimension. The datagram adds
    `target: {heading: {yaw, omega, frame: world, tol: 0.05, weight: 0.5}}` (the body hint's values) and `omega: 0`:
    the heading is the robot's yaw at arming (the controller's latest `base_yaw`; none: that press is refused) plus
    the remote's turn since the press, 1:1, unwrapped (a turn past 180° keeps counting). The heading follows the
    remote at most at `max_omega`, its rate the feedforward, so it never leads the base by more than the base can turn
    and an error never wraps the short way round. At engagement it is exactly the robot's yaw: no motion. The
    controller holds it within its `tol` (sim, ik_wbc: ~0.025 rad short of a 0.5 rad turn; docs/wbc.md "Hints").
  - **rate:** the clutch's yaw command times `max_omega` (deadband 5°, full at 45°). The input is event-driven (a still remote sends nothing), so the
  latest command is repeated every 0.1 s (the controller disarms after 0.25 s without a datagram). The firmware's
  250 ms watchdog bounds the one case events cannot show: a hung remote with its radio up.
- **Release or link loss:** as the Quest's X: `armed: false`, `POST /disable` (the base coasts), the lease released.
  If the controller is disabled on its side meanwhile, the drive ends (until the next press); disarmed on its side,
  it holds (`status: disarmed`, a red X) until the release. An error in the drive, or auto-drive switched off, ends
  the press for good: never restarted without a new press.
- **The lease** is renewed by its own thread for the whole session (the enable included: datagrams alone would let
  it lapse during a slow one). A controller whose enable outlives the client's lease rolls the enable back (409);
  the controller's `/state` is polled off the send loop (a slow answer never delays the repeats). If the remote node
  itself dies, the controller's lease lapse disarms it (its hold: the base brakes) until a disable.
- **Config (durable):** `~/.config/robot_utils/remote.yaml` (`--drive-config`): `auto_drive` (default off),
  `controller` (an instance name or URL; changes only while not driving), `yaw_mode` (`angle`, default, or `rate`), `max_speed` (0.3 m/s, ≤ 1), `max_omega`
  (0.5 rad/s, ≤ 2). Read at start, written on every change (`POST /drive`, the page). A bad file: defaults with
  auto-drive off, and `config_error` says why.

| endpoint | what |
|---|---|
| `GET /state` | `state`, `error`, `device` (event, hidraw, address, writable, since_s), `link` (connected, connects, losses, last_loss_ago_s), `button` (pressed, presses, releases), `grid` (display: status | pixels, status: {border, interior: off / ack / driving / refused}, mask, pixels, cursor, echo, writes, write_errors, last_write_ago_s), `orientation` (quaternion, roll, pitch, yaw, gravity, updates), `drive` (as `GET /drive`), `clutch` (engaged, command: null or {vx, vy, wz, angles: yaw, tilt_fwd, tilt_right}), `latency` (the grid writes' echo), `keys` (the last 40 key events: t, wall, code, value, dt_ms), `events` |
| `GET /events` | SSE: `/state` on every change and every second |
| `GET /drive` | `config`, `config_file`, `config_error`, `status` (off / idle / starting / driving / disarmed / refused), `reason`, `sent` (the velocity in the last datagram), `arm_seq`, `datagrams`, `drives`, `refusals`, `controller` (its state, parts, armed, disarm_reason, fault; polled at 2 Hz while driving) |
| `POST /drive` | `{auto_drive?, controller?, yaw_mode?, max_speed?, max_omega?}`; written to the config file; 422 when invalid |
| `POST /grid` | `{display?, mask?, toggle?, clear?, echo?}` (a pixel edit or echo: the pixels mode); 422 for a pixel outside 0..24, a mask over 25 bits or another display |

The page: the orientation (gravity across the face, the raw heading dial), the clutch (a joystick pad for drive and
strafe, a bar for the yaw rate; greyed, with a cross and "not engaged — no command", while disengaged), the drive
(the auto-drive switch and config, its status, the controller's latch, the velocity sent), the link, a lamp lit while the button is held with the recent key events and the time between them, the
grid (status: a preview of what the remote shows; pixels: click a pixel to toggle it, the echo dot outlined), the
event log.

Firmware: the node speaks `FIRMWARE` (5), the remote reports its `FW_VERSION` as its PnP ID's version, which the node
reads live at every connect over BlueZ's D-Bus (`device.firmware` in `/state`). The kernel's input `id/version` is
only the fallback: it comes from BlueZ's stored DeviceID, which a reflash does not update (measured: still 1 after
flashing 5). Another version: an error event, `device.firmware_ok: false`, and no
command ever reaches the drive (a press shows the red X). Pins and the verified deploy: `tools/atom_remote/README.md`.

Permissions: the input node gets seat access (`uaccess`) as a joystick; the hidraw node needs
`tools/atom_remote/70-atom-remote.rules` (sudo, once). Tests: `tests/test_remote_node.py` (a fake device: a pipe and a
file), `tests/test_remote_drive.py` (the drive against a fake controller), `tests/test_wbc_sim.py` (the base-only enable
on both controllers, and the remote driving the sim world's base through ik_wbc).
