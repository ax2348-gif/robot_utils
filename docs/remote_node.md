# Remote node (prototype)

`robot_utils.nodes.remote`: one process holds a BLE HID remote exclusively (prototype: the AtomRemote, an M5Stack
Atom Matrix, `tools/atom_remote/`). Not actuated.

```bash
python -m robot_utils.nodes.remote [--name remote] [--device AtomRemote]
```

- **Finding it:** by its HID name in sysfs: the input event node, the hidraw node and the Bluetooth address. While
  it is away the owner thread looks again every 0.5 s (bonded and trusted, it reconnects by itself).
- **Exclusive:** the input node is grabbed (`EVIOCGRAB`): no other reader, the desktop and logind included, gets its
  events.
- **Link loss is one event:** the input node disappears (`ENODEV`), after the BLE supervision timeout (Linux's default
  420 ms; measured 427 ms from a reset of the remote to the node's report). A lost link is never a held button.
- **The grid:** the remote's 4-byte output report is a 25-bit pixel mask (bit i = pixel i, row-major from the top-left).
  With **press echo** on (default), every press moves a single dot one pixel on, written per press, so a skipped
  press or a late reply shows on the device at once. Pixels can also be toggled, set or cleared; the node keeps the grid
  and writes it on every (re)connect.
- **Orientation, raw:** the remote's filter quaternion (world z up), its roll, pitch and yaw, and gravity in the body
  frame. No magnetometer: yaw has no absolute origin and drifts slowly. Nothing re-zeroes it.

## Clutch

`nodes/remote/clutch.py`. The rule is Quest teleop's: **an engagement change without hand movement moves nothing**,
for all three axes. Nothing drives from it yet: the state shows the command it would give.

- **Engage:** at the press, with the orientation q0 of the report the press came in (the node waits for that report's
  `EV_SYN`). **Release:** at the release, and at a link loss.
- **The command** comes only from the rotation since engagement, q q0⁻¹ (world frame). At engagement it is the
  identity, so every command is exactly zero: not merely inside the deadband. Swing-twist splits it into:
  - the **twist** about the vertical: turn counter-clockwise → `wz > 0`;
  - the **swing**, in the heading frame at engagement (forward = the remote's +Y, its back edge, projected level):
    forward edge down → `vx > 0`; right side down → `vy < 0` (left positive).
- **Shaping:** deadband 4° tilt and 5° yaw; full scale at 25° and 45°. Unitless, in [−1, 1]: a share of the base's
  limits.
- **Disengaged** there is no command (`null`), never a zero command standing in for one.

| endpoint | what |
|---|---|
| `GET /state` | `state`, `error`, `device` (event, hidraw, address, writable, since_s), `link` (connected, connects, losses, last_loss_ago_s), `button` (pressed, presses, releases), `grid` (mask, pixels, cursor, echo, writes, write_errors, last_write_ago_s), `orientation` (quaternion, roll, pitch, yaw, gravity, updates), `clutch` (engaged, command: null or {vx, vy, wz, angles: yaw, tilt_fwd, tilt_right}), `latency` (the grid writes' echo), `keys` (the last 40 key events: t, wall, code, value, dt_ms), `events` |
| `GET /events` | SSE: `/state` on every change and every second |
| `POST /grid` | `{mask?, toggle?, clear?, echo?}`; 422 for a pixel outside 0..24 or a mask over 25 bits |

The page: the orientation (gravity across the face, the raw heading dial), the clutch (a joystick pad for drive and
strafe, a bar for the yaw rate; greyed, with a cross and "not engaged — no command", while disengaged), the link, a lamp lit while the button is held with the recent key events and the time between them, the
grid (click a pixel to toggle it; the echo dot outlined), the event log.

Permissions: the input node gets seat access (`uaccess`) as a joystick; the hidraw node needs
`tools/atom_remote/70-atom-remote.rules` (sudo, once). Tests: `tests/test_remote_node.py` (a fake device: a pipe and a
file).
