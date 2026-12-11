# Swerve node

`python -m robot_utils.nodes.swerve` runs the MAXSwerve base's 100 Hz control loop and serves it
over HTTP: a twist command, a lease so only one client controls the base, an e-stop, and every
control tick as a binary telemetry stream. Shared conventions (time, framing, lease, e-stop,
`/meta`, the browser toolkit): [nodes.md](nodes.md).

- Page: `http://<robot>/nodes/swerve/` (lease, enable, jog pad with W A S D / Q E, e-stop, live plot)
- Interactive API docs: `http://<robot>/nodes/swerve/docs`
- `<pi>` = `botcore-desktop`, `192.168.8.209` (LAN) or `100.80.153.120` (Tailscale)

## Quick start

On the robot (SPARKs configured once with `python -m robot_utils.nodes.swerve.setup_sparks`):

```bash
cd ~/robot_utils && .venv/bin/python -m robot_utils.nodes.swerve      # instance 'swerve': /nodes/swerve/ (--port 8102 to debug)
```

It finds the CANable under `/dev/serial/by-id` (or `$CAN`, or `--interface slcan:/dev/ttyACM0`).
Without hardware, `--sim` runs the same node against 8 simulated SPARKs on a virtual bus.

From any machine:

```python
from robot_utils.nodes.swerve.client import SwerveClient

with SwerveClient("http://botcore/nodes/swerve") as base:   # on the robot: SwerveClient("swerve")
    base.sync()                                    # clock sync for the stream's timestamps
    with base.control("my-experiment"):            # lease + enable; disable + release on exit
        base.set_limits(max_speed=0.3, max_omega=1.0)
        base.drive_for((0.2, 0.0, 0.0), seconds=1.0)   # resends every 50 ms, then zero
    for header, rows in base.rows():               # every 100 Hz tick
        print(rows["t_tick"][-1], rows["FL_drive_vel"][-1])
        break
```

## Control

| request | who | what |
|---|---|---|
| `POST /lease {"client": "name"}` | anyone | → `{"token", "lease_id", "heartbeat": 1.0}`; 409 if held |
| `POST /lease/renew` | holder | keeps the lease (any accepted command also does) |
| `DELETE /lease` | holder | release: stops, disables, resets soft limits |
| `POST /enable`, `POST /disable` | holder | commands only move the base while enabled |
| `POST /command {"twist": [vx, vy, omega], "seq": 0}` | holder | robot frame: m/s forward, m/s left, rad/s counter-clockwise |
| `GET /limits`, `POST /limits {"max_speed", "max_omega"}` | anyone / holder | hard limits 2 m/s, 4 rad/s (fixed); soft limits within them, per lease |
| `POST /estop` (no body needed) | **anyone** | stops at once, latches; `{"latched": true}` |
| `POST /estop/clear` | holder | unlatch; stays disabled until `POST /enable` |
| `POST /reset` | holder | rebuild the drive after a loop error (ends disabled) |
| `GET /encoders`, `POST /encoders/rebase`, `GET`/`POST /encoders/auto` | anyone | drive-encoder rebase (below) |

Holder requests carry the lease token as the `X-Lease-Token` header.

**Timing.** A command holds for **0.25 s**: resend at least that often while moving (the page and
`drive_for` send at 20 Hz). The lease lapses after **1 s** without a renew or a command; a lapse
stops and disables the base like a release. Both are checked on the control thread every tick.
E-stop, lease lapse, command timeout and the SPARKs' own heartbeat watchdog are independent
stops.

**Clamping.** Translation is scaled down to `max_speed` keeping its direction; `omega` is clipped
to `max_omega`. The response says what was applied:
`{"seq": 0, "applied": [0.06, 0.08, 0.5], "clamped": true, "soft_limits": {...}}`.

**`seq`** is optional and only for debugging: it is echoed in the stream (`cmd_seq`) so a
recording shows which command each tick applied. Leave it 0 otherwise; it is never used for
ordering or rejection. Commands are latest-wins: if two arrive within one tick, only the newer
is applied (seen as a `seq` that never appears in the stream).

### curl

```bash
N=http://botcore/nodes/swerve
T=$(curl -s -X POST $N/lease -H 'content-type: application/json' -d '{"client":"curl"}' | python3 -c 'import json,sys;print(json.load(sys.stdin)["token"])')
curl -s -X POST $N/enable -H "X-Lease-Token: $T"
for i in $(seq 20); do curl -s -X POST $N/command -H "X-Lease-Token: $T" -H 'content-type: application/json' \
  -d '{"twist":[0.1,0,0]}' > /dev/null; sleep 0.05; done      # 1 s forward at 0.1 m/s
curl -s -X DELETE $N/lease -H "X-Lease-Token: $T"
curl -s -X POST $N/estop                                      # anyone, any time
```

### JavaScript (from another page or a dashboard; CORS is open)

```js
const N = "http://botcore/nodes/swerve/";
const {token} = await (await fetch(N + "lease", {method: "POST", headers: {"content-type": "application/json"},
                                                  body: JSON.stringify({client: "my-page"})})).json();
const H = {"content-type": "application/json", "X-Lease-Token": token};
await fetch(N + "enable", {method: "POST", headers: H});
const timer = setInterval(() => fetch(N + "command", {method: "POST", headers: H,
                                     body: JSON.stringify({twist: [0, 0, 0.3]})}), 50);
setTimeout(async () => { clearInterval(timer); await fetch(N + "lease", {method: "DELETE", headers: H}); }, 2000);
```

On the node's own page, `common/ui.js` provides all of this (`RU.leaseWidget`, `RU.api`,
`RU.rows`); see [nodes.md](nodes.md#browser-toolkit-commonuijs).

## Twist channel (the commands' fast path; robot-local)

`POST /command` costs a request per tick. A controller on the robot that commands every tick (the WBC / ik_wbc
base link, docs/wbc.md) sends its twists as datagrams instead; lease, limits, enable, e-stop stay HTTP. Same
semantics: it writes the same command slot through the same checks (`SwerveNode.write_command`), so the tick, the
0.25 s timeout, the clamp and the telemetry cannot tell the paths apart except by `cmd_source` (2 = fast).

**Transport.** One Unix datagram socket, `<runtime dir>/robot/<name>.twist.sock` (`swerve.twist.sock`), owner-only
(0600): only processes of the robot user on the same machine (the Pi; the sim stack's runtime dir on a Mac). No UDP,
no HTTP route. `GET /state` `twist_channel.socket` names it (null: a node without one). Code:
`nodes/common/fastpath.py` (packets), `common/fastpath_channel.py` (socket, receiver thread),
`swerve/twist_channel.py` (session), `swerve/twist_client.py` (`TwistClient`). The client binds its own socket.

**Session.** `{"type": "hello", "token": <lease token>, "client"}` → `{"type": "welcome", "session": u32,
"lease_id", "command_timeout": 0.25, "lease_heartbeat": 1.0, "limits": GET /limits, "stale_ms": 250}` or
`{"type": "refused", "reason"}` (the header check's 401 / 403 detail). One session; a new hello replaces it (the old
client gets a bye). The client's `{"type": "bye"}` closes it; the node sends `{"type": "bye", "reason"}` when the
lease ends (`the lease released` / `lapsed`) and at shutdown. Disable, e-stop, a chock and `/reset` leave it open.

**Commands** (`RUT1`, 48 bytes, `<4sBBHIId3d`): magic, version 1, mode (0 keep-alive, 1 twist, 2 steer-only),
flags (0), session, seq, t_send (diagnostics), vx, vy, omega (float64: as the JSON numbers). `seq` strictly
increases per session (older or equal: dropped, counted) and is the row's `cmd_seq`. Every datagram of the session
(its address, a newer seq) renews the lease first (`Lease.renew_holder`), as an HTTP command renews before its
checks; a lease that has ended closes the session instead (HTTP: 403).

**Replies.** None for an accepted command. A refused one gets `{"type": "nack", "seq", "status", "reason"}`, the
status and detail `POST /command` answers: 409 `e-stop is latched` / `not enabled (POST /enable)`, 422 bad steer,
non-finite twist or unknown mode. The first accepted command after refusals gets `{"type": "ack", "seq"}`. A client
is "failing" from a nack until the ack (or forever after a bye). Unlike HTTP there is no `applied` / `clamped`
answer: the clamp is in the row (`cmd_*`).

| check | HTTP `POST /command` | twist channel |
|---|---|---|
| lease token | every request (`X-Lease-Token`, 401 / 403) | at hello (`Lease.check`); then session id + sender address + lease id (`renew_holder`) |
| lease renew | every request, before the checks | every session datagram (keep-alives too), before the checks |
| e-stop, not enabled | 409 | nack 409 (same detail) |
| twist / steer values | pydantic (3 numbers) + `write_command` (finite, steer not zero, exactly one) | fixed layout + `write_command` |
| ordering | none (`seq` is only echoed) | `seq` strictly increasing per session |
| soft-limit clamp, 0.25 s timeout, chocks, rebase hold, lease lapse | control tick (`_gate`): shared | shared |
| telemetry | `cmd_source` 1, `/state` `command.source` `slow` | `cmd_source` 2, `fast`; `/state` `twist_channel` (session counts, refused by status, dropped, bad) |

Events: session opened / closed and refused hellos; never one per datagram.

## Telemetry stream

`GET /stream[?batch_ms=0&max_backlog_s=20]`: one `schema` record (kind `"tick"`, 77 fields, units),
then a `rows` record per control tick (float64). `GET /fields` lists the columns with units and
notes. All times are the Pi's `time.monotonic()` seconds.

| columns | meaning |
|---|---|
| `t_tick`, `tick` | start of the control tick; tick counter (consecutive: gaps = lost rows) |
| `motors_enabled`, `enabled`, `estop`, `lease_id`, `loop_ok` | flags |
| `enc_epoch`, `enc_rebasing`, `rebase_age` | drive-encoder rebases confirmed since start; 1 while one is in flight (`drive_pos` may jump); s since the last (below) |
| `cmd_seq`, `cmd_source`, `cmd_age` | the command in force: its seq, writer (1 slow, 2 fast), age |
| `req_vx`, `req_vy`, `req_omega` | twist as requested |
| `cmd_vx`, `cmd_vy`, `cmd_omega` | twist after the soft-limit clamp, as sent (NaN when stopped) |
| `soft_max_speed`, `soft_max_omega` | soft limits in force |
| `<M>_steer_angle`, `<M>_steer_vel` | wheel angle (rad, 0 = forward, CCW +) and its rate, from the absolute encoder (STATUS_5) |
| `<M>_drive_vel`, `<M>_drive_pos` | wheel speed (m/s) and travel since the SPARK booted or the last rebase (m; float32 on the wire) (STATUS_2) |
| `<M>_steer_sp`, `<M>_drive_sp` | setpoints sent this tick, after kinematics and the 180° flip (NaN if none) |
| `<M>_steer_out`, `<M>_steer_current`, `<M>_drive_out`, `<M>_drive_current` | applied duty cycle and current (STATUS_0) |
| `<M>_t_steer`, `<M>_t_drive`, `<M>_t_steer_s0`, `<M>_t_drive_s0` | arrival time of each status frame (per-signal sample time) |

`<M>` is `FL`, `FR`, `RR`, `RL`. Status frames come every 10 ms, so a signal's own timestamp can
lag `t_tick` by up to about 10 ms; use it, not `t_tick`, when the exact sample time matters.
Odometry and other estimates are not computed here (an estimator node's job).

Record by saving the stream (`base.record("/stream", "run.bin", seconds=60)`) and read it with
`common.protocol.iter_rows(iter_records(open("run.bin", "rb")))`.

## Drive-encoder rebase

**Why.** `drive_pos` is a float32 on the CAN wire, so its resolution falls as travel accumulates:
about 0.06 mm at 1 km and 1 mm at 10 km of wheel travel (the estimator integrates its per-tick
differences). Setting the four drive encoders back to 0 now and then keeps it fine. The drive
SPARKs run velocity closed loop, so redefining their position changes nothing in control; the
steering (absolute encoder) is never touched.

**How.** A rebase is only done while the base is **stationary**: every |`drive_vel`| below
0.01 m/s from fresh STATUS_2 frames, and no non-zero command in force (stopped, timed out,
disabled, or enabled and holding zero are all fine). The control thread sends
`SET_PRIMARY_ENCODER_POSITION 0` to the four drives with the tick's other frames (one batched
write), then waits for STATUS_2 frames that arrive at least 15 ms after the send and read
|`drive_pos`| ≤ 1 mm on all four. Only then does `enc_epoch` increment (about 20-30 ms in the
simulator). Not confirmed within 0.5 s → the rebase failed (`last_error`, a warning event; the
epoch stays). While a rebase is in flight `enc_rebasing` = 1 and a fresh command is **held at
zero** (it goes through once the rebase ends), so the base never moves while `drive_pos` jumps.

| request | who | what |
|---|---|---|
| `GET /encoders` | anyone | `{epoch, last_rebase_t, last_rebase_age, rebasing, last_error, auto, max_abs_drive_pos, stationary_s, motion}` (times: Pi monotonic s); also `encoders` in `/state` |
| `POST /encoders/rebase` | anyone | rebase now; needs the base stationary for 0.5 s, else **409** with the reason (`motion`); → `/encoders` with the new epoch; 503 if not confirmed |
| `GET /encoders/auto` | anyone | `{enabled, interval_s, still_s}` |
| `POST /encoders/auto {"enabled", "interval_s", "still_s"}` | anyone | change any of them (runtime only: the defaults return when the node restarts) |

Anyone may rebase (no lease): it moves nothing, and the estimator re-references across it (a
rebase is invisible in the estimator's pose, frame and history; docs/estimator_node.md).

**Automatic (default on).** When the base has been stationary for `still_s` (default 1 s) and
the last rebase is older than `interval_s` (default 600 s), the node rebases by itself; with no
rebase yet, that is once at start as soon as the base is still. A failed automatic rebase is
retried after 10 s at the earliest.

Measured on the robot (2026-11-10, disabled, wheels on the floor): a SPARK applies
`SET_PRIMARY_ENCODER_POSITION` while disabled, and the first STATUS_2 after the 15 ms settle
already reads exactly 0 (a real 41 mm → 0 rebase confirmed); confirmation takes 27-30 ms
(3 ticks), `POST /encoders/rebase` about 36 ms end to end. At rest |`drive_vel`| peaked at
0.004 m/s (p99 0.0004), well under the 0.01 m/s stationary threshold. A rebase that starts
below 1 mm cannot tell "applied" from "already 0" (still counted: the reading is 0 either way).

## Measured latency

`examples/swerve_node_profile.py` on the robot (wheels off the ground, 0.1 m/s, 15 s), node at
commit b3c256c; JSON in [swerve_node_profile/](swerve_node_profile/). Clocks synced with
`/time`; "applied" = first tick whose row carries the command's `seq`.

| | sync ± | loop | tick → client p50 / p95 / p99 | command RTT p50 / p99 | command → applied p50 / p99 |
|---|---|---|---|---|---|
| Pi localhost | 0.5 ms | 100.0 Hz | 1.7 / 2.8 / 4.1 ms | 3.2 / 5.1 ms | 4.5 / 10.3 ms |
| Mac → Pi, LAN (Mac on Wi-Fi) | 2.1 ms | 100.0 Hz | 3.9 / 49 / 70 ms | 8.2 / 77 ms | 7.0 / 60 ms |
| Mac → Pi, Tailscale (direct) | 2.4 ms | 100.0 Hz | 4.5 / 49 / 70 ms | 8.6 / 76 ms | 7.4 / 67 ms |

- The control loop holds 100 Hz with period p99 about 10.5 ms, no dropped rows, while streaming.
- Command → applied is at most one tick (10 ms) plus the request time: the tick reads the
  command slot at its start.
- The tails off the robot are the Mac's Wi-Fi, not the node (the Pi-local numbers stay under
  5 ms at p99).
- CPU on the Pi 5: the node process uses about 15% of one core idle (control loop, telemetry,
  CAN receive thread) and 18% with one client streaming every tick.
- Per command, HTTP vs the twist channel (`tools/profiling/swerve_command_bench.py`, Mac M-series, simulated SPARKs,
  the WBC's `SwerveBase` at 100 Hz, two runs): node (its uvicorn thread / the channel's receiver) 235–305 vs 16–22 µs;
  client (the sender thread / one `sendto`) 435–540 vs 15–27 µs; back to back 250–270 vs 10–13 µs and 450–475 vs
  12–15 µs. On the Pi (measured before the channel, 2026-12): ik_wbc's sender ~9% of a core, the swerve's
  uvicorn thread 3% → 15% armed. Not yet re-measured on the Pi with the channel.

## Notes

- The node sets the SPARKs' status frames at runtime when it starts (STATUS_0 and STATUS_2 or
  STATUS_5 every 10 ms, STATUS_1 every 250 ms); `setup_sparks` stores 20 ms for after a power cycle.
- A module whose steering reading goes stale (older than 0.1 s) is left out of the heartbeat
  (disabled) for that tick; its drive gets 0.
- After a control-loop error the node reports `state: "error"` with the exception; `POST /reset`
  rebuilds the drive.
- A drive that fails to start (the SPARKs unpowered: the robot's main power off when the node starts at boot, on the
  UPS; or a failed `POST /reset`) reports `state: "no drive"` and is retried every 5 s (`DRIVE_RETRY_S`, for the
  node's whole life) until the SPARKs answer: one event for a repeated failure, one when it starts. No node restart
  needed when main power comes on. Shutdown waits for a retry in flight; none starts after it.
- Not yet: the direction + magnitude command (open direction in `src/robot_utils/nodes/swerve/README.md`). The
  streaming fast path for commands is the twist channel (above).
