# Quest teleop node

`python -m robot_utils.nodes.quest_teleop` runs the Quest whole-body teleop client (`tools/quest_teleop`, its
README: the body-frozen scheme, the controls, the remote-consumer rules) as a node on the machine that runs the WBC:
the robot, or the sim stack on a Mac. Its page (`/nodes/quest_teleop/`) replaces the CLI: start / stop teleop,
bring the headset's telemetry up or down, and watch the link, the hands, the WBC and a top-down view.

```bash
python -m robot_utils.nodes.quest_teleop                         # WBC instance `qp_wbc`, headset `ssh quest`, AR :80
python -m robot_utils.nodes.quest_teleop --ar :8080              # the sim stack (stack_nodes.yaml passes this)
python -m robot_utils.nodes.quest_teleop --quest 192.168.8.60 --ssh-host quest-lan --ar off
```

Options: `--wbc` (instance name or URL; default `qp_wbc`), `--arm`, `--swerve` (instance names or URLs, `none` = off:
the e-stop goes to them directly; default: from the WBC's slots, "Hands and arms"), `--max-latency-ms` (150),
`--min-rate` (30 Hz),
`--ssh-host` (default `quest`: this machine's
`~/.ssh/config`), `--quest` / `--quest-port` (the headset's stream; default: the chosen path's address, "Headset
path", port 9391; `--quest` given fixes it, no LAN fallback), `--ar` (below), `--scheme` (default `body-frozen`), `--hand`, `--ee`, `--hands` (overrides,
"Hands and arms"), `--no-head-walk`,
`--no-gripper`, `--tether` (below), `--stale-ms` (as `teleop.py`), `--ctl-timeout` (overall limit of one quest
up / down, default 240 s), `--wait` (quest up waits this long for the stream, default 30 s), `--data-dir` (the event log, default
`~/.local/share/robot_utils/quest_teleop/`), `--log-cap-mb` (its size cap, 200), `--sim` (the sim node, instance or
URL, when the stack is a sim: A resets it; default `none`), `--reset-timeout` (5 s), `--max-speed` /
`--max-omega` (the top speed, below; 0.8 m/s, 0.9 rad/s), `--resume-grace` (2 s), `--resume-hold-max` (60 s),
`--resume-off CLASS,...`, `--no-resume` (the tiered recovery, below), `--operator` (the wrist offsets, below),
`--control process|thread` (below), `--name`, `--port` (debug).

### Processes (`--control process|thread`)

The teleop's own path runs **in its own process** (`--control process`, the default), alone with its interpreter
lock. Measured on the two-arm robot (2026-12-01) with everything in one process (~12 threads): ~63 % of a core with
teleop released, and the loop's per-frame work (0.5 ms on a Mac) took 100–300 ms on the Pi waiting for the GIL and a
CPU: the input went stale (> 200 ms) every 1–2 s and the WBC disarmed. `--control thread` keeps the single process
(the tests' `QuestTeleopNode`; the CLI `tools/quest_teleop/teleop.py` is unaffected).

- **Control process** (`control_proc.py`, spawned at node start): the headset reader and its link monitor, the WBC
  stream (100 Hz), the loop (`TeleopClient.step`: the gate, the latch, the cores, one datagram per batch of frames to
  the WBC's unix socket), the WBC client (lease, caps, hints, enable, session; its lease renewals, its HTTP actions).
  The reader, the stream and the loop at SCHED_FIFO `PRIO_TELEOP` (10, below every control loop; macOS: none),
  1 ms switch interval. Nothing of HTTP, SSE, haptics, the event log or the page in it.
- **Server process** (`proc_node.py`, `ProcQuestTeleopNode`, the same request API): HTTP, the page, SSE and the
  rows, the event log, the episodes, the recorder, the haptics (and their arm streams), the sim aids, the operator
  profiles and the calibration, the operator stream, quest up / down, the WBC poll and its watchdog, the e-stop.
  Start and Stop are orchestrated here as before (the operator profile, the sim reset, the recorder, the events);
  their WBC part is a command.
- **Between them** (`ipc.py`; `common/ipc.py`'s cells in a private tmpfs file and Unix datagram sockets):
  - server → control: commands, answered (start, stop, `set_mode` / `set_mirror` / `set_elbow_hint` /
    `set_hint_source` / `set_tether` / `set_twist_source` / `set_headless` / `set_resume` / `set_top_speed`, a sim reset's latch and WBC
    calls, frames on / off); a refusal comes back as the same 400 / 409.
  - control → server, one ordered channel, queued in the control process (20000 records) and sent once per loop
    iteration as one datagram, after the step's datagram to the WBC: the events (with their own time), the buttons
    (A / B with the latch's state at the press), aborts, enable / disable, faults, auto stops, state changes, the
    headset's haptics block when it changes; and **only while the server wants them** (an `/oplog/stream`
    subscriber, a wrist calibration collecting) each headset frame's line as received (6 KB with body tracking: no
    re-encoding), each datagram and each hint record. The operator stream keeps the in-process order.
  - shared memory: `live` (client state, armed, tier, engaged hands, pairing, operator input, the latch's X flag;
    written when it changes: haptics, sim aids, episodes, the watchdog), `snap` (the control side of `/state` and the
    teleop config; 20 Hz for 3 s after a `/state` read, else 1 Hz, and after every command), `wbc` (the newest WBC
    row, 100 Hz: haptics' limits, the ghost, the sim reset's `est_reset`), `rows` (the 20 Hz rows).
- **Failures.** The control process writes a heartbeat every loop iteration (≤ 20 ms). Missing for 1 s: an error
  event and `/state process.control.stalled` (the WBC already disarmed on stale input). Missing for 5 s it is killed;
  gone (killed or exited): teleop is stopped here (the episode aborted, `teleop_stop` with `control process lost`,
  the recorder stopped) and the WBC let go with the lease token the start returned (`POST /disable`, `DELETE
  /lease`), then a new control process is started (1 s later; at most 5 in 60 s, then `process.control.fault` until
  the node restarts). Start teleop again. The e-stop goes from the server process to the arm, the swerve and the WBC
  directly: it works with the control process gone. The server process gone: the control process stops teleop
  (disable, release) and ends.
- **`/state`** keeps its shape (the snapshot's parts where they were); added in both modes: `timing` (the loop's:
  per step with frames the work and the oldest frame's age when its datagram left (arrival → sent: the input's delay
  through the node), `overruns` (age > 50 ms), `gaps` (no loop iteration for 100 ms), maxima since Start and the last
  10 s: `recent` with mean / p99 / max) and `process` (`mode`; `server` and `control`: `pid`, `cpu_pct` (% of one
  core over ≥ 1 s), `threads`; the control's `alive`, `heartbeat_age`, `stalled`, `snapshot_age`, `restarts`,
  `lost`, `fault`, `ipc` (the loop's IPC cost per iteration: `after_mean_us`, `after_cpu_mean_us`, `after_max_ms`,
  the snapshot's `snap_cpu_s` over `snap_writes`), `data` (queued, sent, batches, dropped); the server's
  `event_lag_ms` (an event's delay through the channel), `pump_max_ms`, `data` (frames, records, messages)). `diag`
  and `realtime` are the control process's.
- **Measured on the Mac** (M-series, macOS, fake WBC and a 72 Hz fake headset with body tracking, 5.9 KB frames, a
  page reading `/state` at 1 Hz; `ps` CPU, % of one core): thread: 7.7 % released, 18.6 % engaged, 25.8 % engaged
  with an `/oplog/stream` subscriber; process: server 1.3 % + control 9.9 % released, 1.7 % + 19 % engaged, 5 % +
  16–19 % engaged with a subscriber. The loop's step (0.5–1.5 ms) and the frame age at send (~2 ms mean, ~3.5 ms p99)
  are the same in both modes. The IPC: a command's round trip 0.06 ms, an event's delay 0.4–0.5 ms, ~0.1 ms of the
  loop thread's CPU per iteration (the snapshot ~0.2 ms each at 20 Hz while read). The Pi is to be measured with
  `/state` `timing` and `process`.

**Tiered recovery** (tools/quest_teleop/README.md, "Hold and re-grip"). A transient dropout (stale, late or slow
input, a gap, an unfocused frame, the left controller briefly off, the WBC rows stale, the WBC's own short dropout:
a tick overrun, its `hold_timeout`, an unusable estimator pose) **holds**: the robot holds as on a disarm, the
armed line shows `HOLD — <cause>: release and re-grip to resume` (or `waiting for it to clear (t / 2.0 s)`), and once
the cause has cleared **a release and re-grip resumes with no Y** (a new `arm_seq`; the WBC's latch and its
`arm_target_pos/rot` check are unchanged). A reconnect of the same headset session (the reader reopens a connection
silent for 1 s: a Wi-Fi blackout) is a gap, and the episode goes on through it. Longer than `--resume-grace`, or
serious (a new headset session, an estimator reset or pose jump, the WBC disabled or in a fault, any other WBC disarm reason): `DISARMED — press Y`.
X, the e-stop, Stop and a sim reset are deliberate: never resumed. The page's **re-grip resume** row: On / Off, the
grace window, and one toggle per transient class (`input_stale`, `input_late`, `input_gap`, `input_invalid`,
`left_inactive`, `wbc_stale`, `wbc_disarm`, `no_command`; off: that cause disarms as before); `POST /resume`
(`enabled`, `grace_s`, `hold_max_s`, `classes`), applied at once. The operator stream's `tier` column: 0 disarmed, 1
hold, 2 armed.

**Stick tether** (off by default since 2026-11-26, the stick ramp instead; `--tether`, the page's "Stick tether" toggle, `POST /tether/{on|off}`; from the next
grip). Engaged, the stick offset leads the WBC's commanded base by at most 5 cm / 0.1 rad (zero while the base brakes
from the stick, frozen without a fresh WBC row), and the arm keeps the commanded base's heading for the stick's yaw,
so the arm does not reach ahead while the base accelerates and does not swing back when it brakes. The base hint's
velocity is still the raw stick. Walking's lead is unchanged. `/state`: `config.tether`; `teleop.tether` (engaged,
on): `xy`, `yaw` (`idle` / `active` / `braking`), `lead_m`, `lead_rad` (the stick's share of the lead).
tools/quest_teleop/body_frozen.py, "The stick tether".

**EE twist source** (`slope` by default; the page's "EE twist" row, `POST /twist_source/{slope|native}`; from the next
grip). The twist each engaged target carries (ik_wbc's velocity reference, the WBC's feedforward): `slope`, the
60 ms fit of the target (about 30 ms behind); `native`, the controllers' own velocity (headset telemetry with the
`linear_velocity` / `angular_velocity` hand fields) mapped like the pose, the slope for any frame without it.
`/state`: `config.twist_source`; `teleop.twist` (`selected`, `engaged_source`, engaged frames per source `native` /
`slope`, `fallback` reasons: `absent`, `inactive`, `invalid`, `malformed`, `glitch`); `headset.velocity`
(`sent`: the newest frame has the fields; `frames`: how many did). tools/quest_teleop/README.md, "The EE twist's
source".

**Top speed and the WBC caps.** `--max-speed` / `--max-omega` (or `POST /top_speed {"max_speed", "max_omega"}`,
the page's **top speed** row) set the sticks' full deflection (the native 0.45 m/s / 0.8 rad/s rescaled; the left
stick clamped to a circle) and the base hint's velocity clamp. Start asserts them as the WBC's `max_speed` /
`max_omega` (`POST /config`, after the lease and before the enable, while the base is still) and remembers the
values they replaced; Stop (any stop: requested, e-stop, auto-stop, a refused start) restores those after the
disable and before the release, so the next lease holder gets the WBC as it was. A cap someone else changed
meanwhile (`POST /config` needs no lease) is left as theirs. Changed while running, the WBC takes the new caps only
while the base is still (disarm with X first: otherwise 409 and nothing changes); stopped, they apply at the next
Start. `/state`'s `teleop.wbc_caps` shows what is asserted and what it replaced. Not covered: a node killed
without a stop leaves the caps asserted (the lease lapses, the caps stay); `wheel_speed`, `max_accel` stay the
WBC's own (a `wheel_speed` below the top speed caps the command first).

Registered in `frontend/nodes.yaml` (the robot, `--ar :80`) and `nodes/sim/stack_nodes.yaml` (the sim stack,
`--ar :8080 --sim sim`), instance `quest_teleop`; in the sim stack it is not in the launcher's default list: Start it
from its tile. The landing page's **Tools** section lists **Quest teleop** (`frontend/tools/quest_teleop.html`, a link to
this node's page). Starting the node moves nothing.

## The controller (qp_wbc or ik_wbc)

Teleop drives one of two nodes with the same client contract: the **QP WBC** (`--wbc`, default `qp_wbc`) or **ik_wbc**
(the split IK teleop, instance `ik_wbc`, docs/ik_wbc.md). Chosen on the page (**controller**: Auto / QP WBC / IK
WBC) or `POST /controller {"use": "auto" | "qp_wbc" | "ik_wbc"}`; never a flag. The names before 2026-12 (`wbc`,
`ik_teleop`) map to these: in the request, the saved choice and recorded episodes (`collect.episodes.controller_name`).

- **auto** (the default at node start): the one running (its node answers `GET /state`: its socket, else the
  landing page's proxy; probed by the 1 Hz poll and at each Start / choice). Both running: the last explicit choice,
  else `qp_wbc`; none: `qp_wbc` (Start then says why). An explicit choice is persisted (`<data dir>/controller.json`,
  `{"last": ...}`); the selector itself starts at auto.
- **Stopped**: the next Start uses it (resolved at Start; the stream, the poll, the e-stop and the failsafe follow).
- **Running**: a different controller is switched to at once, **only while disarmed and outside an episode**:
  refused with the reason (409) while armed or holding ("disarm first (X)"), during an episode or a sim reset, or when
  the other does not answer. The switch (on the teleop's own path: the control process with `--control process`):
  the client steps no more; the one in force disabled, its caps restored, its lease released (`close_wbc`: its arm
  and swerve leases go with its disable); the other opened (`open_wbc`: lease, caps, hints, enable, session, the
  hand mapping from its slots) with a new client, **disarmed**: Y arms as usual. If the other refuses, the old one is
  reopened (409 "still on ..."; the choice is not taken); if that fails too, teleop stops. One `controller` event
  (`from`, `to`, `session`, `transport`, `mapping`). Recording goes on (no sim reset).
- `/state.controller`: `in_force` (running) / `next` (stopped) with `why`, `use`, `last_choice`, `available` (name →
  answers), `instances`, `switching`, `switchable` (running: why a switch is refused now, else null).
  `config.wbc` is the instance in force; `config.controllers` both.
- Recorded: `teleop_start` names `controller` (and `controller_why`); each `episode_start` and `/state.episode` name
  the `controller`, kept in the collect episode index (`episodes.jsonl`).

## The page

- **Teleop: Start / Stop.** Start = `teleop.open_wbc`: the WBC lease (holder `quest_teleop node`), the session
  hints (base `locked`), `POST /enable` (the WBC takes the arm and swerve leases), `POST /session`. **Start is not
  live**: nothing moves until **Y** (left controller) arms; X disarms and disables (the session stays open; Y
  re-enables). The rules are the client's (tools/quest_teleop/README.md, "Arming: Y and X"). Armed, one target
  datagram per batch of headset frames; disarmed, keep-alives with `armed: false`; to the WBC's **unix socket**
  (`qp_wbc.target.sock` / `ik_wbc.target.sock`; UDP only when no unix socket exists on this machine). A refusal shows
  the WBC's reason and gives the lease back. Stop = stop sending, `POST /disable`, release. The armed line: ARMED (press n) or disarmed
  with the reason. The client state: released, engaged, needs release, stale, refused (an engagement refused, e.g.
  no fresh WBC state), with the last reason. `POST /start` stays unauthenticated for now (postponed by the owner).
- **Headset: Quest up / Quest down** run `quest_ctl` up / down on the headset over this machine's `ssh` (one at a
  time, under `--ctl-timeout`; the output appears under the buttons). Up: ssh reachability, update if behind,
  `quest run --no-viewer --scheme=body-frozen [--ar=URL]`, wait for the stream. Down: `quest stop`. **Quest up is
  never run automatically** (starting XR on a headset nobody wears blanks it): only the button. Link health: stream
  connection, frames/s, age, the latency (over the session's best) and the 0.5 s rate (stale and why), focus, the
  **headset battery** (`87%, plugged, 35 C` from the telemetry's `device` block; "not reported" on older headset
  builds), XR session state, session id and scheme, a 30 s rate plot.
- **Headset path** (without `--quest`): before each quest up / down, `quest_ctl.select_route`: the ssh host's
  `HostName` (Tailscale) first, else the headset's LAN address (recorded at every quest up / down from the
  runtime's `LAN:` status line, then mDNS), each by a 1 s TCP connect to port 8022; ssh over a LAN path keeps the
  alias's user, key, port and host-key entry (tools/quest_teleop/README.md, "The path"). The stream reader and the AR
  view follow the chosen address (an event; `warn` for a LAN path). The stream not connected for 10 s
  (`ROUTE_RETRY_S`) and no quest command running: the 1 Hz poll looks again, every 10 s while it stays down, so a
  Tailscale outage moves the stream to the LAN without a quest up (the AR view's URL moves at the next quest up).
  `/state` `ctl.route` (`path`: tailscale / configured / lan, `address`, `via`, `reachable`, `hostkey_alias`,
  `tried`) and `ctl.lan` (the recorded LAN address and mDNS name); the page's stream row names the path. In process
  mode the control process's reader is moved by a command (`stream_host`); a restart keeps the address. Needs the
  runtime's LAN listener (quest_dev 1.7.2, `quest_setup.py --lan`; docs/quest_setup.md "Without internet").
- **E-STOP** (the shared button, `POST /estop`): posted to the **arm's, the swerve's and the WBC's** `/estop`
  directly and **in parallel** (one thread each: a slow or dead one never delays the others; each latches and
  coasts), then teleop stops. `latched` in the reply = any latched; `targets` per node. Clear the latches on the
  WBC, arm and swerve pages (this node has no latch of its own; it shows the WBC's).

### Stop paths

| Trigger | Path | Arm | Base | Gripper |
| --- | --- | --- | --- | --- |
| X (left controller) | `armed: false`, WBC `POST /disable` (session open) | floats (gravity compensation) | coasts | damping |
| Stale / late / slow / unfocused input, a discontinuity, the left controller off | `armed: false` (WBC disarm); transient: hold, a re-grip resumes | held at its commanded joints | brakes to zero within its rate limit, held | keeps its goal |
| A WBC-side disarm (late tick, estimator reset, arm pause, fault, `POST /disarm`) | the WBC's latch | held | brakes to zero (a lost base coasts) | keeps its goal |
| Stop (page) | WBC `POST /disable`, lease released | floats | coasts | damping |
| E-STOP (page) | arm(s), swerve, WBC `/estop` in parallel (targets: "Hands and arms"); teleop stops | latched, off | latched, coasts (no braking command) | off |
- **Episode:** the open episode (id, time), or resetting / none; the task (`POST /task`), the last episode's
  outcome (kept / aborted: reason), kept / aborted counts, the last event (seq, kind, episode, button or reason), the
  event log (on disk or memory only, seq, lost lines and write errors if any) and why the last A was refused.
- **Hands:** per hand, the clutch (ring outline; thick when engaged) and the trigger (gripper) position.
- **Operator:** the profile (applies at Start; in force / pending), its offsets and source; Calibrate (method,
  hand, seconds), the result per hand, save as a name. Below: "Operator profiles".
- **WBC:** limited or not and by what (reach, manipulability, joint limit, ...), state, base mode, lease holder,
  stream age, dropped datagrams.
- **Top-down** (world frame, x up, centred on the base): the base footprint and heading, the base hint (dashed:
  pose + heading), the commanded EE (circle) and the WBC's EE target (cross), and while engaged the operator's head
  mapped through the frozen frames (the base pose at engagement + the head's travel and turn).

Teleop runs in the node, not in the page: closing the page does not stop it. The headset is the dead-man: stale,
late, slow, unfocused or invalid input disarms (README, "Arming: Y and X"). The node also stops teleop itself when
the WBC faults, e-stops, is disabled by anything but our own X, its lease is no longer ours, or its stream is gone
for 2 s.

## Episodes

The controller buttons of docs/plans/data_collection_v1.md ("Decided"), on the right controller. The node only says
what happens, as events (below); **recording is the client-side script's job** (it reads the operator stream and
the event log; the Pi records nothing else).

- **A** (`hands.right.buttons.primary`) = start an episode. A deliberate press, as Y's: A seen released in a valid
  frame first, then held for 3 consecutive fresh valid frames; one action per press. A frame that is not valid
  (unfocused, a discontinuity, the right controller inactive) or not fresh spoils it: a press made or held during
  focus loss never counts. **Armed only**: A while disarmed or disabled (or during a sim reset) is refused: a
  `button` event with `action: "refused"` and the `reason`. A while an episode is open: `episode_stop` (kept) for it,
  then the next `episode_start`, in that order.
- **B tap** (`hands.right.buttons.secondary`, at least 3 fresh valid frames, released < 2 s after it went down) =
  stop the episode and keep it. B held 2 s: the headset stops its telemetry; the open episode is aborted (`b_hold`).
- **Aborts** (`episode_abort`, `reason` a code, `why` the text): `x` (X), `disarm` (any disarm: the WBC's latch, stale
  input, a discontinuity, ...), `disabled` (the WBC disabled by anything), `estop` (ours or seen latched on the WBC),
  `fault` (the WBC's stream or `/state`), `stale` (staleness / latency / rate), `telemetry_loss` (the headset stream
  closed), `b_hold`, `teleop_stop` (Stop, the watchdog, an error, the node shutting down), `reset` (the sim reset
  failed or timed out). Aborted episodes are kept by the script (training filters on the reason).
  **A hold keeps the episode** (the re-grip resume tiers): a transient dropout the latch holds through (`held`) does
  not abort, nor does its `stale` event; the episode goes on through the hold and the resume. A hold that escalates
  (`escalated`: past the grace window, or serious) aborts it as `disarm`. With `--no-resume` (or the class off),
  every dropout aborts as before (`stale` / `disarm`). Training can cut the held stretches from the `held` /
  `resumed` events.
- **The sim** (`--sim sim` in the sim stack): A first resets the world, one press for the operator: disarm (sent at
  once; Y presses are refused until the sequence ends) -> WBC `POST /disable` (arm and swerve disabled, the
  joint-channel session closed) -> `POST /scene/reset` on the sim (`sim_reset` with its `reset_seq`) -> wait for the
  estimator's reset in the WBC stream (`est_reset` changed, within `--reset-timeout`) -> WBC `POST /enable` (re-seeded
  from the measured joints) -> `episode_start`. The WBC ends **enabled and disarmed**: the operator arms with Y as
  always. **Nothing in the node ever arms**; the robot is never enabled across the jump. A timeout or failure aborts
  the pending episode (`reset`, its id in `episode`) and leaves the WBC disabled (Y enables and arms, as after X); X,
  an e-stop, a fault, stale input, a B tap or stopping teleop during the sequence cancel it the same way (an enable
  already made is undone). On the robot (no `--sim`) A starts the episode at once, armed.
- **Sim aids** (`--sim`; `nodes/quest_teleop/sim_aids.py`, the page's sim row, `POST /sim/ghost/{on|off}`,
  `POST /sim/auto_pause/{on|off}`, `/state` `sim_aids`):
  - **Goal ghost** (on; `--no-ghost`): the gripper drawn at the WBC's target, coloured by target − measured
    (green, yellow at half, red from 5 cm or 20°), see-through. Posted to the sim relative to the measured end
    link (tcp · meas⁻¹ · tgt · tcp⁻¹), so estimator drift cancels; hidden while there is no target.
  - **Auto pause** (off; `--auto-pause`): sim time stops while the operator is neither clutched nor touching a
    stick for 0.25 s, and runs again at the next grip or stick. Only while teleop runs, never during an episode's
    sim reset (it waits on the estimator); the node only resumes what it paused. Events `sim_pause` / `sim_resume`
    mark the frozen spans for recordings. Measured: 4 s paused leaves the WBC enabled, the estimator healthy and the
    arm servoing.
- **Headset (not yet changed):** in body-frozen mode the headset still realigns on A (a new operator-frame revision:
  a discontinuity, which disarms and spoils the press). The plan's *headset* change (A no longer realigns in
  body-frozen mode) is needed before A starts episodes on the real headset.

### Event log

Every event is one line (the contract): `{"seq", "t" (this machine's monotonic s), "wall" (unix s), "kind",
"episode" (the open episode's id or null), "detail"}`. Kinds and details: `button` (`button` A/B/X/Y, `pressed`;
raw edges in valid frames, plus a refused A: `action`, `reason`), `armed` (`arm_seq`), `disarmed` (`reason`),
`enabled` (`by`), `disabled` (`reason`), `episode_start` (`task`, `controller`), `episode_stop`, `episode_abort` (`reason`, `why`),
`estop` (`reason`, `source`), `fault` (`reason`), `hold` (`reason`: the WBC's hold reason when it changes),
`stale` (`reason`: staleness / latency / rate; `why`), the tiered recovery's `held` (`reason`, `class`, `cue`: a
transient put the client in the hold; not the WBC's `hold` above), `resumed` (`arm_seq`, `hand`, `after_s`, `cause`,
`class`: a re-grip resumed it), `resume_refused` (`arm_seq`, `cause`, `refusals`: the WBC refused the resume; still
holding), `escalated` (`reason`, `cause`, `class`, `cue`: the hold became a disarm, Y re-arms), `y_refused` (`reason`:
a Y press that did not arm, e.g. input not fresh, a grip pressed, the WBC's state stale; also felt), `teleop_start` (`session`, `transport`, `controller`, ...), `controller` (`from`, `to`, `session`, `transport`,
`mapping`: a switch, "The controller"), `teleop_stop`
(`reason`), `sim_reset` (`reset_seq`), `sim_pause` / `sim_resume` (auto pause: `reason`). Episode ids `YYYYMMDD-NNNN` (a counter per local day).

One append-only file per local day, `<data dir>/events-YYYYMMDD.jsonl`; each line is flushed and fsynced as it is
written. `seq` is gap-free for the node's life and continues across restarts (the newest file's last line is read
at start; a line cut by a crash is skipped and the next starts on its own line); so does the day's episode counter.
Over the cap (`--log-cap-mb`) the oldest files are deleted (never the one being written). Writing is off the teleop
loop: `emit` numbers the line, hands it to the operator stream and queues it for a writer thread; a full queue (10000
lines) or a failed write (3 attempts) is counted in `/state.eventlog` (`dropped`, `write_errors`, `last_error`) and
logged, never silent; the node writes the queue out before it exits.

### Operator stream

`GET /oplog/stream` (`?max_records=5000`): node-protocol records (docs/nodes.md, "Streams"), JSON header, no
payload, in order of occurrence: `headset` (`t_rx`: arrival, this machine's monotonic clock; `frame`: the raw
`teleop.quest_state.v1` record; every frame, teleop running or not), `sent` (`t_send`, `datagram`: exactly what went
to the WBC), `event` (the event line, its fields flat in the header). A `ping` first and after 1 s idle. A subscriber
more than `max_records` behind loses the oldest records and the next record carries `dropped` (as the rows streams);
publishing never blocks the teleop loop. Lost events are in the log: `GET /eventlog?since_seq=N`.

## Recording in the sim (`--record`)

In a sim stack (`--sim`), Start also starts the collect script and Stop (any stop: the button, an auto-stop, a fault,
the node shutting down) ends it: every teleop run becomes a session under `--record DIR` (default `~/data/sim`),
with the sim's rigid scene; `--no-record` turns it off. Details, the design and the files: docs/collect.md, "Sim
teleop records itself". `/state` `recording`: `enabled`, `active`, `dir`, `pid`, `exit_code`, `error`, the
streams (connected, rate, records, gaps), episodes and scenes saved; the page's Episode card shows it.

## Operator profiles: the wrist point (`--operator NAME`)

The teleop reads each controller at the operator's **wrist**, not at the OpenXR grip origin (inside the fist):
`p = p_grip + R_grip r`, a fixed offset `r` per physical hand in the grip frame (x right, y up, z back), so turning
the wrist turns the robot's hand about its TCP (the wrist centre) without translating it. Fixed for a whole run
(chosen at Start) and per engagement; mirror pairing keeps each hand's own offset; engaging never moves the robot.
tools/quest_teleop/wrist.py, body_frozen.py "The wrist point".

- **Profiles.** `default` (built in, for every robot: left (−43, 44, 21) mm, right (43, 44, 21) mm, the mean of two
  sim sessions' body-tracking wrist in the grip frame, mirrored in x; wrist.py has the derivation), `none` (built in:
  r = 0, the mapping before 2026-11-28, for comparison), and named ones in the admin file
  `~/.config/robot_utils/quest_operators.yaml` (`$XDG_CONFIG_HOME`):
  `operators: {alice: {left: [x, y, z], right: [x, y, z], source: ..., date: ...}}`. Validated at each read (name
  `[A-Za-z0-9_.-]`, 1-40; 3 finite numbers, |r| ≤ 0.15 m): an invalid entry is listed in `errors`, never applied.
  Read when listed and at each Start; written only by a calibration's save.
- **Selection.** `--operator NAME` (default `default`), the page's Operator card, `POST /operator/{name}` (404
  unknown). It applies at the **next teleop Start**, never to a running teleop (`pending` until then). A selected
  profile made invalid in the file refuses the Start with the reason.
- **Recorded.** `/state` `config.operator` (selected), `teleop.operator` (in force: name, left, right, source,
  date); the `teleop_start` event's `operator` (in the event log, the operator stream and so every recording), so
  a recording can be re-derived with other offsets from its raw controller poses.
- **Calibration** (wrist.py has the math and the thresholds), saved as a profile; a hand not calibrated keeps the
  profile's offset, else the default's (its `source` says which):
  - **pivot**: rest the elbow, keep the forearm still, turn the wrist (pitch, yaw, roll) for ~10 s. The point fixed
    in the grip frame and in the room, least squares. Refused under 100 frames, a second rotation spread under 11°
    (turned about one axis only), a residual over 15 mm RMS (the forearm moved), or |r| > 0.15 m.
  - **body**: the median of the body tracker's wrist joint in the grip frame over frames where it and the
    controller are tracked (needs `--body`). Refused under 30 such frames (with controllers in hand the runtime
    usually infers the wrist: 12 of 14 recorded sessions never had it tracked) or a spread over 10 mm.
  - **Live**: the Operator card's Calibrate (method, hand, seconds), `POST /calibrate {"method", "hand",
    "seconds"}` collects the next N s of headset frames (teleop running or not; release the grip first), then
    solves; `GET /calibrate` (also `/state` `calibration`): state, countdown, per hand the offset with its metrics
    or why it was refused; `POST /calibrate/save {"name"}`; `POST /calibrate/cancel`.
  - **Offline** from a recorded session:
    `python -m robot_utils.nodes.quest_teleop.wrist_calib SESSION [--t0 S --t1 S] --method body|pivot
    --hand left|right|both [--save NAME]` (seconds from the operator stream's first record).
- **CLI client.** `tools/quest_teleop/teleop.py --operator NAME` (the same profiles; built-ins only without
  robot_utils).

## Hands and arms: from the WBC

The node knows no robot. **Each Start** reads the WBC's `/state` (`slots`: per arm slot its node, `side`, `empty`;
the base slot; `robot`; docs/wbc.md "Slots") and maps the hands (tools/quest_teleop/hands.py):

- the active arms (slots not empty) by `side` (the profile's: left / right); a lone arm without one (the reBot's
  `arm`) is a right arm; two without: the first left, the last right;
- **one active arm**: the hand on its side drives it (one-hand teleop: the OpenArm bench's `arm_left` alone = the left
  hand); **two**: two-hand teleop, each hand its side's arm;
- **mirror pairing is forced off with one active arm**, whatever `--mirror` or the page says (the configured mode is
  kept for a later Start with two arms; one event per Start says so; `/state` `config.mapping.mirror_forced_off`);
- **no base** (the base slot empty): the sticks do nothing and head walking is off for the run (the arm follows the
  hand in the room; the WBC holds the base at zero anyway, and its base hints are accepted and ignored: no errors, no
  event per frame); one event per Start;
- **overrides** `--hand` / `--ee` / `--hands left=EE,right=EE` replace the derived mapping (e.g. `--hand right`: a lone
  left arm by the right hand; `--hand left` on two arms: one-hand teleop on the left arm). An override naming an EE
  the WBC does not have active refuses the Start (409 `hand mapping: --ee names arm_right: not an active arm of the
  WBC (active: arm_left; empty slots: arm_right)`), the lease released, nothing changed.

`/state` `config.mapping`: `source` (`wbc` / `override`), `hands` (hand -> EE), `mirror`, `mirror_configured`,
`mirror_forced_off`, `robot`, `base`, `running`; stopped, it previews what the next Start would derive from the last
read (the 1 Hz poll), with `error` for a refusing override. `config.hand`, `config.hands`, `config.active_ees` show the
mapping in force; Stop restores the configured mode. The page's Teleop card shows the line. The slots change only
while the WBC is disabled: a Y enable (after X) checks that the active EEs are still the run's, and refuses with `the
WBC's arm slots changed ...: stop and start teleop` otherwise. A WBC without `slots` in `/state` (older): the
configured mapping (the override, else the right hand on `arm`), fitted to its `ees` if any (`teleop.fit_hands`).

Two hands: each trigger is its own arm's gripper; a released arm rides with the base; a hand that is not tracked
only rides. The base: no hand engaged, the sticks; one engaged, that hand's engagement (as with one hand); both
engaged, the hand that engaged first keeps the base until it releases, then the other's engagement takes over (it
tracked the same head and stick motion, each tethered to the same commanded base, so it continues from where the base
is). The page labels each hand's arm (and which drives the base); `/state` `teleop.hands` per hand. Dry run: `python
tools/quest_teleop/fake_headset.py --port 9396 --scenario two_hands` and the sim stack's `--quest 127.0.0.1:9396`.
tools/quest_teleop/body_frozen.py (`MultiCore`).

**The e-stop's direct targets** (besides the WBC, which fans out to its own arm and swerve): `--arm` / `--swerve` if
given; else the WBC's active arm nodes and its base slot's swerve (none when empty), from the last read of its slots
(Start and the 1 Hz poll), so a dead WBC still gets its arms and swerve e-stopped directly once it was read; never
read since the node started: the arm nodes (`<instance>.joint.sock`) and the swerve whose sockets are on this machine.
`/state` `config.arm`, `config.swerve`, `config.estop_targets` (where they come from).

**The recording's robot** (sim, `--record`): the WBC's `robot` at each Start (collect's default streams per arm).

`--robot` is deprecated and ignored (a warning; accepted so older registries start); the sim stack no longer passes it.

### Mirror pairing (`--mirror off|auto|straight|mirror`)

Which arm each hand drives, decided when the first hand engages from all released and locked until both release:
`off` and `straight` = the mapping above; `mirror` = swapped (the operator's left hand drives the robot's right
arm); `auto` (the node's default) = mirrored when the operator's and the robot's headings are more than 90° apart (the
robot faces the operator). Only the pairing changes: the EE motions, the clutch and the riding are as above, and the trigger
follows the paired arm. The page's "pairing" row switches it while no hand is engaged (`POST /mirror/{mode}`, 409
while one is; with one active arm it only sets the configured mode, in force off: `forced_off`); `/state` `config.mirror` and `teleop.pairing` (`mode`, `pairing`, `hands`, `locked`, per arm
`mirror`, the last `decision`); a `pairing` event per decision. Dry run: `--scenario mirror`.
body_frozen.py "Mirror pairing".

## The AR view (`--ar`)

Quest up passes `--ar=<URL>` so the headset's robot AR view opens the frontend that serves this node's robot.
`:PORT` (the default form) means this machine's address **on the route to the headset** at that port
(`quest_ctl.resolve_ar`: a UDP connect toward the headset picks the source address; nothing is sent): the Tailscale
address when the headset is reached over Tailscale, the LAN address on a LAN path ("Headset path"). Defaults per environment come
from the registry: `:80` on the robot (its nginx frontend), `:8080` in the sim stack (its landing page; start the
stack with `--host 0.0.0.0`, or the headset cannot reach it). `host[:port]` or a full URL is used as given; `off`
passes none. With no route to the headset the AR view is left off (said in the output).

## Body tracking (`--body`)

The headset can forward Meta body tracking: shoulders, elbows, spine and head (and legs, with the full-body joint
set). It sends every tracked joint's LOCAL pose and flags, the joint set, confidence and fidelity, as a `body`
block in each frame. The block is quest_env BODY_TRACKING.md, schema `teleop.quest_body.v1`.

`--body off|core|all` (default `core`) makes quest up run the headset's telemetry with `--body=core|all`. It needs
quest_env with body tracking and runtime 1.7.0 with the permission granted (docs/quest_setup.md); a quest_env without
it rejects the option, and quest up then starts the telemetry without body tracking (logged), so the default is safe
on any headset.

The reader parses and validates the block (`tools/quest_teleop/body.py`). Only the base hint's source (`chest`,
`hips`; the base hint source defaults to `head`) and the elbow-swivel hint (on by default) use it: otherwise the commands are identical
with or without it (`test_quest_body.py`, `test_quest_swivel.py`). A malformed block is counted and dropped; its
frame is used as before.

- `/state` `headset.body`:
  - `present`: a valid block in the last second;
  - `age`, `frames`;
  - `available`, or `reason` when the headset has no tracker;
  - `active`, `joint_set`, `sent`, `valid`, `tracked`, `confidence`, `fidelity`, `fidelity_requested`,
    `skeleton_changed_count`;
  - `bad` and `last_error`: malformed blocks.
- The page's headset link shows a "body" line.
- The operator stream records the block with the rest of the frame, so recordings and replays have it.
- `config.body` is the setting.

Use `body.parse_body(frame)` to read it. `Body.joint("left_elbow")` returns `(p, q_xyzw, flags)` in LOCAL. The
elbow is OpenXR's "arm lower" joint (ids 11 and 16).

### The base hint's source (`--hint-source head|chest|hips`)

While engaged, the base hint follows the headset by default (`head`). With body tracking it can follow the chest or
the pelvis (`hips`) instead, smoothed, and falling back to the headset when the body is not usable. The rules are
in tools/quest_teleop/README.md, "The base hint's source". It applies to the robot and the sim alike, from the next
grip.

- **Settings.** `--hint-tau`, `--hint-deadband M RAD` and `--hint-min-confidence`.
- **Page.** "base follows Head / Chest / Hips", with the source in force and the body's confidence.
- **API.** `POST /hint_source/{head|chest|hips}`.
- **`/state`.** `config.hint_source`, and `teleop.hint`:
  - `selected`;
  - `engaged_source` (this engagement's);
  - `in_force` (`head` while falling back, null when lost);
  - `confidence`;
  - `why_not` (why the selected body source is unusable);
  - `switches`.
- **Operator stream.** While teleop runs, a `hint` record per valid headset frame holds all three candidates (head,
  chest, hips), raw and smoothed, whichever source is selected.
- **Analysis.** `tools/quest_teleop/hint_analysis.py <recording>` reports jitter at rest, filter lag and head-vs-body
  yaw divergence.

### The elbow-swivel hint (`--elbow-hint`)

Teleop's half of a relative elbow-swivel hint: **input and UI only**. Per engaged hand, the target datagram's
paired EE carries a `swivel` object; the WBC fades, smooths and anchors it to the robot's arm (none of that here).
tools/quest_teleop/swivel.py has the rules.

```json
"ees": {"arm_right": {"frame": "world", "pos": [...], "quat": [...], "swivel": {"seq": 812345671, "dpsi": 0.31, "elbow": 2.05, "conf": 0.9}}}
```

| Field | Meaning |
|---|---|
| `seq` | new on every engagement of the hand paired to this EE: strictly increasing per client, seeded from the clock in ms (not the headset's per-hand `engagement_id`, which restarts with each XR session and repeats across hands) |
| `dpsi` | rad: the operator's swivel change since that engagement, **positive = the elbow moving out** (away from the body) for either arm: the right-handed angle about the shoulder → wrist axis × +1 (left arm) / −1 (right arm), the WBC's convention (`wbc/swivel_geom.py`). So out maps to out in either pairing: mirrored, the operator's left elbow out drives the robot's right elbow out (its mirror image), no extra sign |
| `elbow` | rad: the operator's upper-arm–forearm angle, π = straight |
| `conf` | 0..1: the body's confidence × 0.5 per joint (of the three) whose position is valid but not tracked |

- **The joints.** The shoulder is `<side>_arm_upper` (the shoulder centre; `shoulder` and `scapula` are on the
  trunk), the elbow `<side>_arm_lower`, the wrist the body's own `<side>_hand_wrist` (not the controller shifted to
  the wrist: one solver and one sample time, so a body lag cannot read as a swivel).
- **The swivel change.** The elbow's rotation about the shoulder → wrist axis (right-handed), summed frame by frame
  by parallel transport since the engagement. There is no fixed reference direction, so an arm hanging or raised
  vertically swivels like any other. While the arm is nearly straight (the elbow within 2 cm of the axis) or the
  joints are not valid, `dpsi` holds and the next defined frame continues from the last one.
- **Omitted** when the frame has no body block, an inactive one, or the arm's three joints are not position-valid;
  and on released arms.
- **Toggle.** On by default (`--no-elbow-hint` turns it off), the page's "elbow hint On / Off",
  `POST /elbow_hint/{on|off}`. On applies from each hand's next grip (the WBC anchors at a new `seq`), off at once. Off,
  the datagrams are exactly those without it. It needs body tracking (`--body`, default `core`): without it there is
  no input and nothing is sent; a 6-joint arm's WBC ignores the hint (it has no swivel).
- **`/state`.** `config.elbow_hint`, and `teleop.swivel` per EE (the pairing in force, while teleop runs): `hand`,
  `enabled`, `engaged`, `pending` (on, but this engagement started before), `sending`, `seq`,
  `valid` / `reason` (the input), `dpsi`, `elbow`, `conf`, `tracked` (of the three joints), `straight`, and the
  WBC's `robot_swivel` / `robot_swivel_w` when its stream has `<ee>_swivel` / `<ee>_swivel_w` (else null).
- **Page.** A line per arm under the toggle: the input (elbow angle and confidence, or why it is not valid), Δψ while
  engaged, sent / not sent, and the robot's swivel and the hint in force when the WBC publishes them.
- **Dry run.** `python tools/quest_teleop/fake_headset.py --port 9396 --body core --scenario elbow`: the right
  elbow swivels +0.6 rad, back to +0.2, a new grip, then -0.4 rad (`HeadsetState.elbow_swivel`).

### On-device check (not yet done)

The headset is worn on the neck, so Meta's body model sees a "head" about 25 cm low. Before the elbows are used,
check their quality:

1. Install runtime 1.7.0 and grant the permission. Start telemetry with `--body=all` (or `quest_up --body all`).
2. Record with `nc <quest>:9391 > body.jsonl` (or `collect`) while you do these motions, about 10 s each:
   1. arms relaxed at the sides;
   2. reaching forward at chest height;
   3. elbows out (chicken wings);
   4. elbows tucked in with the forearms forward;
   5. reaching overhead;
   6. **the pull-up pose**: hands above the head, elbows bent and pulled down to the sides;
   7. crossing in front of the body;
   8. walking with the controllers held.
3. For each motion, compute from the records:
   - `active` and `confidence`;
   - the fidelity;
   - the flags of joints 8–17 (shoulders, upper arms, elbows, wrist twists);
   - the elbow's distance to the controller (it should be about the forearm length, steady);
   - its position relative to the shoulder (the elbow should go where it visibly is).

   Run the same check once with the headset on the head as a reference.
4. Run `tools/quest_teleop/hint_analysis.py` on a recording of standing, reaching with a torso twist and walking.
   It compares how the head, chest and hips sources jitter and diverge before you choose one.
5. Look for the failure modes:
   - the elbows frozen or mirrored;
   - the flags dropping to 3 (inferred, not tracked): with controllers in hand this is normal for the arms (Meta infers
     them), so the hint's `conf` is the body confidence alone, not reduced per inferred joint;
   - confidence collapsing in the pull-up or overhead poses;
   - fidelity falling to low.

## Haptics (controller vibration)

`haptics.py`. The node turns its events and what the WBC and the arms report into **cues**, and serves the headset
the state to play, schema `teleop.quest_haptics.v1` (quest_env HAPTICS.md): per hand a list of **pulses**
(`id`, `group`, `amplitude` 0..1, `duration_s`, `frequency_hz` (0: the runtime's), `delay_s`, `age_s`) and a
continuous **level** (0..1, valid `ttl_s` = 0.5 s after the line arrives). Pulse ids increase for the node's life
(`epoch` names it): the headset plays each once. Pulses of the last 1 s are repeated in every line, so a reconnect
loses none; the headset skips one older than 0.5 s.

**Channel.** The headset holds one `GET /haptics?stream=1` open (chunked NDJSON through the frontend, like the AR
state stream; quest_env derives the URL from `--ar`: `<ar>/nodes/quest_teleop/haptics?stream=1`). The node writes a
line the moment a cue is made or a level changes, else a keepalive every 0.2 s while anything is on (the level's
TTL) and every 1 s idle (the headset reconnects after 2 s without a byte). So event -> buzz is the one-way network
time plus at most one XR frame (14 ms at 72 Hz): under the 50 ms target on a LAN or a direct Tailscale path (not
yet measured on the headset: `ack_ms` shows it, one frame period more than event -> buzz); a plain poll
would add half its period plus a TCP connect per request (the headset's HTTP client is one request per connection),
i.e. 50 Hz of connects for the same latency. `GET /haptics` (no `stream`) is one snapshot (debugging). The headset
acknowledges in its frames (`haptics`: `schema`, `epoch`, `last_id`, `connected`): `GET /haptics/info` `ack_ms` is
the round trip cue -> frame acknowledging it. Without `--ar` (or an older quest_env) there is no stream: `readers` 0.

**Cues** (`CUES`; the event kinds map through `EVENT_CUES`, a table: a new kind is one line):

| cue | from | pattern | default |
|---|---|---|---|
| armed | `armed` | one short (60 ms), both hands | on, 0.6 |
| disarmed | `disarmed`, `escalated` (a hold escalated to a disarm) | two short (60 ms, 80 ms apart) | on, 0.6 |
| held | `hold` (the WBC's; not its echo of a disarm), `held`, `resume_refused` | two short | on, 0.6 |
| resumed | `resumed` | one short | on, 0.6 |
| disabled | `disabled`, `estop` | one long (400 ms) | on, 0.8 |
| refused | `y_refused` (a Y press that did not arm; why: the event and the page) | three quick taps (30 ms) | on, 0.7 |
| contact | an arm's gripper closing on something: its force limit binding (`g_limiting`) or the jaws stalled short of the goal for 50 ms | one tap (40 ms) on the hand whose trigger drives that gripper | on, 0.5 |
| limit | the WBC's per-arm `<ee>_limited_by` (reach, manipulability, joint_limit; `limit_kinds`) while armed and that hand engaged; an older WBC: its global `limited_by` on every engaged hand | continuous, held 150 ms past the last limited row | off, 0.15 |
| grip | in contact | continuous, amplitude x max(0.3, `g_force / g_force_max`) | off, 0.3 |

Hands follow the pairing in force (mirror: the left hand drives the right arm, and feels its limit and its
gripper). A pulse cue does not repeat one of the same or higher priority (disabled > disarmed / held > armed /
resumed) on that hand within 200 ms: X (disarm + disable) is one long. `held`, `resumed`, `resume_refused` and
`escalated` are feat/teleop-resume's kinds; this node maps them already. The contact and grip cues read each arm
node's stream (30 Hz, only while one of them is on).

**Configuration.** The page's Haptics card: the master switch, each cue on / off and its amplitude, a Test button
per cue (plays it even when off; a level cue as a 1 s pulse). `POST /haptics/config {"enabled", "cues": {name:
{"enabled", "amplitude"}}, "limit_kinds"}` (422 on an unknown cue or kind); `POST /haptics/test {"cue", "hand":
"left|right|both"}`. Not persisted: a restart is back to the defaults. `/state` `haptics` = `GET /haptics/info`
(config, levels and their cue, the headset's block, `readers`, `ack_ms`, the arm streams, contact per arm, counts).

## API

| | |
|---|---|
| `GET /state` | `state` (client state), `error`, `timing` and `process` ("Processes"), `teleop` (with `armed`, `arm_seq`, `disarm_reason`, `disabled_by_x`, `tier`: `tier` armed / hold / disarmed, `why`, `hold` (`cause`, `class`, `since_s`, `cause_present_s`, `resumable`, `released`, `refusals`, `last_refused`), `resumes`, `config`; `input`: fresh, why, latency, rate), `headset` (with `battery`, `body`, `velocity`), `battery_pct`, `wbc` (echo of its `/state`, 1 Hz, with `armed`, `disarm_reason`, and stream age), `lease` (the WBC's), `estop` (the WBC's), `ctl` (the headset command: busy, rc, output lines), `config`, `latest` (row), `events` |
| `GET /events` | SSE of `/state` |
| `GET /fields`, `GET /stream` | rows every 50 ms: client state, sending, headset link (connected, rate, age, focus, XR state), per hand valid / engaged / gripper, engagements, targets sent, the WBC's state / base mode / limited / limited_by / row age, base pose, EE commanded / target / sent, base hint, head, stick offset; appended: `armed`, `wbc_armed`, `quest_latency`, `quest_rate_short`, `battery_pct` |
| `POST /start`, `POST /stop` | teleop (409 with the WBC's reason); Start is not live (Y arms) |
| `GET /controller`, `POST /controller {"use"}` | the controller (auto / qp_wbc / ik_wbc; "The controller"): 400 unknown, 409 with the reason when a switch is refused |
| `POST /resume {"enabled", "grace_s", "hold_max_s", "classes"}` | the tiered recovery (each field optional; 400 on an unknown class or a value out of range) |
| `POST /estop` | the arm, the swerve and the WBC in parallel; stops teleop |
| `POST /quest/up`, `POST /quest/down` | quest_ctl on the headset (409 while one runs) |
| `POST /mirror/{off\|auto\|straight\|mirror}` | the pairing mode (two hands; 409 while a hand is engaged; one active arm: configured only, forced off) |
| `POST /hint_source/{head\|chest\|hips}` | the base hint's source, from the next grip |
| `POST /elbow_hint/{on\|off}` | the elbow-swivel hint: on from each hand's next grip, off at once |
| `POST /tether/{on\|off}` | the stick tether, from the next grip |
| `POST /twist_source/{slope\|native}` | the EE twist's source, from the next grip (400 otherwise) |
| `GET /operators`, `POST /operator/{name}` | the operator profiles (`profiles`, `errors`, `file`, `selected`, `active`, `pending`); select one for the next Start (404 unknown) |
| `GET /calibrate`, `POST /calibrate {"method", "hand", "seconds"}`, `POST /calibrate/save {"name"}`, `POST /calibrate/cancel` | the live wrist calibration (above) |
| `POST /task {"text"}` | the task of the next episodes (in `/state.task` and each `episode_start`) |
| `GET /oplog/stream` | the operator stream (above) |
| `GET /eventlog?since_seq=N&limit=M` | JSON lines (`application/x-ndjson`) after N from the log files, at most M (default 1000): repeat from the last seq until fewer come back |
| `GET /eventlog/files` | `[{name, bytes, first_seq, last_seq}]` |
| `GET /haptics[?stream=1]` | the haptics state (`teleop.quest_haptics.v1`); `stream=1`: NDJSON lines, the headset's (above: "Haptics") |
| `GET /haptics/info`, `POST /haptics/config`, `POST /haptics/test` | the cues' config, levels, ack and counters; change them; play one |

`/state` also has `controller` ("The controller"), `episode` (the open one: `{id, task, t_start, start_seq,
controller}`, else null; the contract), `episodes`
(state idle / resetting / recording, pending id, task, last outcome, counts, the last refusal), `task`,
`last_event`, `eventlog` (dir, seq, written_seq, queued, dropped, write_errors, last_error, bytes, cap_bytes,
pruned) and `oplog` (subscribers, records per type).

## Storage

Only the event log (above; events, never frames) and the last controller choice (`controller.json`) under
`--data-dir`, a deliberate small exception like
agent_interface's transcripts: no recording of its own (the client-side script records the streams, docs/nodes.md;
in a sim stack the node runs that script as a child process, `--record`), no state files; log lines go to stderr (the journal under systemd). Constructed without a `data_dir` (tests, library use) the
event log stays in memory. Tested: start, teleop,
stop, e-stop and both headset commands leave the node's working directory and `$HOME` empty.

## Setting up a machine

- **ssh to the headset:** `Host quest` in the user's `~/.ssh/config` (HostName, `Port 8022`, the key) with the key
  accepted by the headset's quest-dev-runtime SSH server; `ssh -T -o BatchMode=yes quest echo ok` must work
  non-interactively. On the Mac this already works (Tailscale, 100.72.77.83).
- **A route to the headset** for the stream (TCP 9391) and back for the AR view (the frontend's port). On the robot
  without Tailscale, both on the robot's Wi-Fi: give the headset a fixed (DHCP-reserved) address there and set
  `HostName` to it (or pass `--quest`).

## Tests

`tests/test_quest_teleop_node.py`: start / stop against a fake WBC (HTTP, rows, its unix datagram socket) and the
fake headset; a refused start; the e-stop to the WBC; quest up / down through a scripted ssh runner (commands, the AR
URL, one at a time, the overall deadline); no files written; the registries and the tool entry; and the node with
the real WBC node (arm only, the fake arm) over its unix socket, e-stop reaching the arm. `tests/test_quest_hands.py`:
the mapping from the WBC's slots (one right arm, one left arm, one arm of a two-arm profile, two arms, sides over
names), mirror forced off with one arm, overrides and the refusal at Start, no base, the e-stop's targets from the
slots (and before any read), re-derived at each Start.
`tests/test_teleop_events.py`: the event log (fsync per line, the line's shape, seq and the episode counter across
restarts and a cut line, pruning, `since_seq` across files with `limit`, memory mode, a full queue counted, write
errors, close writes the queue, the HTTP endpoints). `tests/test_teleop_oplog.py`: order across record types, drops
counted on the next record, publishing never blocks, the stream over HTTP, and end to end (fake headset, fake WBC)
every frame and every datagram the WBC received, in order with the events. `tests/test_teleop_episodes.py`: A / B
press rules, refusals, stop-then-start, every abort reason, the sim reset sequence (disable -> reset -> est_reset ->
enable, still disarmed; Y refused meanwhile; timeout; X cancels), no arming but a Y press.
`tests/test_quest_haptics.py`: the cue table and its defaults, pulse ids and groups, each event kind's cue, the
dedupe (X = one long), the toggles and amplitudes, the limit level on the hand driving the limited arm (straight and
mirrored, engaged, armed, stale, the hold, the global fallback), contact and grip from the arm rows, lines published
on change only, the stream (pushed at once, keepalives, readers), the ack's round trip, the fake headset's player
(each pulse once, the pairs' timing, too-old pulses, a level's TTL), and end to end the node's stream played by the
fake headset (`--haptics URL`) with the ack back in its frames. `tests/test_quest_teleop_node_estop.py`: the parallel e-stop (a slow arm does not delay the swerve or the WBC; a dead
one does not stop the others), Start not live, X disabling without the watchdog stopping teleop, Y arming through
the node, armed / latency / battery in `/state` and the stream. `tests/test_quest_swivel.py`: the elbow-swivel hint
over the fake headset's scripted elbow (sign and magnitude, straight and mirrored, the vertical arm, a new seq per
engagement, omitted without a valid body, held while straight, toggle off = the old datagrams, the node's toggle
and state, end to end). `tests/test_quest_teleop_proc.py`: `--control process` against the
same fakes: `/state` and the rows from the control process, start / arm / engage / stop with the events and the
timing, every setting as a command (400s kept), the operator stream in order (every frame and datagram, the armed
event before the first armed datagram; nothing forwarded without a subscriber), haptics and the calibration's frames,
the sim reset through the control process's latch and WBC client, a killed control process (teleop stopped, the WBC
disabled and released, the e-stop still reaching the WBC, restarted, Start again), the IPC's round trip.
`tests/test_quest_resume.py`: the tiered recovery (latch level on the fake rig, plus the
node's `held` / `resumed` / `escalated` events, `/state` `teleop.tier`, `set_resume`). `tests/test_quest_wrist.py`: the wrist point
(a turn about it gives no translation, translation one to one, clutch invariance, zero = the grip-origin targets
exactly, a mid-engagement config change moves nothing, the physical hand's offset straight and mirrored), the
default's derivation, the profiles (validation, the admin file, save), both solvers on synthetic data with every
refusal, the live calibration and its save, the offline CLI on a written session, the node's API and page, and over
the fake WBC the selection applied at Start only (`teleop_start`'s `operator`, a refused Start). The page is in
`tests/test_pages_contract.py` and the layout contract of `tests/test_visual_safety.py`.

## Code

`client.py` is the adapter: it imports the client from `tools/quest_teleop` (as the top-level package
`quest_teleop`) and sends to the unix socket (and reports each datagram to the operator stream). The client core
gained observer hooks for the node (`TeleopClient.on_frame` / `on_step` / `on_event`), the latch an `inhibit` (no Y
press arms while set: the sim reset) and `episodes.py` (the A / B press rules, pure). In the node: `eventlog.py`
(the event log), `oplog.py` (the operator stream), `episodes.py` (the episode states and the sim reset),
`operators.py` (the operator profiles), `wrist_calib.py` (the live and offline wrist calibration); `proc_node.py`,
`control_proc.py`, `ipc.py` (the two processes, "Processes"). `node.py`'s `start_teleop` / `stop_teleop` orchestrate;
`_control_start` / `_control_detach` / `_control_stop` are the teleop's own part (in-process, or the control
process's commands). Moving the client core into the package is planned once the velocity
feedforward work on `body_frozen.py` / `wbc_client.py` has landed.
