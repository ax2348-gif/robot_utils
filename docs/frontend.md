# Robot frontend (landing page)

`python -m robot_utils.frontend` serves one page at `http://<robot>/` that indexes the robot's
HTTP nodes: a tile per node (up/down, title and kind, state, error, lease holder, e-stop) and a
global **E-STOP ALL** button.

On the robot it sits behind the port-80 proxy (nginx, `robot-proxy.service`): `/` is this
page (unix socket `frontend.sock`), `/nodes/<name>/` each node instance straight from its own
socket (docs/nodes.md, Routing).

**It is not on the control path.** Each node is its own process with its own page and its own
e-stop at `http://<robot>/nodes/<name>/`, served by nginx straight from the node's socket. The
frontend holds no state: if it is stopped or crashes, nodes, their pages and their e-stops keep
working, and `curl -X POST http://<robot>/nodes/swerve/estop` still stops a node.

## Running

```bash
source .venv/bin/activate
python -m robot_utils.frontend                      # unix socket frontend.sock (behind nginx)
python -m robot_utils.frontend --port 8080          # also TCP 8080: without nginx / debugging
python -m robot_utils.frontend --config ~/nodes.yaml
```

Without nginx, `--port` makes the landing page reachable on its own, and its built-in
`/nodes/<name>/` proxy then reaches the nodes' sockets (all traffic through Python: fine for
debugging, not for heavy streams). `--port 80` as a normal user needs a one-time kernel setting
(below).

### As a service (the robot)

`./install.sh` installs and starts two **systemd user services** (units in
`~/.config/systemd/user/`, like the robot's `ups-dashboard.service`; restart on failure; start at
boot when lingering is enabled for the user, `install.sh` prints `sudo loginctl enable-linger
$USER` if not):

- `robot-frontend.service`: `.venv/bin/python -m robot_utils.frontend` from the checkout, on
  `frontend.sock`.
- `robot-proxy.service`: nginx on port 80 (config generated into
  `~/.config/robot_utils/nginx/nginx.conf` by `python -m robot_utils.frontend.proxy`; pid, logs,
  temp under `~/.local/state/robot_utils/nginx`). It needs the `nginx` package and the system
  `nginx.service` disabled; if either is missing, `install.sh` prints the `sudo` commands and
  runs the landing page with `--port 80` instead, so the robot stays reachable meanwhile.

Re-running `install.sh` rewrites and restarts both (frontend first, then the proxy), so they
always serve this checkout's code; `./install.sh --no-service` leaves them alone.

```bash
systemctl --user status robot-frontend        # running?
journalctl --user -u robot-frontend -f        # logs
systemctl --user restart robot-frontend       # after editing nodes.yaml or the code
systemctl --user status robot-proxy           # nginx; logs: journalctl --user -u robot-proxy
systemctl --user disable --now robot-frontend # stop it and don't start at boot
```

To run the landing page by hand instead (e.g. with `--config`), stop the service first: both
want `frontend.sock` (a second one refuses: "already running").

The landing page's **Restart landing page** button (next to the hostname) does the same as
`systemctl --user restart robot-frontend` (e.g. after editing `nodes.yaml` or pulling new code):
`POST /api/frontend/restart` replies 202, then asks systemd for a non-blocking restart of its own
unit; the page waits until the new process answers (`GET /api/frontend` reports its start time)
and reloads. It refuses (409) when the frontend was started by hand rather than as the service.
Nodes keep running: managed ones are separate units.

## Client frontend

For the workstation launcher, shared streams and recording UI, see [client.md](client.md).

Start on a trusted workstation with one upstream origin. For example, with the
simulator frontend on port 8186 and the `fiducials` extra installed, run

```bash
python -m robot_utils.frontend --upstream http://127.0.0.1:8186 --client-config deploy/client.yaml
```

Open http://127.0.0.1:8188/. Omit `--client-config` for the dashboard and forwarding alone.
The upstream can be the robot, a transparent relay such as erid or another client.
Each client binds to loopback. Use a trusted tunnel between machines. Anyone able
to call this endpoint can issue upstream requests, including commands.

- The robot owns its configured core, boot settings, leases, locks and lifecycle.
  Clients never run start recipes, boot sync or the robot observer. Keep a direct
  robot URL available in case a client or its network fails.
- [client.yaml](../deploy/client.yaml) adds a [local recorder](client.md) at
  `/nodes/recorder/`. The Nodes panel shows local services first, compact links
  for overlays, any upstream clients and then the robot. Each decorated node
  has a single card, status poll and page link. The registry retains the providers.
- `marker_overlay` consumes its upstream `source`. It runs detection and optional
  fusion locally. Fit paths are relative to the config. Use fits for the actual camera.
  `loopback` exposes a trusted, non-actuating service by local port. By default the service runs independently. The built-in lidar and lidar_slam entries can opt into `managed: true`. The client starts these fixed modules, verifies health and closes them on exit. Occupied ports fail startup. Install the lidar-slam extra for the managed pair.
  It shares the dashboard origin. List its providers in `needs`.
- `pages` maps an upstream index to a local view. A marker view on its source
  keeps the original page URL and adds `overlays/<provider>/` observation calls.
  Use `?view=robot` for the original HTML. Other mappings redirect HTML navigation.
  `agent_overlay` names the marker provider for the Agent MoMa recording and
  observation extensions. It requires a recorder. The proxy augments the guide,
  metadata and OpenAPI locally and forwards existing robot commands without retries.
- Upstream registry names win, including disabled entries. On discovery the proxy
  checks proposed API paths against the target's OpenAPI in parallel, once per
  target. A literal or parameterized path overlap or an unavailable schema disables
  that target's additions and appears in `client.overlay_errors`. A control call
  never waits for discovery. Reload the dashboard after an upstream change.
  Checks depend on accurate upstream schemas and cannot detect undocumented routes.
- `GET /api/nodes` adds `placement` and preserves each client node's original
  `owner` and `owner_label`. `client.lineage` lists frontend instances from here
  toward the robot. `label` is for display. Use the same `host_id` (default hostname)
  for every frontend on a machine, distinct across machines. `robot` is reserved.

### Dependency checks

An edge runs from a consumer to a provider it needs. The registry checks for
cycles among nodes and separately among hosts, including forwarding links.
For example, A → B → C is an acyclic node chain. Placing A and C on the laptop
and B on the workstation creates a host cycle. Adjacent frontends on one host
are fine. A downstream addition cannot supply a missing upstream dependency.

Each client declares its views in its own lineage entry under `overlays`.
The view consumes the upstream target and its local providers. For example,
the proxy's Agent MoMa view depends on the original Agent MoMa, recorder and
marker provider. The robot's own dependencies stay unchanged. The client validates
the upstream graph before adding its own nodes and validating the result.

The robot checks its configured registry on load. Clients check the merged
registry during discovery (409 for invalid dependencies). The HTTP proxy also
rejects its own Via token or 16 incoming hops with 508. Direct robot requests
can pass even if discovery fails. The dashboard uses the robot's `/api/estop`
if it has no robot inventory.

These checks cover declared edges and advertised hosts. They cannot infer
undeclared runtime calls, aliases for one machine or transparent network hops.
A transparent proxy such as erid contributes no logical node or client entry.

## Node registry (`nodes.yaml`)

The default is packaged at `src/robot_utils/frontend/nodes.yaml`; `--config PATH` replaces it.

Entries are **instances**: the same kind can run twice under different names (e.g. two cameras).

```yaml
nodes:
  - {name: camera, kind: camera, start: {module: robot_utils.nodes.orbbec}}
  - {name: swerve, kind: swerve, start: {module: robot_utils.nodes.swerve}}
  - {name: power, kind: power, enabled: true}    # start: added at the cutover (docs/power.md)
  - {name: arm, kind: arm, enabled: false}        # future
  - {name: estimator, kind: estimator, start: {module: robot_utils.nodes.estimator}}
  - {name: description, kind: description, start: {module: robot_utils.nodes.description}}
  - {name: pose_servo, kind: pose_servo, start: {module: robot_utils.nodes.pose_servo}}
  - {name: 3d_perception, kind: 3d_perception, start: {module: robot_utils.nodes.perception3d}}
  - {name: agent_interface, kind: agent_interface, start: {module: robot_utils.nodes.agent_interface}}
  # a second camera would be e.g.
  # - {name: camera2, kind: camera, start: {module: robot_utils.nodes.orbbec, args: [...]}}
```

| key | | |
|---|---|---|
| `name` | required | instance name: socket `<runtime dir>/robot/<name>.sock`, URL `/nodes/<name>/`, tile title until `/meta` answers |
| `kind` | optional, default = `name` | what the node is (camera, swerve, ...) |
| `port` | optional | a local instance's TCP port, used only while its socket doesn't exist (a node not on the `serve` helper), and as an "already up" check |
| `host` | optional, with `port` | a node on another machine, reached through the frontend's own proxy |
| `needs` | optional list | node names this node depends on, also used for boot warnings |
| `enabled` | optional, default `true` | `false`: listed under "Planned", not polled, not e-stopped |
| `start` | optional | `{module: ..., args: [...]}`: the landing page can start/stop this node (below). Local nodes only (no `host`) |

Adding a node is adding a line; no frontend code changes. Restart the frontend to reload.

## How it works

- `GET /` — the page (inline HTML/CSS/JS, no CDN).
- `GET /api/nodes` — the configured list: `{"nodes": [{"name", "kind", "port", "host", "enabled", "start"}]}`.
- `POST /api/estop` — the same e-stop fan-out as the button, run from the frontend (for
  scripts, or a browser that can reach port 80 but not the node ports). 200 with `"ok": true`
  only if every actuated node confirmed `latched`; otherwise 502 with per-node results.
- `GET /api/health` — `{"ok": true}`.
- `/nodes/<name>/<path>` — the frontend's own **proxy** to the node's socket (or `host:port`)
  (GET, POST, DELETE, PUT, PATCH; forwards only `Content-Type`, `Accept`, `X-Lease-Token`,
  `X-Operator` (MoMa's page and tools as the human), `Last-Event-ID`, adds `X-Forwarded-Prefix`; streams the reply). Behind nginx it only sees what
  nginx hands it: requests for a node whose socket does not answer (→ JSON 502 "not running")
  and nodes on other machines. Without nginx (`--port`) it carries all node traffic. 404 for a
  node that is not enabled in `nodes.yaml`.
- `GET /api/tools`, `GET /tools/<name>.html` — the tool pages (below).

**Why one origin.** Browsers may refuse or stall cross-port requests to local-network
addresses even with CORS allowed (the first version's tiles showed DOWN while the nodes
answered), so every request the page and the tools make is same-origin: `nodes/<name>/...`.
nginx serves those straight from the node's socket, so node pages and their video/raw streams
cost the frontend nothing.

**Status** is polled through the proxy about once a second (`nodes/<name>/meta` once per
(re)connection, then `nodes/<name>/<endpoints.state>`). A node that does not answer in 0.9 s
shows **DOWN**, with the reason ("not running" = its socket does not answer).

**Tile link** = `nodes/<name>/` + `meta.page` on the same origin. Hidden when
`meta.has_page` is `false`.

**E-STOP ALL** posts, in parallel, through the proxy, to every enabled node whose last `/meta`
says it is actuated (or names an `estop` endpoint). Nodes whose `/meta` was never read are
tried at `estop` anyway: a stray POST is better than a missed stop. Each node gets a line:
`LATCHED` (the reply said `{"latched": true}`), `FAILED` (HTTP error, or a reply without
`latched: true`), `UNREACHABLE` (no reply within 1.5 s), or `SKIPPED` (not actuated). The
banner turns red unless every actuated node latched. The button never asks to confirm.
Releasing an e-stop is done on each node's own page (or a tool page, by the lease holder).
If the frontend itself is down, each node's own page and `POST /estop` still work.

## Starting and stopping nodes

A node with a `start:` recipe gets a control row on its tile: a status pill, **Start** or
**Stop**, and **logs**. The frontend runs each such node as a **systemd user unit**,
`robot-node-<name>.service`, started with
`systemd-run --user --unit robot-node-<name> ... <frontend's python> -m <module> --name <name> <args>`
(the frontend's interpreter is the robot venv; working directory = the frontend's).

The scope is deliberately small (`frontend/manager.py`):

- **Start** is refused (409) if that unit is already running, or if **the instance's socket
  already answers** (or its configured `port` is in use), e.g. a node started by hand in a
  terminal. The frontend never looks for
  such processes; the tile just shows **running (not managed)** with Start disabled.
- **Stop** stops that unit (`systemctl --user stop`: SIGTERM, so the node shuts down cleanly
  and the swerve node disables the base; SIGKILL after 10 s). It works on the unit whoever
  started it, and refuses (409) if the unit isn't running. Hand-started nodes are stopped by
  hand.
- **No restart policy.** A node that exits stays down; a failed unit shows **managed: failed**
  with its systemd result, and its logs open on the tile. The next Start clears it.
- **Managed nodes outlive the frontend**: each unit has its own lifetime, so restarting the
  frontend service (as `install.sh` does) leaves running nodes alone, and the frontend picks
  them up again from systemd.
- **Anyone** who can reach the landing page can start and stop nodes (for now).

### Nodes that start at boot

Most nodes run as **transient** units: after a reboot nothing comes back until someone presses
Start. A boot node gets a persistent unit instead. Which nodes boot:

- **Default: `nodes.yaml`.** `boot: true`, or `boot: required` for a node that must always run (the
  power node: its low-voltage shutdown has to work after a power event):

  ```yaml
    - {name: power, kind: power, boot: required, start: {module: robot_utils.nodes.power}}
    # e.g. a remote that drives the base through the WBC:
    - {name: remote, kind: remote, needs: [wbc, swerve, estimator], start: {module: robot_utils.nodes.remote}}
  ```

  `needs:` (optional) names the nodes it needs running. A boot node whose needs don't boot gets a warning.
- **On top, per machine: `~/.config/robot_utils/boot.yaml`**, written by the **starts at boot** checkbox on
  each startable tile (`boot: {remote: true, camera: false}`; only nodes that differ from `nodes.yaml`; not in
  git; a node named before the controllers' rename, `wbc` / `ik_teleop`, reads as `qp_wbc` / `ik_wbc`: the
  next sync removes the old name's unit and writes the new one's). Ticking a
  node with needs that don't boot shows them with **boot them too**. A `required` node is
  taken off only after a confirm (the API: `"force": true`).

A boot node's unit is `~/.config/systemd/user/robot-node-<name>.service`, enabled for the user's
lingering session, with `Restart=on-failure`; it runs the interpreter, working directory and
`PYTHONPATH` of whoever wrote it. The unit keeps the same name, so Start, Stop and logs work as
before; Stop lasts until the next boot.

- **The checkbox** writes or removes that one node's unit at once (user units: no sudo). Ticking a
  node running as a transient unit hands it over (stopped, then started as the unit file: a few
  seconds' gap). Unticking a running node disables it and deletes its file but leaves it running
  until Stop. Without systemd (macOS) it only saves `boot.yaml`.
- **`python -m robot_utils.frontend.boot`** (which `install.sh` runs) syncs every node: `nodes.yaml` plus
  `boot.yaml`, writing and starting boot units and disabling, stopping and deleting the ones it wrote
  for nodes that no longer boot (only files with its marker line). Run it after editing `boot.yaml` by
  hand. `--dry-run` shows what it would do; it prints the missing-needs warnings too.

Endpoints: `GET /api/boot` (every enabled node: `bootable`, `boot` (effective), `default`
(`nodes.yaml`), `required`, `needs`; `missing_needs` `{node: [needs that don't boot]}`; the
overlay path), `POST /api/nodes/<name>/boot {"boot": bool, "force": bool}` (the same plus `did`,
the systemd actions, and `needs_off`). Errors: 400 (not startable on this machine), 404, 409
(`required` without `force`), 422 (bad body), 500 (a systemd step failed: `did` says which).

Pill states: `stopped`, `managed: starting…`, `managed: running`, `managed: stopping…`,
`managed: failed (<result>)`, `running (not managed)`. Starting the camera shows a reminder
to keep the robot still for ~2 s (startup IMU calibration).

Endpoints: `GET /api/managed` (every node: `startable`, `unit`, `managed.state`, `pid`, `since`,
`result`, `listening`, `socket`), `POST /api/nodes/<name>/start`, `POST /api/nodes/<name>/stop`,
`GET /api/nodes/<name>/logs?lines=40` (the unit's journal). Errors are `{"detail": ...}` with
400 (no recipe), 404 (unknown or disabled node), 409 (already running / not running).

On the robot, by hand:

```bash
systemctl --user list-units 'robot-node-*'      # what the landing page started
journalctl --user -u robot-node-swerve -f       # a node's log
systemctl --user stop robot-node-swerve         # same as the Stop button
```

Without a systemd user session (development on macOS) the same controls run nodes as plain
child processes of the frontend instead; those stop when the frontend stops.

## Tools

Static pages in `src/robot_utils/frontend/tools/*.html`, listed in a **Tools** section on the
landing page (title and description from the page's `<title>` and
`<meta name="description">`). They call nodes only through the proxy, with URLs relative to
the page (`../nodes/<name>/...`), so they need no CORS and work under any host or port. To add
one, drop an `.html` file in that folder (names: lowercase letters, digits, `_`, `-`).

- **Remote teleop** (`tools/remote_teleop.html`): the swerve teleop's controls and logic over the
  camera's live view, for driving without line of sight. The background is the camera node's
  active stream (color if on, else depth, then IR), shown with `<img src="http://<host>:<port>/mjpeg/<stream>">`
  straight from the camera's port (from `api/nodes`), so the video never passes through the
  frontend's proxy; it follows the camera's settings (polled every 2 s) and shows "camera: …"
  in the corner. Controls are hollow (thick coloured outlines, transparent, shadowed text) and the
  layout fits the screen without scrolling (sizes scale with the viewport; checked from 320×568 to
  1920×1080, portrait and landscape).
- **Quest teleop** (`tools/quest_teleop.html`): a link to the `quest_teleop` node's own page (whole-body teleop from the Quest headset through the WBC: start / stop, headset up / down, link health, top-down view;
  docs/quest_teleop_node.md). The tool is the node's page, so it has the node contract (state band, e-stop, /state) like any node; the entry here only makes it findable beside the other tools.
- **Writing** (`tools/writing.html`): letters or mouse drawings written with a gripper-held pen, a client of
  agent_interface (MoMa) as the human (`X-Operator: human`), so MoMa's checks and transcript apply; it calls no arm
  node. The surface is **orientation only**: Tabletop / Wall ahead (one click each), or Look + a box on the surface
  (`query/plane`; only its normal is kept, never a distance). Arm: Enable (floats), Float, Hold (servo here), Stop
  motion, Release (gripper to damping: confirms); gripper gap and force. What to write: a letter (A–Z, 0–9;
  Print, Block, Italic; English stroke order, starting at the letter's usual start) or a **drawing**: mouse /
  pen strokes on a to-scale pad (mm grid, 240 × 160 mm; the screen scale calibrated against a 100 mm bar; the
  limit circle around the start), undo, clear, saved by name in the browser's localStorage. The path is relative
  to where the pen is when Write is pressed (the first stroke's start), drawn in the surface's plane (up = base z
  projected; on a table, away from the robot), pen up / down along the normal (lift, press), at the write and
  travel speeds. Write needs a fresh preview of the same settings (MoMa draws it into the view and checks the
  limits), the lease and a ticked "pen tip at the start dot". Checked in the page before sending: ≤ 10 s
  (the limit) and ≤ 200 waypoints.
- **Swerve teleop** (`tools/swerve_teleop.html`), ported from rev_ctl `examples/teleop.py`:
  move joystick, rotate slider, page speed limits (capped at the node's soft limits), Enable,
  Disable, E-STOP and Clear e-stop. It takes the swerve node's lease ("Take control" if someone
  else holds it), POSTs the twist 20 times a second while enabled (each command renews the
  lease; the node stops 0.25 s after the last one), renews the lease twice a second while
  disabled, disables when the page is hidden and releases the lease when it is closed (the
  node's 1 s lease lapse is the backstop). The orange "achieved" ring is computed in the page
  from the per-module wheel angles and speeds, with the same least-squares fit as
  `robot_twist()` (the node does not serve a measured twist).

## Node contract

What a node serves to appear on the page (paths relative to the node's root, which is
`/nodes/<name>/` behind nginx):

- `GET /meta` → `{"name", "title", "version", "kind", "has_page", "page", "actuated",
  "endpoints": {"health", "state", "events", "estop"}}`. `page` is relative to the node root
  (usually `"./"`); `endpoints.estop` is `null` for non-actuated nodes (camera). Missing
  fields are tolerated: the tile falls back to the config name, `state`, `estop` and `./`.
- `GET /health` → `200 {"ok": true, ...}` (not used by the page; for scripts and monitors).
- `GET /state` → at least `{"state": str, "error": str|null}`; actuated nodes also
  `"lease": {"held": bool, "holder": str|null}` and `"estop": {"latched": bool, ...}`.
  A tile is **UP** when this returns 2xx JSON.
- `POST /estop` (no body, no auth) → `200 {"latched": true}`.
- Its own page at `meta.page`, using relative URLs (served at `http://<robot>/nodes/<name>/`).
- It listens on its unix socket via `robot_utils.nodes.common.serve` (`--name`), which also sets
  `/meta`'s `name` to the instance.

Everything is same-origin now, so CORS is no longer needed for the landing page (nodes still
send it, for scripts and other tools).

## Who's here: observability (read-only)

The landing page has a **Who's here** panel and a matching API; admin stays on SSH.

- **Access log:** nginx writes one JSON object per finished request to
  `~/.local/state/robot_utils/nginx/access.log`: time, client address, method, URI, status, bytes,
  duration, the node, and the user agent. Requests are logged when they *end*, so a stream that's
  still open shows up in the live columns below.
- **Not logged:** successful status polls (`GET .../state`, `health`, `meta`, `time`, `fields`,
  `calibration`, and the landing page's own `/api/...` polls). Pages make these every second, and
  they were about 80 % of the volume (about 385 MB/day). Who is connected and how much they pull
  still shows live, and streams, pages, every POST and every error are logged.
- **Identity:** Tailscale addresses can't be forged over the tailnet, and `tailscale whois` maps them
  to the device and its owner (cached 10 min). LAN addresses are shown as they are, with no
  identity.
- **Live:** every 2 s, `ss` on port 80 gives each client's open connections, current send rate and
  send-queue backlog. A large backlog means the client can't keep up with its stream.
- **Uplink:** ping to 1.1.1.1 and to the gateway every 10 s, plus interface rates. The panel shows a
  banner when the 1-minute median is over 150 ms or pings are lost.
- **Retention:** the frontend rotates `access.log` daily (or past 100 MB) and `error.log` past
  20 MB, has nginx reopen them (SIGUSR1), and deletes rotated logs older than **7 days**.

| request | what |
|---|---|
| `GET /api/observe` | clients (identity, live connections / send rate / backlog, last hour's requests, bytes, nodes, last request), uplink, log info |
| `GET /api/observe/requests?limit=&ip=&node=` | the most recent finished requests, newest first, with identities |

From a terminal on the robot:

```bash
.venv/bin/python -m robot_utils.frontend.observe report --hours 24    # per client: requests, MB, nodes, top paths
.venv/bin/python -m robot_utils.frontend.observe rotate                # rotate now (normally automatic)
tail -f ~/.local/state/robot_utils/nginx/access.log | jq -c '{t, ip, uri, status, bytes}'
```

`--no-observe` starts the frontend without the observer.

## Themes

Every page can be restyled with a **theme**, a CSS file, without touching any behaviour.
- **Who chooses:** an admin sets a **robot-wide default**, and each **viewer can choose their own**
  on top, from the theme picker in the landing page header: "robot default", "built-in look", or
  any theme. The viewer's choice lives in their browser (all pages share the origin), so it applies
  to every page and affects nobody else.
- **The built-in look** (today's design) is the default and the fallback. It's used whenever no
  theme applies, a theme file is missing, or the loader can't be reached (a node opened on its
  debug port).
- **Where themes live:** packaged ones in `src/robot_utils/frontend/themes/<name>.css`, and
  admin-added ones on the robot in `~/.config/robot_utils/themes/<name>.css` (same name overrides a
  packaged theme). The first comment can carry `title:` and `description:` lines.
- **Theme rules must be scoped to `:root[data-theme="<name>"]`.** Then they win over each page's own
  variables, and never leak into another theme (a test checks this). Themes restyle through
  variables and selectors only; markup, ids and handlers are the same under every theme, so the page
  contracts hold for all of them.
- **How it works:** every page loads the theme loader in its `<head>` by a relative path (`../../themes/theme.js` from node pages). It applies the last theme at
  once, then reconciles with the robot default from `GET /themes/`. Themes are served at
  `GET /themes/<name>.css`.

```bash
.venv/bin/python -m robot_utils.admin.theme list
.venv/bin/python -m robot_utils.admin.theme default contrast    # robot-wide default
.venv/bin/python -m robot_utils.admin.theme default --clear     # back to the built-in look
```

Packaged: `contrast`: high contrast, heavier borders, visible focus.

### The token sheet

Every page (node pages, the landing page, the swerve teleop tool) takes its colours and type from
one set of CSS variables, defined in `nodes/common/ui_assets.py` and served at `common/ui.css` by
every node and by the landing page. A theme only has to redefine these to restyle everything:

| Token | Use |
|---|---|
| `--ground`, `--panel`, `--ink`, `--muted`, `--rule` | page background, cards, text, secondary text, borders |
| `--signal` (`-bg`) | interactive elements, primary data |
| `--stop` (`-bg`) | e-stop, latched, chocked, errors |
| `--stop-fill`, `--on-stop` | the solid fill of e-stop buttons and the e-stop / chocked bands, and its text (>= 4.5:1) |
| `--caution-fill`, `--on-caution` | the covered band's fill and its text |
| `--caution` (`-bg`) | covers, warnings, a lease held by someone else |
| `--live` (`-bg`) | motors enabled, healthy |
| `--plot-1` … `--plot-5` | data series (plots, maps, the teleop knob and ring) |
| `--font`, `--mono`, `--radius` | IBM Plex Sans (bundled, OFL, `common/fonts/`), monospace, corner radius |

Older names (`--bg`, `--fg`, `--acc`, `--ok`, `--err`, `--warn`, …) are aliases of these. Each
token has a light and a dark value (`prefers-color-scheme`). Node pages also show a **state band**
at the top (`RU.stateBand`): e-stop latched, chocked (red hatch), camera covered (amber hatch),
live (motors enabled), or a thin rule when nominal. It reads the node's own `/state`. The remote
teleop tool keeps its own light-on-video palette: it is drawn over the camera image (its e-stop
is solid red with white text, readable over any video).

### Layouts

Pages carry stable hooks that a theme may target, without renamed ids or classes (so behaviour and
the page contracts are untouched):

| Hook | What |
|---|---|
| `body[data-page="<kind>"]` | which page: `swerve`, `pose_servo`, `agent_interface`, `description`, `estimator`, `perception3d`, `camera`, `power`, `quest_teleop`, `landing`, and the tools `swerve_teleop`, `remote_teleop` (which share element ids, so scope tool rules by page) |
| `.ru-head` | the header row: title, status, e-stop (every e-stop lives here, so it is above the fold on a phone) |
| `.ru-body`, `.ru-side` | the main grid of panels, and its side column where the page has one |
| `[data-panel="<name>"]` | one panel, unique within its page (`map`, `jog`, `events`, ...) |
| `[data-role="..."]` | what the panel holds: `view`, `control`, `telemetry`, `config` or `log` |
| `#band` | the state band |

`tests/test_visual_safety.py` checks that every page keeps these.

### Previewing and visual safety

`robot_utils.dev.preview` runs the whole robot in simulation (swerve `--sim`, camera `--fake`, the
rest pointed at them) with the landing page on `127.0.0.1`, isolated in a temp folder (its own
sockets, config, state and locks). It never talks to the real robot: the screenshot and check
commands refuse any address that isn't local.

```bash
python -m robot_utils.dev.preview up --themes ~/my-themes        # browse it: http://127.0.0.1:8090/
python -m robot_utils.dev.preview shots --themes ~/my-themes --out preview-out   # + contact sheet
python -m robot_utils.dev.preview check --themes ~/my-themes     # exit 1 on any problem
```

`--themes DIR` adds candidate `*.css` themes to the packaged ones; `--theme a,b`, `--widths`,
`--schemes` and `--pages` narrow the run. Screenshots and checks need Playwright
(`pip install playwright && python -m playwright install chromium`).

The checks (`dev/visual_safety.py`) cover what a theme must never break. They run on every page,
theme, colour scheme (light, dark) and width (1280, 390 px):
- **E-stop:** visible without scrolling, not covered, not translucent, at least 44 x 44 px, a
  solid red-family fill, and text contrast of at least 4.5:1.
- **State band:** at the top and visible; its e-stop, chocked, covered and live states render with
  text contrast of at least 4.5:1, worst case over hatch stripes.
- **Header row:** visible.
- **Text:** body and muted text in panels at 4.5:1 or more against the nearest solid background.
  Background images such as grids aren't sampled, so check those by eye.

`tests/test_visual_safety.py` runs them for every packaged theme when asked (`RU_VISUAL=1 pytest
tests/test_visual_safety.py`; several minutes); a plain test run only checks the static layout
contract. Run them after adding or changing a theme or the shared styles: a new theme lands only
when they pass. For a single page, `python -m robot_utils.dev.preview check --pages <name>` is faster.

## Editing pages

Pages are HTML and JavaScript strings, isolated from the nodes' logic:
- node pages in `nodes/<node>/page.py` (and `page_viz.py`);
- the shared toolkit in `nodes/common/ui_assets.py`;
- the landing page and tools in `frontend/*.html`.

The robot's guards are all server-side, so no page edit can defeat them: speed limits, the 0.25 s
command timeout, leases, e-stop latches, chocks, pose_servo's caps, agent_interface's profiles. Some page
code still matters for safety, though. When restyling:
- **Restyle through CSS and markup.** Keep element ids and the wiring the contracts check:
  - `#estop` and `RU.estopButton($("#estop"))` on the swerve, pose_servo and description pages;
  - agent_interface's and the teleop tools' own e-stop handlers;
  - the landing page's E-STOP ALL (`estopAll` / `estopOne`) and lock buttons.
- **Treat the toolkit's functions as an API.** Change how `RU.estopButton`, `RU.leaseWidget` (and its
  300 ms renewal) and `RU.api` look, not what they do.
- **Never drop a teleop stop path:**
  - the swerve page sends commands only while a key is held, and releases on key-up, window blur and
    pointer-up/leave;
  - the teleop tools zero a stick on pointer-up, cancel or lost capture, and disable the base when
    the tab is hidden or the page closes.
- **Run `tests/test_pages_contract.py`.** It pins all of the above and checks that every page's
  JavaScript parses (`node --check`; install Node.js in the test environment with
  `conda install -c conda-forge nodejs`, or the check is skipped).

## Port 80 without root

Once per machine, as the user (the frontend never runs sudo, and neither does `install.sh`,
which only prints this when needed):

```bash
sudo tools/enable_low_ports.sh
```

It sets `net.ipv4.ip_unprivileged_port_start=80` immediately (`sysctl -w`) and persists it in
`/etc/sysctl.d/60-robot-utils-ports.conf`. Idempotent; refuses to run without root; prints
what it changed. Ports 1–79 (ssh, …) stay privileged. Undo: delete that file and
`sudo sysctl -w net.ipv4.ip_unprivileged_port_start=1024`.

## Tests

```bash
PYTHONPATH=src python -m pytest tests/test_frontend.py tests/test_frontend_manager.py tests/test_frontend_proxy.py
```

No hardware or network: fake nodes are `httpx.MockTransport` handlers; the manager's end-to-end
test runs a stand-in node through `serve`; the nginx config test also runs `nginx -t` when an
nginx binary is available (on `PATH` or `NGINX_BIN`).
