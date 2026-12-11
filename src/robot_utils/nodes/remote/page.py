"""The remote node's page (relative URLs only): the orientation (a gravity view: the matrix face from above, X to the
left and Y to the back edge as on M5Stack's diagram, a dot where gravity points across the face; a heading dial: the filter's
raw yaw, no absolute origin), the clutch (a joystick pad for the forward/strafe command, a bar for the yaw rate;
greyed and marked "no command" while disengaged), auto-drive (its durable config, its status, the controller's latch, the
velocity sent), the grid writes' echo latency, the link (device, connects, losses), the button (a lamp lit while
pressed, the recent key events with the time between them), and the 5x5 grid as the node has it (click a pixel to
toggle it; the press echo moves a single dot row-major; the dot's pixel is outlined), plus the event log."""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Remote</title>
<link rel="stylesheet" href="common/ui.css">
<style>
.ru-wrap{max-width:980px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}
@media (max-width:760px){.layout{grid-template-columns:1fr}}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:var(--muted)}
.lamp{width:64px;height:64px;border-radius:50%;border:2px solid var(--rule);margin:6px 0;transition:none}
.lamp.on{background:var(--live);border-color:var(--live)}
.keys{font-family:var(--mono);font-size:12px;max-height:220px;overflow:auto;margin-top:6px}
.keys div{display:grid;grid-template-columns:7em 6em 1fr;gap:8px}
.grid{display:grid;grid-template-columns:repeat(5,44px);gap:6px;margin:8px 0}
.px{width:44px;height:44px;border:1px solid var(--rule);border-radius:6px;background:transparent;cursor:pointer;padding:0}
.px.on{background:var(--live);border-color:var(--live)}
.px.c-g{background:#2e9e4f;border-color:#2e9e4f} .px.c-w{background:#d8d8d8;border-color:#d8d8d8}
.px.c-r{background:#d23c3c;border-color:#d23c3c} .px.c-b{background:#3a63d8;border-color:#3a63d8}
.px.cur{outline:2px solid var(--ink);outline-offset:1px}
.px:disabled{cursor:not-allowed;opacity:.5}
.log{font-size:12px;max-height:200px;overflow:auto}
.orient{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-start}
.orient figure{margin:0;text-align:center}
.orient figcaption{font-size:12px;color:var(--muted);margin-top:4px}
canvas.view{width:180px;height:180px}
#clutch.off canvas{opacity:.35}
.log .warn{color:var(--caution)} .log .error{color:var(--stop)}
</style><script src="../../themes/theme.js"></script>
</head><body data-page="remote"><div id="band"></div><div class="ru-wrap">
<div class="ru-row ru-head">
  <h2 style="margin:6px 0;display:flex;gap:8px;align-items:center">Remote <span id="state" class="ru-pill">…</span></h2>
  <a class="ru-muted" href="docs">API docs</a>
</div>
<div id="err" class="ru-err"></div>
<div class="ru-card"><b>Orientation</b> <span class="ru-muted" style="font-size:12px" id="ostat"></span>
  <div class="orient">
    <figure><canvas class="view" id="grav" width="360" height="360"></canvas>
      <figcaption>gravity across the face (seen from above; back edge up)</figcaption></figure>
    <figure><canvas class="view" id="dial" width="360" height="360"></canvas>
      <figcaption>heading (the filter's own origin: none absolute)</figcaption></figure>
    <div class="kv" id="okv"></div>
  </div>
</div>
<div class="ru-card" id="clutch"><b>Clutch</b> <span id="cstat" class="ru-pill">…</span>
  <span class="ru-muted" style="font-size:12px">hold the button: the command comes only from how the remote turns
  since the press (tilt forward/back → drive, tilt sideways → strafe, turn → yaw rate)</span>
  <div class="orient" style="margin-top:6px">
    <figure><canvas class="view" id="pad" width="360" height="360"></canvas>
      <figcaption>drive (up = forward, right = strafe right)</figcaption></figure>
    <figure><canvas id="yawbar" width="360" height="80" style="width:180px;height:40px"></canvas>
      <figcaption id="yawcap">yaw (right = clockwise)</figcaption></figure>
    <div class="kv" id="ckv"></div>
  </div>
</div>
<div class="ru-card" id="drivecard"><b>Drive</b> <span id="dstat" class="ru-pill">…</span>
  <span class="ru-muted" style="font-size:12px">with auto-drive on, a press leases and enables the controller for the
  base alone; a release or a lost link disables it (the base coasts) and frees it</span>
  <div class="ru-row" style="margin-top:6px;gap:12px;flex-wrap:wrap">
    <label><input type="checkbox" id="dauto"> auto-drive</label>
    <label>controller <input id="dctl" size="12"></label>
    <label>max speed <input id="dspeed" type="number" step="0.05" min="0.05" max="1" style="width:5em"> m/s</label>
    <label>max turn <input id="domega" type="number" step="0.05" min="0.05" max="2" style="width:5em"> rad/s</label>
    <label>yaw <select id="dyaw"><option value="angle">angle (1:1)</option><option value="rate">rate</option></select></label>
    <button class="ru" id="dsave">Save</button><span class="ru-muted" id="dmsg"></span>
  </div>
  <div class="kv" id="dkv" style="margin-top:8px"></div>
</div>
<div class="layout ru-body">
  <div>
    <div class="ru-card"><b>Link</b><div class="kv" id="link" style="margin-top:6px"></div></div>
    <div class="ru-card"><b>Button</b>
      <div class="ru-row"><div class="lamp" id="lamp"></div>
        <div class="kv" id="btn"></div></div>
      <div class="ru-muted" style="font-size:12px">recent key events (time, edge, since the previous event)</div>
      <div class="keys" id="keys"></div>
    </div>
  </div>
  <div>
    <div class="ru-card"><b>LED grid</b>
      <label style="margin-left:8px"><input type="radio" name="disp" value="status" id="dstatus"> status</label>
      <label><input type="radio" name="disp" value="pixels" id="dpixels"> pixels (debug)</label>
      <div class="ru-muted" style="font-size:12px" id="dhelp"></div>
      <div class="grid" id="grid"></div>
      <div class="ru-row">
        <label><input type="checkbox" id="echo"> press echo: each press moves a dot one pixel on (row-major)</label>
      </div>
      <div class="ru-row" style="margin-top:6px"><button class="ru" id="clear">Clear</button>
        <button class="ru" id="all">All on</button><span class="ru-muted" id="gmsg"></span></div>
      <div class="kv" id="gstat" style="margin-top:8px"></div>
    </div>
    <div class="ru-card"><b>Events</b><div class="log" id="log"></div></div>
  </div>
</div>
</div>
<script src="common/ui.js"></script>
<script>
const $ = s => document.querySelector(s);
const el = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props || {}); e.append(...kids); return e; };
const kv = (box, rows) => box.replaceChildren(...rows.flatMap(([k, v]) => [el("span", {textContent: k}), el("span", {textContent: v})]));
const tod = w => { const d = new Date(w * 1000); return d.toLocaleTimeString([], {hour12: false}) + "." + String(d.getMilliseconds()).padStart(3, "0"); };
const ago = s => s === null || s === undefined ? "–" : s < 60 ? s.toFixed(1) + " s ago" : Math.round(s / 60) + " min ago";
const band = RU.stateBand($("#band"));
const cells = [];
for (let i = 0; i < 25; i++){
  const b = el("button", {className: "px", title: `pixel ${i} (row ${Math.floor(i / 5)}, column ${i % 5})`});
  b.onclick = () => post({toggle: i});
  cells.push(b); $("#grid").append(b);
}
async function post(body){
  try { render(await RU.api("grid", {body})); $("#gmsg").textContent = ""; }
  catch(e){ $("#gmsg").textContent = e.message; }
}
$("#clear").onclick = () => post({clear: true});
$("#all").onclick = () => post({mask: (1 << 25) - 1});
$("#echo").onchange = e => post({echo: e.target.checked});
$("#dstatus").onchange = () => post({display: "status"});
$("#dpixels").onchange = () => post({display: "pixels"});
const BORDER = new Set([0, 1, 2, 3, 4, 9, 14, 19, 24, 23, 22, 21, 20, 15, 10, 5]);
const X_PAT = new Set([6, 8, 12, 16, 18]);
function statusColour(i, interior){               // what the remote shows in status mode (the firmware's drawing)
  if (BORDER.has(i)) return "c-g";
  if (interior === "ack") return "c-w";
  if (interior === "driving") return "c-g";
  if (interior === "refused") return X_PAT.has(i) ? "c-r" : "";
  return "";
}
let dEdited = false;
["#dctl", "#dspeed", "#domega"].forEach(s => $(s).oninput = () => { dEdited = true; });
async function postDrive(body){
  try { await RU.api("drive", {body}); $("#dmsg").textContent = "saved"; dEdited = false; }
  catch(e){ $("#dmsg").textContent = e.message; }
}
$("#dauto").onchange = e => postDrive({auto_drive: e.target.checked});
$("#dyaw").onchange = e => postDrive({yaw_mode: e.target.value});
$("#dsave").onclick = () => postDrive({controller: $("#dctl").value.trim(), max_speed: +$("#dspeed").value,
                                       max_omega: +$("#domega").value});
function render(st){
  band.update(st);
  const up = st.link.connected, d = st.device;
  $("#state").textContent = st.state;
  $("#state").className = "ru-pill " + (st.error ? "ru-err" : up ? "ru-ok" : "ru-warn");
  $("#err").textContent = st.error || "";
  kv($("#link"), [["status", up ? "connected" : "away"], ["address", d && d.address || "–"],
    ["input", d ? d.event + " (held exclusively)" : "–"], ["grid", d ? (d.writable ? d.hidraw : "no write access") : "–"],
    ["connected for", d && d.since_s !== null ? d.since_s.toFixed(0) + " s" : "–"],
    ["connects / losses", st.link.connects + " / " + st.link.losses], ["last loss", ago(st.link.last_loss_ago_s)]]);
  $("#lamp").className = "lamp" + (st.button.pressed ? " on" : "");
  kv($("#btn"), [["pressed", st.button.pressed ? "yes" : "no"], ["presses", st.button.presses],
    ["releases", st.button.releases]]);
  $("#keys").replaceChildren(...st.keys.slice().reverse().map(k => el("div", {},
    el("span", {textContent: tod(k.wall)}), el("span", {textContent: k.value === 1 ? "press" : k.value === 0 ? "release" : "repeat"}),
    el("span", {className: "ru-muted", textContent: k.dt_ms === null ? "" : "+" + k.dt_ms.toFixed(0) + " ms"}))));
  const status = st.grid.display === "status";
  $("#dstatus").checked = status; $("#dpixels").checked = !status;
  $("#dhelp").textContent = status
    ? "what the remote shows: border green = this node holds it (blue = linked, no node; a yellow chase = no link); interior white = press acknowledged, green = driving, red X = refused or dropped. Click a pixel for the debug pixels mode."
    : "debug: click a pixel to toggle it; the press echo moves a dot one pixel on (row-major)";
  st.grid.pixels.forEach((on, i) => {
    cells[i].className = "px" + (status ? (statusColour(i, st.grid.status.interior) ? " " + statusColour(i, st.grid.status.interior) : "")
      : (on ? " on" : "") + (st.grid.echo && i === st.grid.cursor ? " cur" : ""));
  });                                          // editable while away too: the node writes the grid on reconnect
  $("#echo").checked = st.grid.echo;
  kv($("#gstat"), [["writes", st.grid.writes + (st.grid.write_errors ? ` (${st.grid.write_errors} failed)` : "")],
    ["last write", ago(st.grid.last_write_ago_s)],
    ["write → lit (echo)", st.latency.n ? `last ${st.latency.last_ms} ms · p50 ${st.latency.p50_ms} · p95 ${st.latency.p95_ms} · max ${st.latency.max_ms} ms (${st.latency.n})` : "–"],
    ["in flight", `${st.latency.in_flight} now · ${st.latency.in_flight_max} max`]]);
  drawOrientation(st.orientation);
  drawClutch(st.clutch, st.drive);
  drawDrive(st.drive);
  $("#log").replaceChildren(...st.events.slice().reverse().map(e => el("div", {className: e.level,
    textContent: tod(e.wall) + "  " + e.msg})));
}
const css = v => getComputedStyle(document.body).getPropertyValue(v).trim();
const deg = r => (r * 180 / Math.PI).toFixed(1) + "°";
function drawOrientation(o){
  const g = o.gravity, ink = css("--ink"), rule = css("--rule"), live = css("--live"), muted = css("--muted");
  // gravity view: screen right = -X (X points left), screen up = +Y (the back edge); the dot = gravity's in-face part
  let c = $("#grav").getContext("2d"), W = 360, m = W / 2, R = 150;
  c.clearRect(0, 0, W, W);
  c.strokeStyle = rule; c.lineWidth = 2; c.strokeRect(m - R, m - R, 2 * R, 2 * R);
  c.beginPath(); c.arc(m, m, R, 0, 2 * Math.PI); c.stroke();
  c.beginPath(); c.moveTo(m - R, m); c.lineTo(m + R, m); c.moveTo(m, m - R); c.lineTo(m, m + R); c.stroke();
  const px = m + (-g[0]) * R, py = m - g[1] * R, faceDown = g[2] < 0;
  c.strokeStyle = live; c.lineWidth = 3; c.beginPath(); c.moveTo(m, m); c.lineTo(px, py); c.stroke();
  c.beginPath(); c.arc(px, py, 14, 0, 2 * Math.PI);
  if (faceDown){ c.stroke(); } else { c.fillStyle = live; c.fill(); }
  c.fillStyle = muted; c.font = "22px system-ui"; c.textAlign = "center";
  c.fillText("back (+Y)", m, 26); c.fillText("−X", W - 26, m - 8); c.fillText("+X", 26, m - 8);
  // heading dial: the filter's yaw about the world vertical; counter-clockwise positive (right-handed, z up)
  c = $("#dial").getContext("2d"); c.clearRect(0, 0, W, W);
  c.strokeStyle = rule; c.lineWidth = 2; c.beginPath(); c.arc(m, m, R, 0, 2 * Math.PI); c.stroke();
  for (let k = 0; k < 36; k++){ const a = k * Math.PI / 18, r0 = k % 9 === 0 ? R - 22 : R - 10;
    c.beginPath(); c.moveTo(m + r0 * Math.sin(a), m - r0 * Math.cos(a)); c.lineTo(m + R * Math.sin(a), m - R * Math.cos(a)); c.stroke(); }
  const a = -o.yaw;                                   // screen clockwise = negative yaw
  c.strokeStyle = ink; c.lineWidth = 5; c.beginPath(); c.moveTo(m, m);
  c.lineTo(m + (R - 30) * Math.sin(a), m - (R - 30) * Math.cos(a)); c.stroke();
  c.fillStyle = ink; c.beginPath(); c.arc(m, m, 6, 0, 2 * Math.PI); c.fill();
  c.fillStyle = muted; c.font = "28px system-ui"; c.textAlign = "center"; c.fillText(deg(o.yaw), m, m + 60);
  // tilts relative to face up (the chip's z points out of the bottom, so the filter's own roll is ~180 deg face up)
  const asin = v => Math.asin(Math.max(-1, Math.min(1, v)));
  kv($("#okv"), [["tilt to the back edge", deg(asin(g[1]))], ["tilt to the right (−X)", deg(asin(-g[0]))],
    ["face", g[2] >= 0 ? "up" : "down"], ["yaw (raw)", deg(o.yaw)],
    ["gravity (body)", o.gravity.map(v => v.toFixed(2)).join(", ")], ["updates", o.updates]]);
}
function drawClutch(cl, dv){
  const angle = !dv || dv.config.yaw_mode === "angle";
  const cmd = cl.command, on = cl.engaged && cmd, rule = css("--rule"), live = css("--live"), muted = css("--muted");
  $("#clutch").className = "ru-card" + (on ? "" : " off");
  $("#cstat").textContent = on ? "engaged" : "not engaged — no command";
  $("#cstat").className = "ru-pill " + (on ? "ru-ok" : "");
  // the pad: screen up = forward (vx > 0), screen right = strafe right (vy < 0, vy is left-positive)
  let c = $("#pad").getContext("2d"), W = 360, m = W / 2, R = 150;
  c.clearRect(0, 0, W, W);
  c.strokeStyle = rule; c.lineWidth = 2; c.beginPath(); c.arc(m, m, R, 0, 2 * Math.PI); c.stroke();
  c.beginPath(); c.moveTo(m - R, m); c.lineTo(m + R, m); c.moveTo(m, m - R); c.lineTo(m, m + R); c.stroke();
  c.fillStyle = muted; c.font = "22px system-ui"; c.textAlign = "center"; c.fillText("forward", m, 22);
  if (on){
    const x = m + (-cmd.vy) * R, y = m - cmd.vx * R;
    c.strokeStyle = live; c.lineWidth = 4; c.beginPath(); c.moveTo(m, m); c.lineTo(x, y); c.stroke();
    c.fillStyle = live; c.beginPath(); c.arc(x, y, 16, 0, 2 * Math.PI); c.fill();
  } else {
    c.strokeStyle = muted; c.lineWidth = 3; c.beginPath();                 // no command: a cross, not a centred dot
    c.moveTo(m - 18, m - 18); c.lineTo(m + 18, m + 18); c.moveTo(m + 18, m - 18); c.lineTo(m - 18, m + 18); c.stroke();
  }
  // the yaw bar: right = clockwise (wz < 0)
  c = $("#yawbar").getContext("2d"); const BW = 360, BH = 80, bm = BW / 2;
  c.clearRect(0, 0, BW, BH);
  c.strokeStyle = rule; c.lineWidth = 2; c.strokeRect(10, 20, BW - 20, BH - 40);
  c.beginPath(); c.moveTo(bm, 10); c.lineTo(bm, BH - 10); c.stroke();
  // angle: the turn since the press, full bar = half a turn; rate: the yaw-rate command
  const yv = !on ? 0 : angle ? Math.max(-1, Math.min(1, cmd.angles.yaw / Math.PI)) : cmd.wz;
  if (yv){ c.fillStyle = live; const w = -yv * (bm - 10); c.fillRect(Math.min(bm, bm + w), 22, Math.abs(w), BH - 44); }
  $("#yawcap").textContent = angle ? "yaw angle: the turn since the press, 1:1 (right = clockwise)"
                                   : "yaw rate (right = clockwise)";
  const pct = v => on ? (v * 100).toFixed(0) + " %" : "–";
  kv($("#ckv"), [["forward (vx)", pct(on && cmd.vx)], ["left (vy)", pct(on && cmd.vy)],
    angle ? ["yaw (turn, ccw)", on ? deg(cmd.angles.yaw) : "–"] : ["yaw rate (wz, ccw)", pct(on && cmd.wz)],
    ["tilt fwd / right", on ? deg(cmd.angles.tilt_fwd) + " / " + deg(cmd.angles.tilt_right) : "–"],
    ["turned", on ? deg(cmd.angles.yaw) : "–"]]);
}
function drawDrive(dv){
  if (!dv){ $("#drivecard").style.display = "none"; return; }
  const c = dv.config, k = dv.controller, s = dv.sent;
  $("#dstat").textContent = dv.status + (dv.reason ? ": " + dv.reason : "");
  $("#dstat").className = "ru-pill " + (dv.status === "driving" ? "ru-ok" : ["refused", "disarmed"].includes(dv.status) ? "ru-warn" : "");
  $("#dauto").checked = c.auto_drive;
  if (!dEdited && !["INPUT", "SELECT"].includes(document.activeElement.tagName)){
    $("#dctl").value = c.controller; $("#dspeed").value = c.max_speed; $("#domega").value = c.max_omega;
    $("#dyaw").value = c.yaw_mode;
  }
  kv($("#dkv"), [["config file", dv.config_file + (dv.config_error ? " (" + dv.config_error + ")" : "")],
    ["controller", k ? `${k.state}${k.parts ? " · " + k.parts.join(", ") : ""} · ${k.armed ? "armed" : "disarmed: " + (k.disarm_reason || "–")}${k.fault ? " · fault: " + k.fault : ""}` : "–"],
    ["sent", s ? `vx ${s.vx.toFixed(2)} · vy ${s.vy.toFixed(2)} m/s · ` + (s.yaw_target !== undefined
      ? `heading turned ${deg(s.turn)} of the remote's ${deg(s.turn_remote)} (ω ff ${s.omega_ff.toFixed(2)} rad/s)`
      : `ω ${s.omega.toFixed(2)} rad/s`) + ` (arm_seq ${dv.arm_seq}, ${dv.datagrams} datagrams)` : "nothing (not driving)"],
    ["drives / refusals", dv.drives + " / " + dv.refusals]]);
}
RU.sse("events", render);
</script></body></html>
"""
