"""The remote node's page (relative URLs only): the link (device, connects, losses), the button (a lamp lit while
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
.px.cur{outline:2px solid var(--ink);outline-offset:1px}
.px:disabled{cursor:not-allowed;opacity:.5}
.log{font-size:12px;max-height:200px;overflow:auto}
.log .warn{color:var(--caution)} .log .error{color:var(--stop)}
</style><script src="../../themes/theme.js"></script>
</head><body data-page="remote"><div id="band"></div><div class="ru-wrap">
<div class="ru-row ru-head">
  <h2 style="margin:6px 0;display:flex;gap:8px;align-items:center">Remote <span id="state" class="ru-pill">…</span></h2>
  <a class="ru-muted" href="docs">API docs</a>
</div>
<div id="err" class="ru-err"></div>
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
    <div class="ru-card"><b>LED grid</b> <span class="ru-muted" style="font-size:12px">click a pixel to toggle it</span>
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
  st.grid.pixels.forEach((on, i) => {
    cells[i].className = "px" + (on ? " on" : "") + (st.grid.echo && i === st.grid.cursor ? " cur" : "");
  });                                          // editable while away too: the node writes the grid on reconnect
  $("#echo").checked = st.grid.echo;
  kv($("#gstat"), [["writes", st.grid.writes + (st.grid.write_errors ? ` (${st.grid.write_errors} failed)` : "")],
    ["last write", ago(st.grid.last_write_ago_s)]]);
  $("#log").replaceChildren(...st.events.slice().reverse().map(e => el("div", {className: e.level,
    textContent: tod(e.wall) + "  " + e.msg})));
}
RU.sse("events", render);
</script></body></html>
"""
