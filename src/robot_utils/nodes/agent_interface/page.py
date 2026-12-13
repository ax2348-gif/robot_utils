"""agent page: the agent <-> robot dialogue, live view, controls and a command line for humans.
Relative URLs only. Agent-supplied text is rendered as text (never HTML)."""

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent navigation</title>
<link rel="stylesheet" href="common/ui.css">
<style>
.ru-wrap{max-width:1500px}
.layout{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px;align-items:start}
@media (max-width:1000px){.layout{grid-template-columns:1fr}}
#dialogue{height:calc(100vh - 230px);min-height:420px;overflow:auto;padding:6px;display:flex;flex-direction:column;gap:8px}
.turn{display:flex;gap:8px;align-items:flex-start}
.turn.robot{flex-direction:row-reverse}
.av{width:34px;flex:0 0 34px;height:34px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:20px;background:var(--bg);border:1px solid var(--line);overflow:hidden}
.av.small{display:inline-flex;vertical-align:middle;width:23px;height:23px;flex-basis:23px;font-size:15px}
.av.word{font-size:11px;overflow-wrap:anywhere;line-height:1;text-align:center}
#newSession{color:inherit;background:var(--card,#fff);border:1px solid var(--line);border-radius:12px;width:min(360px,84vw)}
#newSession::backdrop{background:#10172388}
#newSession form,#newSession label{display:grid;gap:6px}
#newSession form{gap:14px}
#newSession input{min-width:0;max-width:100%;box-sizing:border-box}
#preview .av{width:54px;height:54px}
#pictureError{color:var(--stop)}
.av img{width:100%;height:100%;object-fit:cover}
.bub{max-width:86%;border:1px solid var(--line);border-radius:10px;padding:6px 9px;background:var(--card,#fff);overflow-wrap:anywhere}
.turn.robot .bub{background:var(--bg)}
.bub.warn{border-color:var(--stop)}
.meta{font-size:11px;color:var(--muted)}
.call{font-family:ui-monospace,monospace;font-size:12px;font-weight:600}
.cmt{font-style:italic;margin:2px 0}
.kv{font-family:ui-monospace,monospace;font-size:12px;white-space:pre-wrap;margin:2px 0}
.wl{color:var(--stop);font-size:12.5px;font-weight:600}
.thumbs{display:flex;gap:6px;flex-wrap:wrap;margin-top:4px}
.thumbs img{height:110px;border-radius:4px;cursor:zoom-in;border:1px solid var(--line)}
details summary{cursor:pointer;font-size:11px;color:var(--muted)}
#cmd{flex:1;font-family:ui-monospace,monospace}
.live img{width:100%;border-radius:6px;display:block;background:#111}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:9}
#zoom img{max-width:96vw;max-height:94vh}
.sbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0 6px}
.sbar .info{flex:1;min-width:180px;font-size:13px}
#release.held{border-color:var(--caution);color:var(--caution);font-weight:600}
.banner{background:var(--caution-bg);border:1px solid var(--caution);border-radius:6px;padding:4px 8px;margin-bottom:6px;font-size:13px;display:none}
#sessions{display:none;max-height:300px;overflow:auto;margin-bottom:6px}
#sessions table{width:100%;border-collapse:collapse;font-size:13px}
#sessions td,#sessions th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:left}
</style><script src="../../themes/theme.js"></script>
</head><body data-page="agent_interface"><div id="band"></div><div class="ru-wrap">
<div class="ru-row ru-head">
  <h2 style="margin:6px 0">Agent navigation <span id="who" class="ru-pill">no session</span> <span id="held" class="ru-pill ru-warn" hidden></span></h2>
  <div class="ru-row"><span id="status" class="ru-muted"></span><a class="ru-muted" href="guide.md">guide.md</a><a class="ru-muted" href="docs">API docs</a><span id="estop"></span></div>
</div>
<div id="err" class="ru-err"></div>
<div class="layout ru-body">
  <div class="ru-card" data-panel="dialogue" data-role="control">
    <div class="sbar"><span class="info" id="sinfo">no session</span>
      <button class="ru" id="snew" title="Open a session as the human operator">New session</button>
      <button class="ru" id="send_s" title="End the live session (disables motion)">End session</button>
      <button class="ru" id="sclear" title="Hide the turns shown so far (nothing is deleted)">Clear view</button>
      <a class="ru" id="sexport" href="#" title="Download the session: log.jsonl, thumbnails, metadata">Export</a>
      <button class="ru" id="slist">Sessions ▾</button></div>
    <div id="sessions" class="ru-card"></div>
    <div class="banner" id="banner"></div>
    <div id="dialogue"></div>
    <div class="ctl"><input id="cmd" placeholder="command as a human, e.g. look grid · zoom box 200 120 360 240 values=xz · region box 200 10 350 80 · goal 0.5 0 90d · help">
      <button class="ru" id="send">Send</button></div>
  </div>
  <div class="ru-side">
    <div class="ru-card" data-panel="state" data-role="control">
      <div class="ctl">
        <button class="ru" id="enable">Enable</button><button class="ru" id="disable">Disable</button>
        <button class="ru" id="stop">Stop</button><button class="ru" id="release">Release hold</button>
        <label>profile <select id="profile"></select></label>
        <label title="every goal has the stop reflex (off: goals choose)"><input type="checkbox" id="reflex" checked> force stop reflex</label>
        <label title="every arm servo aligns the wheels first (off: the call chooses)"><input type="checkbox" id="align"> force wheel alignment</label>
      </div>
      <div class="ctl">
        <span id="personaIcon"></span><label>Persona <select id="persona" disabled></select></label>
        <a id="field" target="_blank" rel="noopener" hidden>Field memory</a>
        <span id="blank" class="ru-muted" hidden>No field memory. Use a new chat and session for zero-shot trials.</span>
      </div>
      <div class="ctl" title="limits on the agent's arm trajectories (relative to the hand's pose when it starts one)">
        arm trajectories:
        <label title="the path stays inside this sphere around its start">radius <input type="number" id="tl_radius" step="1" min="1" max="30" style="width:4em"> cm</label>
        <label>speed <input type="number" id="tl_speed" step="1" min="1" max="20" style="width:4em"> cm/s</label>
        <label>turn <input type="number" id="tl_rot" step="5" min="5" max="90" style="width:4em">°</label>
        <label>≤ <input type="number" id="tl_dur" step="1" min="1" max="10" style="width:3.5em"> s</label>
        <label title="the TCP stays this far ahead of the base's front edge all along (0: beyond the footprint; negative: that much inside)">TCP past front <input type="number" id="tl_front" step="1" min="-30" max="30" style="width:4em"> cm</label>
        <button class="ru" id="tl_set">Set</button>
      </div>
      <div class="kv" id="state"></div>
    </div>
    <div class="ru-card live" data-panel="view" data-role="view"><b>Latest view</b> <span class="ru-muted" id="snapinfo"></span>
      <div class="row2"><img id="liveimg" alt=""><img id="livebev" alt=""></div>
    </div>
  </div>
</div>
</div>
<dialog id="newSession" aria-labelledby="newTitle">
  <form id="sessionForm">
    <strong id="newTitle">New session</strong>
    <label>Session name <input id="agentName" value="operator" required autofocus></label>
    <div class="ctl"><span id="preview"></span>
      <label>Avatar <input id="avatarText" placeholder="Emoji or short text" maxlength="16"></label>
    </div>
    <label>Choose a picture <input type="file" id="picture" accept="image/png,image/jpeg,image/webp"></label>
    <span class="ru-muted">Pictures are cropped to a square and saved with the session.</span>
    <div class="ctl"><button type="button" class="ru" id="useDefault">Use persona avatar</button>
      <span id="openingPersona"></span></div>
    <span role="alert" id="pictureError" hidden></span>
    <div class="ctl" style="justify-content:flex-end">
      <button type="button" class="ru" id="cancelNew">Cancel</button>
      <button class="ru" id="openNew">Open session</button>
    </div>
  </form>
</dialog>
<div id="zoom"><img alt=""></div>
<script src="common/ui.js"></script>
<script>
const $ = s => document.querySelector(s);
const err = m => $("#err").textContent = m || "";
const H = {"X-Operator": "human"};
const human = async (path, body) => { try { err(""); return await RU.api(path, {method: "POST", headers: H, body: body || {}}); } catch(e){ err(e.message); } };
$("#enable").onclick = () => human("enable");
$("#disable").onclick = () => human("disable");
$("#stop").onclick = () => human("stop");
$("#release").onclick = () => human("release");
// the shared e-stop, sent as the human operator (agent latches its hold too)
const estop = RU.estopButton($("#estop"), {headers: H, body: {reason: "page button"}});
const band = RU.stateBand($("#band"));
let persona = null, changing = false;
function showPersona(info){
  const select = $("#persona");
  if (!persona) for (const [id, label] of Object.entries(info.choices)) select.add(new Option(label, id));
  if (persona?.active !== info.active){
    $("#personaIcon").replaceChildren(badge(info.avatar, true));
    $("#field").hidden = !info.memory;
    if (info.memory) $("#field").href = info.memory; else $("#field").removeAttribute("href");
    $("#blank").hidden = !!info.memory;
    persona = info;
    if ($("#newSession").open) preview();
  }
  if (!changing && select.value !== info.active) select.value = info.active;
  select.disabled = changing;
}
$("#persona").onchange = async e => {
  changing = e.target.disabled = true;
  const result = await human("persona/" + encodeURIComponent(e.target.value));
  changing = false;
  showPersona(result || persona);
};
$("#reflex").onchange = e => human("reflex?force=" + e.target.checked);
$("#align").onchange = e => human("alignment?force=" + e.target.checked);
$("#profile").onchange = e => human("profile/" + e.target.value);
function showLimits(l){ if (!l) return; $("#tl_radius").value = Math.round(l.radius_m * 100); $("#tl_speed").value = Math.round(l.max_speed * 100);
  $("#tl_rot").value = Math.round(l.max_rotation_deg); $("#tl_dur").value = l.max_duration_s; $("#tl_front").value = Math.round(l.min_tcp_past_front_m * 100); }
$("#tl_set").onclick = async () => { const r = await human("trajectory/limits", {radius_m: +$("#tl_radius").value / 100,
  max_speed: +$("#tl_speed").value / 100, max_rotation_deg: +$("#tl_rot").value, max_duration_s: +$("#tl_dur").value,
  min_tcp_past_front_m: +$("#tl_front").value / 100}); if (r) showLimits(r.limits); };
async function sendCmd(){ const t = $("#cmd").value.trim(); if (!t) return;
  try { err(""); await RU.api("chat", {method: "POST", headers: H, body: {text: t}}); $("#cmd").value = ""; } catch(e){ err(e.message); } }
$("#send").onclick = sendCmd; $("#cmd").addEventListener("keydown", e => { if (e.key === "Enter") sendCmd(); });
$("#zoom").onclick = () => $("#zoom").style.display = "none";
function zoom(src){ $("#zoom img").src = src; $("#zoom").style.display = "flex"; }

let session = null, last = 0, viewing = null, hideBefore = 0;
let pulling = false, again = false, gen = 0;   // one /log request at a time; gen moves on when the view resets
function fmtTime(w){ return w ? new Date(w * 1000).toLocaleString() : "–"; }
function sessionInfo(){
  const s = session;
  $("#sinfo").replaceChildren(s ? badge(s.avatar, true) : "", s ?
    ` live: ${s.agent} · ${s.id} · started ${new Date(s.started * 1000).toLocaleTimeString()}` : "no live session");
  const ex = $("#sexport"), sid = viewing ? viewing.id : s && s.id;
  ex.href = sid ? "sessions/" + sid + "/export.zip" : "#"; ex.style.opacity = sid ? 1 : 0.4;
}
function resetDialogue(){ $("#dialogue").innerHTML = ""; }
const dialog = $("#newSession"), picture = $("#picture"), avatarText = $("#avatarText");
let photo = "";
function preview(){
  $("#openingPersona").textContent = persona?.active || "";
  $("#preview").replaceChildren(badge(photo || avatarText.value || persona?.avatar));
}
function clearPhoto(){
  photo = picture.value = "";
  $("#pictureError").hidden = true;
  $("#openNew").disabled = false;
  preview();
}
$("#snew").onclick = () => {
  $("#sessionForm").reset();
  clearPhoto();
  $("#openNew").textContent = session ? "Replace live session" : "Open session";
  dialog.showModal();
};
$("#cancelNew").onclick = () => dialog.close();
$("#useDefault").onclick = () => { avatarText.value = ""; clearPhoto(); };
avatarText.oninput = clearPhoto;
picture.onchange = async () => {
  const file = picture.files[0];
  if (!file) return clearPhoto();
  $("#openNew").disabled = true;
  $("#pictureError").hidden = true;
  try {
    const bitmap = await createImageBitmap(file);
    try {
      if (file !== picture.files[0]) return;
      const size = Math.min(bitmap.width, bitmap.height), canvas = el("canvas");
      canvas.width = canvas.height = 96;
      canvas.getContext("2d").drawImage(bitmap, (bitmap.width-size)/2, (bitmap.height-size)/2, size, size, 0, 0, 96, 96);
      photo = canvas.toDataURL("image/webp", 0.85);
      avatarText.value = "";
      preview();
      $("#openNew").disabled = false;
    } finally { bitmap.close(); }
  } catch(e) {
    if (file !== picture.files[0]) return;
    $("#pictureError").textContent = "Could not read that picture. Choose another image or use the persona avatar.";
    $("#pictureError").hidden = false;
  }
};
$("#sessionForm").onsubmit = async e => {
  e.preventDefault();
  if ($("#openNew").disabled) return;
  if (session && !confirm("End the live session and replace it? This disables motion.")) return;
  $("#openNew").disabled = true;
  const result = await human("session", {agent: $("#agentName").value.trim() || "operator", avatar: photo || avatarText.value});
  $("#openNew").disabled = false;
  if (result) dialog.close();
  else { $("#pictureError").textContent = $("#err").textContent; $("#pictureError").hidden = false; }
};
$("#send_s").onclick = async () => { if (!confirm("End the live session? (motion is disabled)")) return;
  try { err(""); await RU.api("session", {method: "DELETE", headers: H}); } catch(e){ err(e.message); } };
$("#sclear").onclick = () => { hideBefore = last; resetDialogue(); };
$("#slist").onclick = () => { const p = $("#sessions"); p.style.display = p.style.display === "block" ? "none" : "block"; if (p.style.display === "block") listSessions(); };
async function listSessions(){
  const rows = await RU.api("sessions"), p = $("#sessions"); p.innerHTML = "";
  const t = el("table"), hr = el("tr"); ["", "session", "agent", "opening persona", "started", "turns", "size", ""].forEach(h => hr.appendChild(el("th", "", h))); t.appendChild(hr);
  for (const s of rows){ const r = el("tr");
    r.appendChild(el("td", "", s.live ? "● live" : ""));
    r.appendChild(el("td", "", s.id));
    const agent = el("td"); agent.append(badge(s.avatar, true), " " + s.agent); r.appendChild(agent);
    r.appendChild(el("td", "", s.persona || "–"));
    r.appendChild(el("td", "", fmtTime(s.started))); r.appendChild(el("td", "", s.turns ?? "?")); r.appendChild(el("td", "", ((s.bytes || 0) / 1024).toFixed(0) + " KB"));
    const a = el("td"); const v = el("button", "ru", s.live ? "Live" : "View"); v.onclick = () => s.live ? backToLive() : viewSession(s.id); a.appendChild(v);
    const x = el("a", "ru", "Export"); x.href = "sessions/" + s.id + "/export.zip"; a.appendChild(x);
    if (!s.live){ const d = el("button", "ru", "Delete"); d.onclick = async () => { if (!confirm("Delete session " + s.id + " permanently (transcript and thumbnails)? This cannot be undone.")) return;
      try { await RU.api("sessions/" + s.id, {method: "DELETE", headers: H}); listSessions(); } catch(e){ err(e.message); } }; a.appendChild(d); }
    r.appendChild(a); t.appendChild(r); }
  if (!rows.length) p.appendChild(el("div", "ru-muted", "no stored sessions")); else p.appendChild(t);
}
async function viewSession(sid){
  const r = await RU.api("sessions/" + sid); viewing = r.session; gen++; resetDialogue();
  const b = $("#banner"); b.style.display = "block"; b.textContent = "";
  b.appendChild(el("span", "", `Viewing stored session ${sid} (${r.turns.length} turns, thumbnails only). `));
  const back = el("a", "", "Back to live"); back.href = "#"; back.onclick = e => { e.preventDefault(); backToLive(); }; b.appendChild(back);
  const keep = session; session = r.session; r.turns.forEach(t => renderTurn(t, true)); session = keep; sessionInfo();
  $("#sessions").style.display = "none";
}
function backToLive(){ viewing = null; gen++; $("#banner").style.display = "none"; resetDialogue(); last = 0; $("#sessions").style.display = "none"; sessionInfo(); pull(); }
function el(tag, cls, text){ const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function badge(value = "🤖", small = false){
  const a = el("span", small ? "av small" : "av");
  if (value.startsWith("data:image/")){
    const i = el("img"); i.alt = ""; i.onerror = () => a.textContent = "🤖"; i.src = value; a.appendChild(i);
  } else { a.textContent = value; if ([...value].length > 2) a.classList.add("word"); }
  return a;
}
function avatar(actor){
  return badge(actor === "robot" ? "🛞" : actor === "human" ? "🧑" : session?.avatar);
}
const SUM = {look: ["snapshot", "pose_world", "depth_fraction", "mode", "moving"],
  query_region: ["query", "with_depth", "base", "world", "range_m", "touches_image_edge"],
  query_line: ["query", "length_m", "tilt_from_horizontal_deg", "rms_m", "inlier_fraction", "base", "world"],
  query_plane: ["query", "orientation", "width_m", "height_m", "rms_m", "inlier_fraction", "base", "world", "touches_image_edge"],
  plan_check: ["goal", "check"], plan_approach: ["proposal", "goal"], goal: ["goal_id", "goal", "check"],
  enable: ["profile", "caps"], session: ["session", "profile"]};
function short(o, keys){ const out = {}; for (const k of keys) if (o[k] !== undefined) out[k] = o[k]; return out; }
function fmt(o){ return JSON.stringify(o, (k, v) =>
  k === "avatar" && typeof v === "string" && v.startsWith("data:image/") ? "[image]" :
  v === null || v === false && k === "grid" ? undefined : typeof v === "number" ? Math.round(v * 1000) / 1000 : v, 1)
  .replace(/\n\s*/g, " ").replace(/^\{ ?|\}$/g, ""); }
function renderTurn(t, stored){
  const box = $("#dialogue");
  const caller = t.actor === "robot" ? null : t.actor;
  const sid = t.session || (session && session.id);
  const imgs = (t.thumbs && t.thumbs.length && sid) ? t.thumbs.map(f => ["sessions/" + sid + "/thumbs/" + f, null]) : [];
  if (!stored) (t.images || []).forEach((n, i) => { if (imgs[i]) imgs[i][1] = "images/" + n; else imgs.push(["images/" + n, "images/" + n]); });
  const time = new Date(t.wall * 1000).toLocaleTimeString();
  if (caller){                                            // the call
    const row = el("div", "turn " + caller), b = el("div", "bub");
    row.appendChild(avatar(caller));
    b.appendChild(el("div", "meta", (caller === "human" ? "human" : (session && session.agent) || "agent") + " · " + time + " · #" + t.n));
    b.appendChild(el("div", "call", t.kind + (Object.keys(t.request || {}).length ? " " + fmt(t.request) : "")));
    if (t.comment) b.appendChild(el("div", "cmt", "“" + t.comment + "”"));
    row.appendChild(b); box.appendChild(row);
  }
  const r = t.reply || {}, row = el("div", "turn robot"), b = el("div", "bub" + (t.level === "warn" ? " warn" : ""));
  row.appendChild(avatar("robot"));
  b.appendChild(el("div", "meta", "robot · " + time + (caller ? "" : " · #" + t.n)));
  if (r.message) b.appendChild(el("div", "", r.message));
  if (r.error) b.appendChild(el("div", "wl", "✗ " + r.error));
  const warns = (r.warnings || []).concat(r.check && r.check.warnings && !r.warnings ? r.check.warnings : []).concat(r.warning ? [r.warning] : []);
  warns.forEach(w => b.appendChild(el("div", "wl", "⚠ " + w)));
  if (r.help) b.appendChild(el("div", "kv", r.help));
  const keys = SUM[t.kind];
  if (keys && !r.error) b.appendChild(el("div", "kv", fmt(short(r, keys))));
  if (imgs.length){ const th = el("div", "thumbs");
    imgs.forEach(([src, full]) => { const i = document.createElement("img"); i.src = src; i.loading = "lazy";
      i.onclick = () => zoom(full || src); th.appendChild(i); }); b.appendChild(th); }
  const d = document.createElement("details"); d.appendChild(el("summary", "", "full reply"));
  d.appendChild(el("div", "kv", JSON.stringify(r, null, 1))); b.appendChild(d);
  row.appendChild(b); box.appendChild(row);
  if (stored) return;
  if (t.kind === "look" && r.image){ $("#liveimg").src = r.image; $("#livebev").src = r.bev;
    $("#snapinfo").textContent = r.snapshot + " · pose " + fmt(r.pose_world || "–"); }
  else if (r.overlay){ $("#liveimg").src = r.overlay; if (r.bev) $("#livebev").src = r.bev; }
  else if (r.bev){ $("#livebev").src = r.bev; }
}
async function pull(){
  if (viewing) return;
  if (pulling){ again = true; return; }                   // one more pull after the one in flight, never a pile
  pulling = true; again = false; const g = gen;
  try {
    const r = await RU.api("log?since=" + last);
    if (g !== gen || viewing) return;                       // the view was reset while it was in flight: stale turns
    const sid = r.session ? r.session.id : null;
    if ((session ? session.id : null) !== sid && sid){ session = r.session; resetDialogue(); }
    else if (!sid) session = null;
    sessionInfo();
    const box = $("#dialogue"), atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    for (const t of r.turns){
      if (t.n <= last) continue;
      last = t.n;
      // the live view shows the live session's turns (and, without a session, the unattached ones)
      if (t.n <= hideBefore || (sid ? t.session !== sid : t.session)) continue;
      renderTurn(t);
    }
    if (atBottom) box.scrollTop = box.scrollHeight;
  } finally { pulling = false; if (again) pull(); }
}
RU.api("state").then(s => { if (!persona) showPersona(s.persona); const p = $("#profile");
  for (const n of Object.keys(s.profiles)){ const o = el("option", "", n); o.value = n; p.appendChild(o); } p.value = s.profile;
  $("#reflex").checked = s.reflex.force; $("#align").checked = s.alignment.force; showLimits(s.trajectory_limits); });
RU.sse("events", s => {
  showPersona(s.persona);
  estop.update(s);
  band.update(s, {live: ["moving", "holding", "braking"].includes(s.servo), liveText: "servo " + s.servo});
  $("#enable").disabled = !!s.chocked;
  $("#enable").title = s.chocked ? "Chocked: an admin removes the chock over SSH" : "";
  const who = $("#who");
  if (who.dataset.started !== String(s.session?.started)){
    who.dataset.started = String(s.session?.started);
    who.replaceChildren(s.session ? badge(s.session.avatar, true) : "", s.session ? " " + s.session.agent : "no session");
  }
  const L = s.latest || {}, f = v => v === null || v === undefined ? "–" : Number(v).toFixed(3);
  $("#status").textContent = `servo ${s.servo || "?"}${s.enabled_by ? " · enabled by " + s.enabled_by : ""}`;
  // the human hold: the agent can't enable, move the base or the arm until it is released
  const held = s.latch ? "held: " + s.latch.why : "";
  $("#held").hidden = !held; $("#held").textContent = held;
  $("#held").title = held ? "The agent gets 423 on enable, goals and arm moves until you release it (or enable as the human)" : "";
  $("#release").disabled = !held; $("#release").classList.toggle("held", !!held);
  $("#release").title = held ? "Let the agent enable and move again" : "Nothing is held";
  if (!s.chocked) $("#enable").title = held ? "Enabling as the human also releases the hold" : "";
  $("#state").textContent = `pose ${s.pose_world ? s.pose_world.map(f).join(", ") : "–"}   twist ${f(L.vx)}, ${f(L.vy)}, ${f(L.omega)}` +
    (s.reflex ? `\n⚠ ${s.reflex}` : "");
  if (s.turns > last || ((s.session && s.session.id) !== (session && session.id))) pull();
});
pull();
</script></body></html>
"""
