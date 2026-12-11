"""The ik_wbc page: the WBC's page (the same state, plots, control, slots and config cards) with its own title and
an **IK settings** card (``GET`` / ``POST /ik/settings``): the elbow mode, rest_q per arm in degrees, the IK
parameters, the walk floor, the velocity feedforward and the base gain, with the notes where Anvil's reference is
silent. Relative URLs only."""

from ..wbc.page import PAGE as WBC_PAGE

CARD = r"""<div class="ru-card" data-panel="ik" data-role="config"><b>IK settings</b>
  <span class="ru-muted">only while disabled; persisted (<span id="ikfile">–</span>)</span>
  <div class="ctl"><button class="ru" id="ikapply">Apply</button><button class="ru" id="ikrevert">Revert edits</button>
    <button class="ru" id="ikanvil" title="Anvil's teleop arm layer: their elbow rule and rest pose, the IK defaults, floor 0.09 m/s, TCP cap 1.5 m/s, no velocity feedforward (base gain kept)">Anvil preset</button>
    <button class="ru" id="ikdefaults" title="the defaults (base gain kept)">Defaults</button>
    <span class="ru-muted" id="ikmsg"></span></div>
  <div class="cfg" id="ik"></div>
  <div class="ru-muted" id="ikhint"></div>
  <div class="ru-muted" id="iknotes" style="font-size:12px"></div>
</div>
"""

SCRIPT = r"""<script>
(() => {
const $ = s => document.querySelector(s);
const deg = r => (r * 180 / Math.PI), rad = d => (d * Math.PI / 180);
const LABEL = {elbow_mode: "elbow mode", max_iterations: "max iterations", residual_m: "residual (m)",
  residual_rad: "residual (rad; empty = one weighted residual)", rot_weight: "rotation weight (m per rad; empty = |tcp|)", step_ik_iters: "step limiter: stepped solve iterations", damping_lambda_sq: "damping λ²", rest_gain: "rest gain (per solve step)",
  rest_gain_match: "rest gain at Anvil's 500 Hz time constant", floor: "walk floor (m/s)",
  vel_ff: "velocity feedforward (0..1)", k_base: "base gain (1/s)", tcp_max_mps: "TCP speed cap (m/s)", base_deadzone_m: "base position dead zone (m)", base_ff_min: "base feedforward floor (m/s)", base_ff_min_omega: "base yaw-rate feedforward floor (rad/s)", walk: "command follows the IK by (step | anvil)", gap_half_life: "step limiter: the gap halves in (s)", step_tube: "step limiter: trust-region radius around the straight step (m at the tips)", walk_acc_free: "step limiter: joints without a speed-up limit (e.g. 5,6,7)", walk_acc_scale: "step limiter: speed-ups (share of the arm's acceleration caps; 0 = none)", ff_mid: "feedforward: half at this fingertip speed (m/s; 0 = always full)", ff_width: "feedforward: transition width (m/s)", limit_mode: "joint ranges (smooth: a cost easing off near them | hold: Anvil's)", limit_margin: "joint ranges: the cost starts this far away (rad)", limit_damping: "joint ranges: the cost at the range"};
const NULLABLE = ["rot_weight", "residual_rad"];   // empty = null (the default rule)
let doc = null;
function render(d){
  doc = d;
  const s = d.settings, parts = [];
  for (const k of Object.keys(s)){
    if (k === "rest_q") continue;
    const v = s[k], t = `${k}; default ${d.defaults[k]}`;
    const CHOICES = {elbow_mode: ["anvil", "humanlike"], walk: ["step", "anvil"], limit_mode: ["smooth", "hold"]};
    if (CHOICES[k]) parts.push(`<label title="${t}"><span>${LABEL[k]}</span><select data-k="${k}">` +
      CHOICES[k].map(o => `<option${o === v ? " selected" : ""}>${o}</option>`).join("") + `</select></label>`);
    else if (typeof v === "boolean") parts.push(`<label title="${t}"><span>${LABEL[k] || k}</span><input type="checkbox" data-k="${k}"${v ? " checked" : ""}></label>`);
    else parts.push(`<label title="${t}"><span>${LABEL[k] || k}</span><input data-k="${k}" value="${v === null ? "" : v}"></label>`);
  }
  parts.push(`<h4>rest_q per arm (degrees; empty = Anvil's OpenArm v2 rest, else zeros)</h4>`);
  for (const [e, a] of Object.entries(d.arms)){
    const q = s.rest_q[e];
    const lim = a.lo ? `limits ${a.lo.map(x => deg(x).toFixed(0)).join(", ")} .. ${a.hi.map(x => deg(x).toFixed(0)).join(", ")}°` : "inactive";
    parts.push(`<label style="grid-column:1/-1" title="${lim}"><span>${e} (${a.dof} joints)</span><input style="width:60%" data-rest="${e}" value="${q ? q.map(x => deg(x).toFixed(1)).join(", ") : ""}"></label>`);
  }
  $("#ik").innerHTML = parts.join("");
  $("#ik").querySelectorAll("input,select").forEach(i => { i.disabled = !d.editable; i.oninput = i.onchange = () => i.classList.add("dirty"); });
  $("#ikapply").disabled = $("#ikanvil").disabled = $("#ikdefaults").disabled = !d.editable;
  $("#ikmsg").textContent = d.editable ? "" : d.why_not;
  $("#ikfile").textContent = d.file || "memory only";
  $("#ikhint").textContent = "operator elbow hint: " + d.elbow_hint + (d.load_error ? " — load error: " + d.load_error : "");
  $("#iknotes").textContent = "Anvil mode: " + d.notes.source + ". Where ours differs: " + d.notes.ours.join("; ") + ".";
}
$("#ikapply").onclick = async () => {
  const ch = {};
  $("#ik").querySelectorAll("[data-k].dirty").forEach(i => { const k = i.dataset.k, cur = doc.settings[k];
    ch[k] = i.type === "checkbox" ? i.checked : Array.isArray(cur) ? i.value.split(/[ ,]+/).filter(Boolean).map(Number)
      : NULLABLE.includes(k) ? (i.value.trim() === "" ? null : Number(i.value))
      : (typeof cur === "number" ? Number(i.value) : i.value); });
  const rest = {...doc.settings.rest_q}; let restCh = false;
  $("#ik").querySelectorAll("[data-rest].dirty").forEach(i => { restCh = true;
    const t = i.value.trim(); if (t === "") delete rest[i.dataset.rest];
    else rest[i.dataset.rest] = t.split(/[ ,]+/).filter(Boolean).map(x => rad(Number(x))); });
  if (restCh) ch.rest_q = rest;
  if (!Object.keys(ch).length){ $("#ikmsg").textContent = "nothing changed"; return; }
  try { $("#err").textContent = ""; render(await RU.api("ik/settings", {method: "POST", body: ch})); $("#ikmsg").textContent = "applied: " + Object.keys(ch).join(", "); }
  catch(e){ $("#err").textContent = e.message; }
};
$("#ikrevert").onclick = () => RU.api("ik/settings").then(render);
const preset = async name => {
  try { $("#err").textContent = ""; render(await RU.api("ik/settings", {method: "POST", body: {preset: name}})); $("#ikmsg").textContent = "preset applied: " + name; }
  catch(e){ $("#err").textContent = e.message; }
};
$("#ikanvil").onclick = () => preset("anvil");
$("#ikdefaults").onclick = () => preset("defaults");
let wasEditable = null;
const poll = () => RU.api("ik/settings").then(d => { if (d.editable !== wasEditable || !$("#ik .dirty")) { wasEditable = d.editable; render(d); } }).catch(() => {});
poll(); setInterval(poll, 2000);
})();
</script></body></html>"""

_MARKS = ("<title>Whole-body control</title>", '<h2 style="margin:6px 0">Whole-body control ',
          '<div class="ru-card" data-panel="config" data-role="config">', "</script></body></html>")
assert 'data-page="qp_wbc"' in WBC_PAGE, "ik_wbc page: the WBC page's data-page changed"
for _m in _MARKS:                                  # the WBC page changed under us: fail at import, not in the browser
    assert _m in WBC_PAGE, f"ik_wbc page: the WBC page has no {_m!r}"

PAGE = (WBC_PAGE.replace(_MARKS[0], "<title>IK whole-body control</title>")
        .replace(_MARKS[1], '<h2 style="margin:6px 0">IK whole-body control ')
        .replace('data-page="qp_wbc"', 'data-page="ik_wbc"')
        .replace(_MARKS[2], CARD + _MARKS[2], 1)
        .replace(_MARKS[3], "</script>" + SCRIPT))
