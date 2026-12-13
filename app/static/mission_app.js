// Shared by index.html (final settings, locked) and dev.html (editable settings + filter comparison).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Replay } from "./replay.js";

const $ = (id) => document.getElementById(id);
const DEV = document.body.dataset.dev === "1";

// Viewer colours (light theme). Retune here.
const THEME = {
  background: 0xefe8de,
  hangarFill: 0xa79684, hangarFillOpacity: 0.10, hangarEdges: 0xb4a38f,
  ptsLow: 0x3f7ca8, ptsHigh: 0xd98c3f,                       // point cloud height gradient
  paths: [0xd9822b, 0x3f9d6b, 0x8e63c9, 0xd9577a, 0x4f7fd6], // one per platform
  collision: 0xd64545,
  overlay: 0x5aa77c,                                          // ground-truth object overlay
  ambient: 0.85, sun: 0.55,
};

// ---------------- viewer ----------------
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(THEME.background);
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1000);
camera.up.set(0, 0, 1);
camera.position.set(75, -75, 50);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 10);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, THEME.ambient));
const dl = new THREE.DirectionalLight(0xffffff, THEME.sun);
dl.position.set(30, -40, 80);
scene.add(dl);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
let replay = null;                 // set once the colour helper exists (below)
(function loop(now) { controls.update(); replay?.update(now); renderer.render(scene, camera); requestAnimationFrame(loop); })(performance.now());

const b64ToBuf = (s) => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
function meshGeometry(m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(b64ToBuf(m.vertices)), 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(b64ToBuf(m.faces)), 1));
  g.computeVertexNormals();
  return g;
}
function dispose(obj) {
  if (!obj) return;
  scene.remove(obj);
  obj.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
}

const layers = { hangar: null, pts: null, paths: null, col: null, obj: null };
const toggles = { hangar: $("tHangar"), pts: $("tPts"), paths: $("tPaths"), col: $("tCol"), obj: $("tObj") };
function applyVisibility() {
  for (const k in layers) {
    if (k === "pts" && replay?.rep) { replay.setPtsOn(toggles.pts.checked); continue; }   // playback owns point visibility
    if (layers[k]) layers[k].visible = toggles[k].checked;
  }
}
Object.values(toggles).forEach(t => t.addEventListener("change", applyVisibility));

async function loadHangar() {
  const res = await fetch("/api/hangar");
  if (!res.ok) throw new Error((await res.json()).detail || "Hangar unavailable");
  const g = meshGeometry(await res.json());
  const grp = new THREE.Group();
  grp.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({
    color: THEME.hangarFill, transparent: true, opacity: THEME.hangarFillOpacity, side: THREE.DoubleSide, depthWrite: false })));
  grp.add(new THREE.LineSegments(new THREE.EdgesGeometry(g, 25),
    new THREE.LineBasicMaterial({ color: THEME.hangarEdges, transparent: true, opacity: 0.8 })));
  layers.hangar = grp;
  scene.add(grp);
  applyVisibility();
}

const PLATFORM_COLORS = THEME.paths;
let platformOrder = [];
const colorFor = (pid) => {
  let i = platformOrder.indexOf(pid); if (i < 0) { platformOrder.push(pid); i = platformOrder.length - 1; }
  return PLATFORM_COLORS[i % PLATFORM_COLORS.length];
};
replay = new Replay(scene, THEME, colorFor);

function showResult(res) {
  for (const k of ["pts", "paths", "col", "obj"]) { dispose(layers[k]); layers[k] = null; }

  const pos = new Float32Array(b64ToBuf(res.points));
  let zmin = Infinity, zmax = -Infinity;
  for (let i = 2; i < pos.length; i += 3) { zmin = Math.min(zmin, pos[i]); zmax = Math.max(zmax, pos[i]); }
  const col = new Float32Array(pos.length);
  const c0 = new THREE.Color(THEME.ptsLow), c1 = new THREE.Color(THEME.ptsHigh), c = new THREE.Color();
  for (let i = 0; i < pos.length; i += 3) {
    c.copy(c0).lerp(c1, (pos[i + 2] - zmin) / Math.max(zmax - zmin, 1e-6));
    col.set([c.r, c.g, c.b], i);
  }
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  pg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  layers.pts = new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.18, vertexColors: true }));
  scene.add(layers.pts);

  const pathGrp = new THREE.Group();
  platformOrder = Object.keys(res.replay?.platforms || res.paths).sort();
  Object.entries(res.paths).forEach(([pid, p]) => {
    const color = colorFor(pid);
    const g = new THREE.BufferGeometry().setFromPoints(p.map(v => new THREE.Vector3(...v)));
    pathGrp.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color })));
    pathGrp.add(new THREE.Points(g.clone(), new THREE.PointsMaterial({ color, size: 0.5 })));
  });
  layers.paths = pathGrp;
  scene.add(pathGrp);

  const colGrp = new THREE.Group();
  for (const k of (res.replay ? [] : res.collisions)) {    // with a replay, collision markers appear at their time
    const s = new THREE.Mesh(new THREE.SphereGeometry(0.9, 16, 12),
      new THREE.MeshBasicMaterial({ color: THEME.collision, transparent: true, opacity: 0.85 }));
    s.position.set(...k.point);
    colGrp.add(s);
  }
  layers.col = colGrp;
  scene.add(colGrp);
  setupPlayback(res);

  layers.obj = new THREE.Mesh(meshGeometry(res.object_overlay), new THREE.MeshStandardMaterial({
    color: THEME.overlay, transparent: true, opacity: 0.28, side: THREE.DoubleSide }));
  scene.add(layers.obj);
  applyVisibility();
}

// ---------------- playback (rule 16) ----------------
const pb = { bar: $("playback"), play: $("pbPlay"), slider: $("pbSlider"), time: $("pbTime"),
             speed: $("pbSpeed"), ticks: $("pbTicks") };
const fmtClock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function setupPlayback(res) {
  if (!res.replay) { replay.clear(); pb.bar.style.display = "none"; return; }
  const f32 = (b) => new Float32Array(b64ToBuf(b));
  replay.load(res.replay, res.replay_points ? f32(res.replay_points) : null,
              res.replay_point_times ? f32(res.replay_point_times) : null, layers.pts);
  replay.setPtsOn(toggles.pts.checked);
  replay.speed = +pb.speed.value;
  pb.bar.style.display = "flex";
  pb.slider.max = replay.duration; pb.slider.step = replay.duration / 2000; pb.slider.value = replay.duration;
  const d = replay.duration;
  const tick = (t, cls, title) => `<i class="${cls}" style="left:${100 * t / d}%" title="${title}"></i>`;
  pb.ticks.innerHTML = res.replay.collisions.map(k => tick(k.t, "col", `collision: ${k.platform} with ${k.with_}`)).join("")
    + res.replay.charges.map(c => tick(c.t, "chg", `${c.platform} charging`)).join("");
  const L = $("legendPlatforms");
  if (L) L.innerHTML = Object.entries(res.replay.platforms).map(([pid, p]) =>
    `<div><span class="sw" style="background:#${new THREE.Color(colorFor(pid)).getHexString()}"></span> ${pid} <span class="muted">${p.kind}${p.placeholder ? " &middot; placeholder model" : ""}</span></div>`).join("");
}
replay.onTick = (t, d) => {
  pb.slider.value = t; pb.time.textContent = `${fmtClock(t)} / ${fmtClock(d)}`;
  pb.play.textContent = replay.playing ? "Pause" : (t >= d - 1e-6 ? "Replay" : "Play");
};
pb.play.addEventListener("click", () => { replay.playing ? replay.pause() : replay.play(); replay.seek(replay.t); });
pb.slider.addEventListener("input", () => { replay.pause(); replay.seek(+pb.slider.value); });
pb.speed.addEventListener("change", () => { replay.speed = +pb.speed.value; });
const bind = (id, fn) => $(id)?.addEventListener("change", (e) => { fn(e.target); replay.seek(replay.t); });
bind("tPlat", (e) => { replay.opts.platforms = e.checked; });
bind("tFov", (e) => { replay.opts.fov = e.checked; });
$("fovRange")?.addEventListener("change", (e) => replay.setFovRange(+e.target.value));

// ---------------- summary panel ----------------
const fmtTime = (s) => s >= 3600 ? (s / 3600).toFixed(2) + " h" : (s / 60).toFixed(1) + " min";
const pct = (v) => v != null ? (v * 100).toFixed(1) + " %" : "-";
const CLUTTER = "clutter_fraction_gt_0.3m";

function showSummary(res, activeSettings) {
  const s = res.summary, m = s.metrics || {};
  const rows = [
    ["Stop reason", s.stop_reason.split(" {")[0]],
    ["Views", s.views],
    ["Mission time", fmtTime(s.mission_time_s)],
    ["Output filter", s.settings_used.final_filter],
    ["Points (total)", res.n_points_total.toLocaleString()],
    ["Surface coverage (100 mm)", pct(m.coverage_fraction)],
    ["Point-to-surface RMSE", m.rmse_point_to_surface_m != null ? (m.rmse_point_to_surface_m * 1000).toFixed(0) + " mm" : "-"],
    ["Clutter (>0.3 m off surface)", pct(m[CLUTTER])],
    ["Scans localized", `${res.scans.localized} / ${res.scans.total}`],
    ["Pose error (mean / max)", s.pose_error_m.mean != null ? `${s.pose_error_m.mean.toFixed(2)} / ${s.pose_error_m.max.toFixed(2)} m` : "-"],
    ["Collisions", `<span class="${s.n_collisions ? "bad" : "ok"}">${s.n_collisions}</span> (${s.collisions_with_object} with object)`],
  ];
  $("summary").innerHTML = rows.map(r => `<tr><td>${r[0]}</td><td class="n">${r[1]}</td></tr>`).join("");

  $("collisions").innerHTML = res.collisions.length
    ? `<ul class="list">` + res.collisions.map(k =>
        `<li class="bad">t=${fmtTime(k.t)} &middot; ${k.platform} hit ${k.with_} (${(k.penetration_m * 100).toFixed(0)} cm)</li>`).join("") + `</ul>`
    : `<span class="ok">None recorded.</span>`;

  const notes = [];
  if (res.n_points_shown < res.n_points_total)
    notes.push(`Showing ${res.n_points_shown.toLocaleString()} of ${res.n_points_total.toLocaleString()} points.`);
  if (!DEV && activeSettings)
    notes.push("Settings are locked to the saved final configuration: " +
      Object.entries(activeSettings).map(([k, v]) => `${k}=${v}`).join(", "));
  (s.warnings || []).forEach(w => notes.push(w));
  $("notes").innerHTML = notes.map(n => `<li>${n}</li>`).join("");
}

// ---------------- dev: settings form + filter comparison ----------------
const dev = { schema: [], final: {} };

function renderSettings() {
  const groups = {};
  dev.schema.forEach(s => (groups[s.group] ||= []).push(s));
  $("settingsForm").innerHTML = Object.entries(groups).map(([g, items]) =>
    `<h2>${g}</h2>` + items.map(s => {
      const v = dev.final[s.key];
      let input;
      if (s.type === "enum")
        input = `<select data-key="${s.key}">${s.options.map(o => `<option ${o === v ? "selected" : ""}>${o}</option>`).join("")}</select>`;
      else if (s.type === "bool")
        input = `<input data-key="${s.key}" type="checkbox" ${v ? "checked" : ""}>`;
      else
        input = `<input data-key="${s.key}" type="number" min="${s.min}" max="${s.max}" step="${s.step || 1}" value="${v}">`;
      const cls = s.type === "bool" ? "setting row" : "setting";
      return `<div class="${cls}" data-wrap="${s.key}"><label>${s.type === "bool" ? input + s.label : s.label}</label>` +
             (s.type === "bool" ? "" : input) + `<div class="help">${s.help}</div></div>`;
    }).join("")).join("");
  $("settingsForm").querySelectorAll("[data-key]").forEach(el => el.addEventListener("input", markChanged));
  const sysSel = $("settingsForm").querySelector('[data-key="system"]');
  if (sysSel) sysSel.addEventListener("change", checkSystem);
  markChanged();
  checkSystem();
}

async function checkSystem() {
  const el = $("systemReport"), sel = $("settingsForm").querySelector('[data-key="system"]');
  if (!el || !sel) return;
  try {
    const r = await fetch(`/api/systems/${encodeURIComponent(sel.value)}/check`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "check failed");
    const plats = d.platforms.map(p => `${p.id} (${p.kind}; ${p.sensors.join(", ")}${p.battery ? "; battery" : ""})`).join(" \u00b7 ");
    el.innerHTML =
      `<div class="${d.ok ? "ok" : "bad"}" style="font-size:12px;margin-top:6px">${d.ok ? "\u2713 Config valid" : "\u2717 Config has errors \u2014 runs will fail"}</div>` +
      (plats ? `<div class="help" style="font-size:11px;color:var(--muted)">${plats}</div>` : "") +
      (d.errors.length ? `<ul class="list bad">${d.errors.map(e => `<li>${e}</li>`).join("")}</ul>` : "") +
      (d.warnings.length ? `<details><summary class="warn" style="font-size:12px;cursor:pointer">${d.warnings.length} warning(s)</summary><ul class="list">${d.warnings.map(e => `<li>${e}</li>`).join("")}</ul></details>` : "");
  } catch (e) { el.textContent = e.message; }
}

function readSettings() {
  const out = {};
  for (const s of dev.schema) {
    const el = $("settingsForm").querySelector(`[data-key="${s.key}"]`);
    out[s.key] = s.type === "bool" ? el.checked : s.type === "enum" ? el.value :
                 s.type === "int" ? parseInt(el.value, 10) : parseFloat(el.value);
  }
  return out;
}

function markChanged() {
  const cur = readSettings();
  for (const s of dev.schema)
    $("settingsForm").querySelector(`[data-wrap="${s.key}"]`)
      .classList.toggle("changed", cur[s.key] !== dev.final[s.key]);
}

function showCompare(res) {
  const ab = res.summary.filter_ablation;
  if (!ab) { $("compare").innerHTML = ""; return; }
  const chosen = res.summary.settings_used.final_filter;
  $("compare").innerHTML =
    `<tr><th>filter</th><th class="n">points</th><th class="n">cover</th><th class="n">clutter</th><th class="n">RMSE mm</th><th></th></tr>` +
    Object.entries(ab).map(([name, q]) =>
      `<tr class="${name === chosen ? "chosen" : ""}"><td>${name}</td><td class="n">${(q.n_points || 0).toLocaleString()}</td>` +
      `<td class="n">${pct(q.coverage_fraction)}</td><td class="n">${pct(q[CLUTTER])}</td>` +
      `<td class="n">${q.rmse_point_to_surface_m != null ? (q.rmse_point_to_surface_m * 1000).toFixed(0) : "-"}</td>` +
      `<td><button class="small secondary" data-use="${name}">use</button></td></tr>`).join("");
  $("compare").querySelectorAll("[data-use]").forEach(b => b.addEventListener("click", () => {
    const sel = $("settingsForm").querySelector('[data-key="final_filter"]');
    sel.value = b.dataset.use;
    markChanged();
  }));
}

async function initDev() {
  const [schema, fin] = await Promise.all([
    fetch("/api/settings/schema").then(r => r.ok ? r.json() : Promise.reject(new Error("Dev mode is off on this server (set DEV_MODE=1)"))),
    fetch("/api/settings/final").then(r => r.json())]);
  dev.schema = schema;
  dev.final = fin;
  renderSettings();
  $("resetSettings").addEventListener("click", renderSettings);
  $("saveFinal").addEventListener("click", async () => {
    try {
      const res = await fetch("/api/settings/final", { method: "PUT",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(readSettings()) });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || "Save failed");
      dev.final = body;
      markChanged();
      setStatus("Saved as final settings.");
    } catch (e) { setStatus(e.message, true); }
  });
}

// ---------------- job flow ----------------
function setStatus(msg, isErr = false) {
  $("status").textContent = msg;
  $("status").className = isErr ? "err" : "";
}
function setBar(frac) {
  $("bar").style.display = frac == null ? "none" : "block";
  if (frac != null) $("bar").firstElementChild.style.width = (frac * 100).toFixed(0) + "%";
}
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function describe(st) {
  if (st.status === "queued") return `Queued (${st.queue_position} ahead of you)\u2026`;
  const p = st.progress || {};
  if (p.stage === "scanning" && p.views != null)
    return `Scanning: view ${p.views}/${p.max_views} \u00b7 ${p.phase || "searching"} \u00b7 ` +
           `${(p.object_points || 0).toLocaleString()} points \u00b7 ${p.collisions || 0} collisions`;
  return (p.stage ? p.stage[0].toUpperCase() + p.stage.slice(1) : "Starting") + "\u2026";
}

$("run").addEventListener("click", async () => {
  const f = $("file").files[0];
  if (!f) { setStatus("Choose an STL file first.", true); return; }
  const fd = new FormData();
  fd.append("file", f);
  fd.append("units", $("units").value);
  if (DEV) fd.append("settings", JSON.stringify(readSettings()));
  if (DEV && $("fitLen")?.value) fd.append("fit_length_m", $("fitLen").value);

  $("run").disabled = true;
  $("results").style.display = "none";
  setBar(0);
  setStatus("Uploading\u2026");
  try {
    let res = await fetch("/api/missions", { method: "POST", body: fd });
    let body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `Upload failed (${res.status})`);
    const id = body.job_id;

    for (;;) {
      await sleep(1500);
      res = await fetch(`/api/missions/${id}`);
      const st = await res.json();
      if (!res.ok) throw new Error(st.detail || "Lost track of the job");
      if (st.status === "error") throw new Error(st.error || "Mission failed");
      const p = st.progress || {};
      setBar(st.status === "done" ? 1 : (p.views != null ? Math.min(0.95, p.views / p.max_views) : 0.02));
      setStatus(describe(st));
      if (st.status === "done") break;
    }

    setStatus("Loading results\u2026");
    res = await fetch(`/api/missions/${id}/result`);
    body = await res.json();
    if (!res.ok) throw new Error(body.detail || "Could not load results");
    showResult(body);
    const active = DEV ? null : await fetch("/api/settings/active").then(r => r.json()).catch(() => null);
    showSummary(body, active);
    if (DEV) showCompare(body);
    $("results").style.display = "block";
    setStatus("Mission complete.");
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    setBar(null);
    $("run").disabled = false;
  }
});

loadHangar().catch(e => setStatus(e.message, true));
if (DEV) initDev().catch(e => setStatus(e.message, true));
