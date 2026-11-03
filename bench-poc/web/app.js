// PIPS Retinoscope Bench - front end. Research prototype, not for diagnosis.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let INFO = null;
let stream = null;
let busy = false;

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 3200);
}

// ---------- tabs ----------
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${name}`));
  if (name === "log") loadLog();
}

// ---------- session form (remembered on this computer) ----------
const form = $("#sessionForm");
const KEEP = ["operator", "operator_role", "site"];
try {
  const saved = JSON.parse(localStorage.getItem("retino.session") || "{}");
  KEEP.forEach((k) => { if (saved[k]) form.elements[k].value = saved[k]; });
} catch (_) { /* storage unavailable */ }
form.addEventListener("change", () => {
  try { localStorage.setItem("retino.session", JSON.stringify(Object.fromEntries(KEEP.map((k) => [k, form.elements[k].value])))); } catch (_) {}
});

// ---------- camera ----------
async function listCameras() {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const sel = $("#cameraSelect");
    const cur = sel.value;
    sel.innerHTML = devs.length
      ? devs.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Camera ${i + 1}`)}</option>`).join("")
      : `<option value="">No camera found</option>`;
    if (cur) sel.value = cur;
  } catch (_) { /* no mediaDevices (http on non-localhost) */ }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return toast("Camera needs http://localhost or https.");
  stopCamera();
  const id = $("#cameraSelect").value;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 3264 }, height: { ideal: 2448 } },
      audio: false,
    });
  } catch (e) {
    return toast(`Could not open camera: ${e.message || e.name}`);
  }
  const v = $("#video");
  v.srcObject = stream;
  await v.play();
  v.hidden = false;
  $("#still").hidden = true;
  $("#stageEmpty").hidden = true;
  const s = stream.getVideoTracks()[0].getSettings();
  $("#camInfo").textContent = `${s.width}×${s.height}${s.width * s.height >= 7.5e6 ? " (8 MP)" : ""}`;
  $("#captureBtn").disabled = false;
  $("#startCam").textContent = "Restart camera";
  listCameras();
}
function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
}
$("#startCam").addEventListener("click", startCamera);
$("#cameraSelect").addEventListener("change", () => stream && startCamera());

async function grabFrame() {
  const v = $("#video");
  const track = stream?.getVideoTracks()[0];
  if (track && "ImageCapture" in window) {
    try { return await new ImageCapture(track).takePhoto(); } catch (_) { /* fall back to frame grab */ }
  }
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  return await new Promise((r) => c.toBlob(r, "image/jpeg", 0.95));
}

$("#captureBtn").addEventListener("click", async () => {
  if (!stream) return;
  const blob = await grabFrame();
  analyse(blob, "camera", "capture.jpg");
});
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(document.activeElement.tagName) && stream) {
    e.preventDefault();
    $("#captureBtn").click();
  }
});

// ---------- import / drag-drop ----------
$("#fileInput").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) analyse(f, "import", f.name);
  e.target.value = "";
});
const stage = $("#stage");
["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("drag"); }));
stage.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) analyse(f, "import", f.name);
});

// ---------- analyse ----------
async function analyse(blob, source, filename) {
  if (busy) return;
  if (!form.reportValidity()) return toast("Fill in operator and subject code first.");
  busy = true;
  $("#result").classList.add("busy");
  const fd = new FormData(form);
  fd.set("source", source);
  fd.append("image", blob, filename);
  // show the still image
  const url = URL.createObjectURL(blob);
  const still = $("#still");
  still.src = url;
  still.hidden = false;
  stage.classList.add("still");
  $("#video").hidden = true;
  $("#stageEmpty").hidden = true;
  try {
    const r = await fetch("/api/analyse", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    renderResult(j);
  } catch (e) {
    toast(`Error: ${e.message}`);
  } finally {
    busy = false;
    $("#result").classList.remove("busy");
  }
}

function renderResult({ capture, quality, grading }) {
  $("#resultEmpty").hidden = true;
  $("#resultBody").hidden = false;
  const v = $("#verdict");
  v.className = `verdict ${quality.gradable ? "ok" : "bad"}`;
  v.innerHTML = quality.gradable
    ? `<span class="icon">✓</span><div>Gradable<small>Quality ${quality.score}/100 · attempt ${capture.attempt}</small></div>`
    : `<span class="icon">✕</span><div>Retake needed<small>Quality ${quality.score}/100 · attempt ${capture.attempt}</small></div>`;
  $("#checks").innerHTML = quality.checks.map((c) => `
    <li class="${c.passed ? "ok" : "bad"}" title="${esc(c.threshold)}">
      <span class="mark">${c.passed ? "✓" : "✕"}</span><span>${esc(c.label)}</span><span class="val">${esc(c.value)}</span>
      ${c.passed ? "" : `<span class="hint">${esc(c.hint)}</span>`}
    </li>`).join("");

  const dr = $("#dr");
  if (!grading.available && !grading.skipped) {
    dr.innerHTML = `<div class="label">DR grade</div><div class="grade muted">No model installed</div><div class="meta">${esc(grading.message)}</div>`;
  } else if (grading.skipped) {
    dr.innerHTML = `<div class="label">DR grade</div><div class="grade muted">Not graded</div><div class="meta">${esc(grading.message)}</div>`;
  } else {
    const ref = grading.borderline ? ["maybe", "Borderline: send for expert over-read"]
      : grading.referable ? ["yes", "Referable DR"] : ["no", "Not referable"];
    dr.innerHTML = `
      <div class="label">DR grade (research model)</div>
      <div class="grade">${esc(grading.grade_label)}</div>
      <span class="ref ${ref[0]}">${ref[1]}</span>
      <div class="bar" title="Model certainty"><span style="width:${Math.round(grading.certainty * 100)}%"></span></div>
      <div class="meta">Certainty ${Math.round(grading.certainty * 100)}% · ${esc(grading.model?.name)} (${esc(grading.model?.licence)})</div>`;
  }
  $("#captureMeta").textContent = `${capture.subject_code} · ${capture.eye === "R" ? "Right" : "Left"} eye · ${capture.width}×${capture.height} · saved as ${capture.id}`;
  $("#nextEyeBtn").textContent = capture.eye === "R" ? "Next: left eye" : "Next subject";
  $("#nextEyeBtn").dataset.eye = capture.eye;
  // make the sensible next step the primary button
  $("#retakeBtn").className = `btn ${quality.gradable ? "ghost" : "primary"}`;
  $("#nextEyeBtn").className = `btn ${quality.gradable ? "primary" : "ghost"}`;
}

function backToLive() {
  if (stream) { $("#video").hidden = false; $("#still").hidden = true; stage.classList.remove("still"); }
}
$("#retakeBtn").addEventListener("click", () => { backToLive(); toast("Ready to retake."); });
$("#nextEyeBtn").addEventListener("click", (e) => {
  if (e.target.dataset.eye === "R") {
    $("#eyeL").checked = true;
  } else {
    $("#eyeR").checked = true;
    form.elements.subject_code.value = "";
    form.elements.notes.value = "";
    form.elements.subject_code.focus();
  }
  $("#resultBody").hidden = true;
  $("#resultEmpty").hidden = false;
  backToLive();
});

// ---------- log ----------
const pct = (v) => (v == null ? "–" : `${v}%`);
async function loadLog() {
  const [stats, caps] = await Promise.all([fetch("/api/stats").then((r) => r.json()), fetch("/api/captures").then((r) => r.json())]);
  const o = stats.overall;
  $("#tiles").innerHTML = [
    ["Captures", o.captures, `${o.eyes} eyes`],
    ["Gradable images", pct(o.gradable_rate), `${o.gradable} of ${o.captures}`],
    ["Eyes with a gradable image", pct(o.eye_success_rate), `${o.eyes_with_gradable} of ${o.eyes}`],
    ["Attempts per eye", o.attempts_per_eye ?? "–", "lower is better"],
    ["Gate agrees with expert", pct(o.gate_agreement), `${o.reviewed} reviewed`],
  ].map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");

  $("#opTable").innerHTML = `<thead><tr><th>Operator</th><th class="num">Captures</th><th class="num">Gradable</th><th class="num">Eyes OK</th><th class="num">Attempts / eye</th><th class="num">Gate vs expert</th></tr></thead><tbody>` +
    (stats.by_operator.length ? stats.by_operator.map((r) => `<tr><td>${esc(r.operator)}</td><td class="num">${r.captures}</td><td class="num">${pct(r.gradable_rate)}</td><td class="num">${pct(r.eye_success_rate)}</td><td class="num">${r.attempts_per_eye ?? "–"}</td><td class="num">${pct(r.gate_agreement)}</td></tr>`).join("")
      : `<tr><td colspan="6" class="muted">No captures yet.</td></tr>`) + "</tbody>";

  const grades = INFO?.grades || [];
  const gOpts = (sel) => `<option value="">–</option>` + grades.map((g, i) => `<option value="${i}" ${sel === i ? "selected" : ""}>${i} ${esc(g)}</option>`).join("");
  $("#capTable").innerHTML = `<thead><tr><th></th><th>Time</th><th>Subject</th><th>Eye</th><th>Try</th><th>Operator</th><th>Quality</th><th>Model grade</th><th>Expert: gradable</th><th>Expert grade</th><th></th></tr></thead><tbody>` +
    (caps.length ? caps.map((c) => `<tr data-id="${esc(c.id)}">
      <td><a href="/api/captures/${esc(c.id)}/image" target="_blank" rel="noopener"><img loading="lazy" src="/api/captures/${esc(c.id)}/image" alt=""></a></td>
      <td>${esc(new Date(c.created_at).toLocaleString())}</td>
      <td>${esc(c.subject_code)}</td><td>${esc(c.eye)}</td><td class="num">${c.attempt}</td>
      <td>${esc(c.operator)}</td>
      <td><span class="tag ${c.gradable ? "ok" : "bad"}">${c.gradable ? "Gradable" : "Retake"}</span> <span class="muted">${c.quality_score}</span></td>
      <td>${c.dr_grade == null ? '<span class="muted">–</span>' : `${c.dr_grade} ${esc(c.dr_label)}`}</td>
      <td><select data-f="expert_gradable"><option value="">–</option><option value="1" ${c.expert_gradable === 1 ? "selected" : ""}>Yes</option><option value="0" ${c.expert_gradable === 0 ? "selected" : ""}>No</option></select></td>
      <td><select data-f="expert_grade">${gOpts(c.expert_grade)}</select></td>
      <td><button class="btn ghost small" data-del>Delete</button></td></tr>`).join("")
      : `<tr><td colspan="11" class="muted">No captures yet.</td></tr>`) + "</tbody>";
}

$("#capTable").addEventListener("change", async (e) => {
  const tr = e.target.closest("tr[data-id]");
  if (!tr) return;
  const val = (f) => { const v = $(`select[data-f="${f}"]`, tr).value; return v === "" ? null : Number(v); };
  const r = await fetch(`/api/captures/${tr.dataset.id}/review`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expert_gradable: val("expert_gradable"), expert_grade: val("expert_grade"), expert_name: $("#reviewer").value }),
  });
  if (r.ok) { toast("Review saved."); loadLog(); } else toast("Could not save review.");
});
$("#capTable").addEventListener("click", async (e) => {
  if (!e.target.matches("[data-del]")) return;
  const tr = e.target.closest("tr[data-id]");
  if (!confirm("Delete this capture and its image?")) return;
  await fetch(`/api/captures/${tr.dataset.id}`, { method: "DELETE" });
  loadLog();
});

// ---------- about / boot ----------
(async function boot() {
  INFO = await fetch("/api/info").then((r) => r.json());
  $("#version").textContent = `v${INFO.version}`;
  const pill = $("#modelPill");
  if (INFO.model) {
    pill.textContent = `Model: ${INFO.model.name}`;
    pill.className = "model-pill ok";
    $("#modelCard").innerHTML = `<table>${["name", "version", "licence", "source", "output", "input_size", "note"].map((k) =>
      `<tr><th>${k}</th><td style="white-space:normal">${esc(INFO.model[k])}</td></tr>`).join("")}</table>`;
  } else {
    pill.textContent = "No DR model installed";
    pill.className = "model-pill none";
    $("#modelCard").textContent = "No model installed. The quality gate still works. See README step 3 to install one.";
  }
  $("#thrTable").innerHTML = "<tbody>" + Object.entries(INFO.quality_thresholds).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("") + "</tbody>";
  listCameras();
  navigator.mediaDevices?.addEventListener?.("devicechange", listCameras);
})();
