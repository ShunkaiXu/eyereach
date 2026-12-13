// EyeReach caregiver page. Two modes:
//   Set up    – five steps, one at a time (scan, check what was found, personal items, phrases, test gestures)
//   Live view – the live camera with boxes, "How EyeReach sees", the room picture and the requests & alerts log
// ?demo=1 renders with fake data and sends nothing; &mode=setup|live and &step=1..5 open a view.
const $ = (id) => document.getElementById(id);
let room = null, lastLive = null, lastFace = null, patientCfg = {}, lastStatus = null;
let fov = [49, 29.4];
let lastPose = { pan: 0, tilt: 0 };
let pendingName = null;
const NPHOTOS = 5, MINPHOTOS = 3;
const photos = new Array(NPHOTOS).fill(null);
const FIXED_CHOICES = ["window", "door", "TV", "light", "curtain", "wardrobe", "call button"];
const SPOT_CHOICES = ["Bedside table", "Tray", "Shelf"];
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch {} } };

const STEPS = [
  { n: 1, label: "Scan room", title: "Scan the room",
    lead: "Press the button and the camera turns all the way round to take a picture of the whole room (about 50 seconds)." },
  { n: 2, label: "Check", title: "Check what EyeReach found",
    lead: "Confirm or remove what the scan found. Click the picture to name a window, door or TV, or to mark a usual spot." },
  { n: 3, label: "Personal items", title: "Teach the patient's own things",
    lead: "Hold the item where the camera sees it, check the dashed box, and take 3 to 5 photos." },
  { n: 4, label: "Phrases", title: "Things the patient can say",
    lead: "Add sentences the patient will want. They appear under “Say something” and the Mac says them out loud." },
  { n: 5, label: "Test gestures", title: "Test the gestures",
    lead: "Ask the patient to try each gesture. When the bar passes the line, it counts." },
];
let mode = null, step = 1;
const isSetup = () => mode === "setup";
const testOn = () => isSetup() && step === 5;

// ---------------------------------------------------------------- static icons / labels
function setBtn(id, ic, text) { const el = typeof id === "string" ? $(id) : id; if (el) el.innerHTML = `${ic ? icon(ic) : ""}<span>${esc(text)}</span>`; }
$("extIc").innerHTML = icon("external");
$("menuBtn").innerHTML = icon("more");
setBtn("mRecheck", "refresh", "Re-check usual spots");
setBtn("mClear", "trash", "Clear moving objects");
setBtn("mScan", "scan", "Scan the room");
setBtn("phraseAdd", "plus", "Add");
$("upIc").innerHTML = icon("upload");
$("arr1").innerHTML = icon("right"); $("arr2").innerHTML = icon("right");

// ---------------------------------------------------------------- modes
// The camera and the room picture exist once; they move into the right place for the mode / step.
function place(partId, slotName) {
  const slot = document.querySelector(`[data-slot="${slotName}"]`);
  if (slot && $(partId).parentElement !== slot) slot.appendChild($(partId));
}
function setMode(m) {
  mode = m === "live" ? "live" : "setup";
  store.set("eyereach.mode", mode);
  $("segSetup").classList.toggle("on", isSetup()); $("segLive").classList.toggle("on", !isSetup());
  $("segSetup").setAttribute("aria-selected", isSetup()); $("segLive").setAttribute("aria-selected", !isSetup());
  $("modeSetup").hidden = !isSetup(); $("modeLive").hidden = isSetup();
  $("menuWrap").hidden = isSetup(); closeMenu();
  if (isSetup()) goStep(step); else layout();
}
$("segSetup").onclick = () => setMode("setup");
$("segLive").onclick = () => setMode("live");

function layout() {
  if (isSetup()) {
    if (step === 1) place("roomCard", "room-1");
    if (step === 2) place("roomCard", "room-2");
    if (step === 3) place("camCard", "cam-3");
  } else {
    place("camCard", "cam-live");
    place("roomCard", "room-live");
  }
  capture(isSetup() && step === 3);
  faceView(testOn());
  $("panoHint").textContent = !isSetup() ? "Click anywhere to turn the camera there."
    : step === 1 ? "Fills in while the camera turns." : "Click something to name it.";
  $("pano").classList.toggle("naming", isSetup() && step === 2);
  renderView();
  requestAnimationFrame(() => { drawProps(); if (lastLive && !CAP.on) drawBoxes($("boxes"), $("live"), lastLive, "contain"); });
}

// ---------------------------------------------------------------- the ⋯ menu (live view)
function closeMenu() { $("menu").hidden = true; $("menuBtn").setAttribute("aria-expanded", "false"); }
$("menuBtn").onclick = (e) => { e.stopPropagation(); $("menu").hidden = !$("menu").hidden; $("menuBtn").setAttribute("aria-expanded", String(!$("menu").hidden)); };
document.addEventListener("click", (e) => { if (!e.target.closest("#menuWrap")) closeMenu(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });
$("mRecheck").onclick = () => { ER.send({ cmd: "recheck" }); closeMenu(); toast("Re-checking the usual spots…"); };
$("mScan").onclick = () => { ER.send({ cmd: "scan" }); closeMenu(); };
let clearArmed = null;
$("mClear").onclick = (e) => {
  e.stopPropagation();
  if (clearArmed) {
    clearTimeout(clearArmed); clearArmed = null; closeMenu(); setBtn("mClear", "trash", "Clear moving objects"); $("mClear").classList.remove("confirm");
    ER.send({ cmd: "clear_moving" });
    toast("Cleared the things that move. They'll be found again as the camera sees them.", "ok");
    return;
  }
  $("mClear").classList.add("confirm"); setBtn("mClear", "trash", "Click again to clear");
  clearArmed = setTimeout(() => { clearArmed = null; $("mClear").classList.remove("confirm"); setBtn("mClear", "trash", "Clear moving objects"); }, 3000);
};

// ---------------------------------------------------------------- steps
function renderStepper() {
  const done = stepDone();
  $("stepper").innerHTML = STEPS.map((s, i) => `${i ? '<span class="st-sep"></span>' : ""}
    <button class="st ${s.n === step ? "on" : ""} ${done[s.n] && s.n !== step ? "done" : ""}" data-step="${s.n}" ${s.n === step ? 'aria-current="step"' : ""}>
      <span class="n">${done[s.n] && s.n !== step ? icon("check") : s.n}</span><span class="lbl">${s.label}</span></button>`).join("");
  document.querySelectorAll(".st").forEach((b) => (b.onclick = () => goStep(+b.dataset.step)));
}
function stepDone() {
  return { 1: !!room?.scanned_at, 2: !!(room?.fixed?.length || room?.spots?.length), 3: !!(room?.personal?.length),
    4: !!(room?.own_phrases?.length), 5: false };
}
function goStep(n) {
  step = Math.max(1, Math.min(5, n));
  store.set("eyereach.step", step);
  const s = STEPS[step - 1];
  $("stepKicker").textContent = `Step ${step} of 5`;
  $("stepTitle").textContent = s.title;
  $("stepLead").textContent = s.lead;
  document.querySelectorAll(".pane").forEach((p) => (p.hidden = +p.dataset.pane !== step));
  $("prevStep").style.visibility = step === 1 ? "hidden" : "visible";
  renderStepper();
  renderFoot();
  layout();
}
// ONE primary button per step
function renderFoot() {
  const scanning = !!lastStatus?.scan?.running;
  const pb = $("primaryBtn"), sb = $("secondaryBtn");
  sb.hidden = true; pb.disabled = false;
  const next = () => `<span>Next: ${STEPS[step].label}</span>${icon("right")}`;
  if (step === 1) {
    if (scanning) { pb.innerHTML = `<span>Scanning… ${lastStatus.scan.done} of ${lastStatus.scan.total}</span>`; pb.disabled = true; pb.onclick = null; }
    else if (!room?.scanned_at) { pb.innerHTML = `${icon("scan")}<span>Scan the room</span>`; pb.disabled = !lastStatus?.pi; pb.onclick = () => ER.send({ cmd: "scan" }); }
    else {
      pb.innerHTML = next(); pb.onclick = () => goStep(2);
      sb.hidden = false; sb.textContent = "Scan again"; sb.onclick = () => ER.send({ cmd: "scan" }); sb.disabled = !lastStatus?.pi;
    }
  } else if (step < 5) { pb.innerHTML = next(); pb.onclick = () => goStep(step + 1); }
  else { pb.innerHTML = `<span>Open the patient screen</span>${icon("external")}`; pb.onclick = () => window.open("/", "_blank"); }
  // on the personal-items step "Save item" is the main action; "Next" steps back to a plain button
  pb.classList.toggle("primary", step !== 3); pb.classList.toggle("plain", step === 3);
}
$("prevStep").onclick = () => goStep(step - 1);

// ---------------------------------------------------------------- room picture geometry
function toPct(pan, tilt) {
  const [tmin, tmax] = room.tilt_range;
  return { x: ((((pan + 180) % 360) + 360) % 360) / 360 * 100, y: (tmax - tilt) / (tmax - tmin) * 100 };
}
function fromEvent(e) {
  const r = $("pano").getBoundingClientRect();
  const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
  const [tmin, tmax] = room.tilt_range;
  return { pan: fx * 360 - 180, tilt: tmax - fy * (tmax - tmin), fx };
}
function drawRuler() {
  const marks = [[-180, "Behind"], [-90, "Left"], [0, "In front"], [90, "Right"], [180, "Behind"]];
  $("ruler").innerHTML = marks.map(([p, t]) => {
    const x = (p + 180) / 360 * 100;
    const style = x <= 0 ? "left:0;transform:none" : x >= 100 ? "right:0;left:auto;transform:none" : `left:${x}%`;
    return `<span style="${style}">${t}</span>`;
  }).join("");
}

// ---------------------------------------------------------------- render the room (lists, pins)
const xBtn = (attr, id, title) => `<button class="iconbtn x" ${attr}="${esc(id)}" title="${title}" aria-label="${title}">${icon("x")}</button>`;
function row(o, extra = "", cls = "", label = null) {
  return `<div class="row clickable" data-pan="${o.pan}" data-tilt="${o.tilt}" title="Turn the camera there">
    <span class="name ${cls}">${label ?? esc(cap(o.name))}</span><span class="dir">${directionWords(o.pan)}</span>${extra}</div>`;
}
const isPersonal = (o) => o.cls === "personal" || o.source === "personal";

function renderRoom() {
  if (!room) return;
  const [W, H] = room.size || [3600, 640];
  $("panobox").style.setProperty("--ar", W / H);
  if (room.has_image) {
    const src = `/room.jpg?v=${room.version}`;
    if (!$("panoImg").src.endsWith(src)) $("panoImg").src = src;
    $("panoImg").hidden = false; $("panoBlank").hidden = true;
  }
  const fixed = room.fixed || [], moving = room.moving || [], sug = room.suggestions || [], spots = room.spots || [];
  const pins = [
    ...spots.map((o) => ({ ...o, layer: "spot" })),
    ...fixed.map((o) => ({ ...o, layer: "fixed" })),
    ...moving.map((o) => ({ ...o, layer: isPersonal(o) ? "personal" : "moving" })),
    ...sug.map((o) => ({ ...o, layer: "suggest", name: `${o.name}?` })),
  ];
  $("pins").innerHTML = pins.map((o) => {
    const p = toPct(o.pan, o.tilt);
    return `<div class="pin ${o.layer}" style="left:${p.x}%;top:${p.y}%"><i></i><b>${esc(o.name)}</b></div>`;
  }).join("");

  // step 2
  $("suggestList").innerHTML = sug.length ? sug.map((o) => row(o,
    `<button class="iconbtn ok" data-acc="${esc(o.id)}" title="Yes" aria-label="Yes">${icon("check")}</button>${xBtn("data-dis", o.id, "No")}`, "",
    `Is this a ${esc(o.name)}?`)).join("")
    : `<div class="emptytext">${room.scanned_at ? "Nothing to check." : "Scan the room first."}</div>`;
  $("fixedList").innerHTML = fixed.length ? fixed.map((o) => row(o, xBtn("data-rmf", o.id, "Remove"))).join("")
    : `<div class="emptytext">None yet. Click the window, door or TV on the picture.</div>`;
  $("spotList").innerHTML = spots.length ? spots.map((o) => row(o, xBtn("data-rms", o.id, "Remove"))).join("")
    : `<div class="emptytext">None yet. Click the bedside table or tray on the picture.</div>`;

  // step 3
  const items = room.personal || [];
  $("personalList").innerHTML = items.length ? items.map((it) => `<div class="row"><span class="name personal">${esc(it.name)}</span>
      <span class="dir">${esc(it.base_class || "")}${it.n_photos ? ` · ${it.n_photos} photos` : ""}</span>${xBtn("data-rmp", it.id, "Remove")}</div>`).join("")
    : `<div class="emptytext">Nothing yet.</div>`;
  const sel = $("pBase"), keep = sel.value;
  sel.innerHTML = `<option value="">Choose…</option>` + (room.classes || []).map((c) =>
    `<option value="${esc(c.cls)}">${esc(cap(c.name))}</option>`).join("");
  if (keep) sel.value = keep;

  // step 4
  const own = room.own_phrases || [];
  $("ownPhrases").innerHTML = own.length ? own.map((p) =>
    `<div class="row"><span class="name">${esc(p)}</span><span class="spacer"></span>${xBtn("data-rmph", encodeURIComponent(p), "Remove")}</div>`).join("")
    : `<div class="emptytext">None yet.</div>`;
  const ownSet = new Set(own);
  $("basePhrases").innerHTML = (room.phrases || []).filter((p) => !ownSet.has(p)).map((p) => `<div class="row"><span class="name">${esc(p)}</span></div>`).join("");

  renderScanState();
  bindRows();
  renderView();
  renderStepper();
  renderFoot();
}

function renderScanState() {
  if (!room) return;
  const s = lastStatus?.scan || {};
  const n = (room.moving || []).length + (room.fixed || []).length;
  $("scanState").innerHTML = s.running ? `${icon("scan")}<div><b>Scanning… photo ${s.done} of ${s.total}</b><span>Keep the area around the camera clear.</span></div>`
    : room.scanned_at ? `${icon("check")}<div><b>Scanned ${timeAgo(room.scanned_at)}</b><span>${n} thing${n === 1 ? "" : "s"} on the map.</span></div>`
    : !lastStatus?.pi ? `${icon("alert")}<div><b>The room camera isn't connected</b><span>Check the gimbal, then scan.</span></div>`
    : `${icon("scan")}<div><b>Not scanned yet</b><span>It only needs doing once per room.</span></div>`;
}

function bindRows() {
  document.querySelectorAll(".row[data-pan]").forEach((el) => el.onclick = (e) => {
    if (e.target.closest("button")) return;
    ER.send({ cmd: "look", pan: +el.dataset.pan, tilt: +el.dataset.tilt });
  });
  const on = (sel, fn) => document.querySelectorAll(sel).forEach((b) => (b.onclick = () => fn(b)));
  on("[data-acc]", (b) => ER.send({ cmd: "suggest_accept", id: b.dataset.acc }));
  on("[data-dis]", (b) => ER.send({ cmd: "suggest_dismiss", id: b.dataset.dis }));
  on("[data-rmf]", (b) => ER.send({ cmd: "fixed_remove", id: b.dataset.rmf }));
  on("[data-rms]", (b) => ER.send({ cmd: "spot_remove", id: b.dataset.rms }));
  on("[data-rmp]", (b) => ER.send({ cmd: "personal_remove", id: b.dataset.rmp }));
  on("[data-rmph]", (b) => ER.send({ cmd: "phrase_remove", text: decodeURIComponent(b.dataset.rmph) }));
}

function renderView(pose) {
  if (pose) lastPose = pose;
  $("lookWords").textContent = directionWords(lastPose.pan);
  if (!room || !room.tilt_range) return;
  const [tmin, tmax] = room.tilt_range;
  const p = toPct(lastPose.pan, lastPose.tilt);
  const w = fov[0] / 360 * 100, h = fov[1] / (tmax - tmin) * 100;
  Object.assign($("view").style, { left: `${p.x - w / 2}%`, top: `${p.y - h / 2}%`, width: `${w}%`, height: `${h}%` });
}

// ---------------------------------------------------------------- live updates
ER.on("room", (m) => {
  const first = !room; room = m; renderRoom();
  if (first && !mode) setMode(store.get("eyereach.mode") || (m.scanned_at ? "live" : "setup"));
});
ER.on("room_image", (m) => {
  if (!room) return;
  room.version = m.version; room.has_image = true;
  $("panoImg").src = `/room.jpg?v=${m.version}`; $("panoImg").hidden = false; $("panoBlank").hidden = true;
});
ER.on("live", (m) => {
  lastLive = m;
  if (CAP.on) $("boxes").innerHTML = "";
  else drawBoxes($("boxes"), $("live"), m, "contain");
  renderPipe(m);
});
ER.on("_health", () => renderLights($("lights"), { pi: "Gimbal", video: "Video", face: "Face", model: "Recognition" }, true));
ER.on("patient", (p) => { patientCfg = p; renderMeters(); });

function renderPipe(m) {
  const p = m.pipe;
  if (!p) return;
  const items = m.items || [];
  const yolo = items.filter((i) => !(i.personal || i.source === "personal"));
  const names = [...new Map(yolo.map((i) => [i.name, i])).values()];
  $("pYolo").innerHTML = `${p.yolo_boxes ?? yolo.length} object${(p.yolo_boxes ?? yolo.length) === 1 ? "" : "s"} in view` +
    (names.length ? `<div>${names.map((i) => `<span class="tag yolo">${esc(i.name)}${i.clip ? " ✓" : ""}</span>`).join("")}</div>` : "");
  $("pYoloSub").textContent = [p.model, p.yolo_ms != null ? `${p.yolo_ms} ms` : null, p.tracks != null ? `${p.tracks} tracked` : null].filter(Boolean).join(" · ");
  const dropped = p.dropped || [];
  $("pClip").innerHTML = !p.clip_on ? "Off: the CLIP model isn't loaded"
    : `${p.kept ?? yolo.length} confirmed` + (dropped.length ? `<div>${dropped.map((d) =>
      `<span class="tag drop">${esc(d.name)}</span><span class="ps-sub">looks like ${esc(d.clip)}</span> `).join("")}</div>` : `, nothing rejected`);
  $("pClipSub").textContent = p.clip_on && p.clip_ms != null ? `${p.clip_ms} ms` : "";
  const found = p.personal || [];
  $("pPers").innerHTML = !p.personal_items ? "No personal items taught yet"
    : found.length ? found.map((x) => `<span class="tag pers">${esc(x.name)} ${Math.round((x.sim || 0) * 100)}%</span>`).join("")
    : `Looking for ${p.personal_items} item${p.personal_items === 1 ? "" : "s"}`;
  const method = { proposals: "checks each likely object", patches: "searches the whole picture" }[p.personal_method];
  $("pPersSub").textContent = [method, p.personal_ms ? `${p.personal_ms} ms` : null].filter(Boolean).join(" · ");
}

ER.on("status", (m) => {
  lastStatus = m;
  if (m.fov) fov = m.fov;
  $("liveEmpty").hidden = !!m.live;
  $("liveEmpty").innerHTML = `${icon("video")}<span>${m.pi ? "Waiting for the room camera's video…" : "The room camera isn't connected."}</span>`;
  $("live").style.visibility = m.live ? "visible" : "hidden";
  renderView(m.pose);
  const s = m.scan || {};
  $("progress").hidden = !s.running;
  $("bar").style.width = `${s.total ? (s.done / s.total) * 100 : 0}%`;
  const busy = !!s.running || !!m.rechecking;
  $("mScan").disabled = busy || !m.pi; $("mRecheck").disabled = busy || !m.pi;
  setBtn("mRecheck", "refresh", m.rechecking ? "Re-checking…" : "Re-check usual spots");
  setBtn("mScan", "scan", s.running ? `Scanning… ${s.done} of ${s.total}` : "Scan the room");
  renderScanState();
  if (isSetup() && step === 1) renderFoot();
});

// ---------------------------------------------------------------- room picture: turn the camera, or (step 2) name a thing
$("pano").addEventListener("click", (e) => {
  if (!room) return;
  const a = fromEvent(e);
  ER.send({ cmd: "look", pan: a.pan, tilt: a.tilt });
  if (isSetup() && step === 2) openNameModal(a);
});
$("pano").addEventListener("mousemove", (e) => {
  if (!room) return;
  const a = fromEvent(e);
  Object.assign($("guide").style, { display: "block", left: `${a.fx * 100}%` });
  $("guideText").textContent = isSetup() && step === 2 ? `Name this · ${directionWords(a.pan)}` : `Turn ${directionWords(a.pan)}`;
});
$("pano").addEventListener("mouseleave", () => ($("guide").style.display = "none"));

let nameKind = "fixed";
function openNameModal(a) {
  pendingName = a; nameKind = "fixed";
  $("nameWhere").textContent = `${cap(directionWords(a.pan))} on the picture. The camera is turning there now.`;
  const chip = (c, kind) => `<button class="chip" data-c="${esc(c)}" data-k="${kind}">${esc(cap(c))}</button>`;
  $("fixedChips").innerHTML = FIXED_CHOICES.map((c) => chip(c, "fixed")).join("");
  $("spotChips").innerHTML = SPOT_CHOICES.map((c) => chip(c, "spot")).join("");
  $("nameIn").value = "";
  document.querySelectorAll(".chip").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".chip").forEach((x) => x.classList.toggle("on", x === b));
    $("nameIn").value = b.dataset.c; nameKind = b.dataset.k;
  });
  $("nameModal").hidden = false;
  $("nameIn").focus();
}
$("nameIn").addEventListener("input", () => {
  const v = $("nameIn").value.trim().toLowerCase();
  nameKind = SPOT_CHOICES.some((c) => c.toLowerCase() === v) ? "spot" : "fixed";
  document.querySelectorAll(".chip").forEach((x) => x.classList.toggle("on", x.dataset.c.toLowerCase() === v));
});
$("nameCancel").onclick = () => ($("nameModal").hidden = true);
$("nameModal").addEventListener("click", (e) => { if (e.target === $("nameModal")) $("nameModal").hidden = true; });
$("nameSave").onclick = () => {
  const name = $("nameIn").value.trim();
  if (!name || !pendingName) return;
  const pan = Math.round(pendingName.pan * 10) / 10, tilt = Math.round(pendingName.tilt * 10) / 10;
  ER.send({ cmd: nameKind === "spot" ? "spot_add" : "fixed_add", name, pan, tilt });
  $("nameModal").hidden = true;
  toast(nameKind === "spot" ? `Added the usual spot “${name}”.` : `Named “${name}”. The patient can now choose it.`, "ok");
};
$("nameIn").addEventListener("keydown", (e) => { if (e.key === "Enter") $("nameSave").click(); if (e.key === "Escape") $("nameCancel").click(); });

// ---------------------------------------------------------------- personal items: see exactly what will be saved
const CAP = { on: false, props: [], sel: null, mode: "auto", frame: [640, 384], timer: null, drag: null, slot: 0, demoProps: null };

function capture(on) {
  CAP.on = on;
  $("camView").classList.toggle("capture", on);
  $("props").hidden = !on; $("capHint").hidden = !on;
  if (on) $("boxes").innerHTML = "";
  clearInterval(CAP.timer);
  if (on) { pollProps(); CAP.timer = setInterval(pollProps, 700); }
  else { $("drawBox").hidden = true; }
}

async function pollProps() {
  if (!CAP.on) return;
  let got = false;
  if (CAP.demoProps) { CAP.props = CAP.demoProps.boxes; CAP.frame = [CAP.demoProps.frame_w, CAP.demoProps.frame_h]; got = true; }
  else if (CAP.endpoint !== false) {
    try {
      const r = await fetch(`/proposals.json?t=${Date.now()}`, { cache: "no-store" });
      if (r.ok) {
        const d = await r.json();
        CAP.props = d.boxes || []; CAP.frame = [d.frame_w || CAP.frame[0], d.frame_h || CAP.frame[1]]; got = true; CAP.endpoint = true;
      } else if (r.status === 404 && CAP.endpoint !== true) CAP.endpoint = false;    // not there yet: use live boxes instead
    } catch {}
  }
  if (!got && lastLive) {        // fallback: the live YOLO / CLIP boxes
    CAP.props = (lastLive.items || []).map((it) => ({ box: it.box, label: it.name, source: it.personal ? "personal" : "yolo", conf: it.conf }));
    CAP.frame = [lastLive.frame_w, lastLive.frame_h];
  }
  // people are never personal items; drop near-duplicate boxes (keep the more confident one)
  const kept = [];
  for (const p of [...CAP.props].filter((p) => String(p.label || "").toLowerCase() !== "person").sort((a, b) => (b.conf || 0) - (a.conf || 0)))
    if (!kept.some((k) => iou(k.box, p.box) > 0.7)) kept.push(p);
  CAP.props = kept;
  pickBox();
  drawProps();
}

const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const i = area([x1, y1, x2, y2]);
  return i / Math.max(1, area(a) + area(b) - i);
}
function pickBox() {
  const [fw, fh] = CAP.frame;
  if (CAP.mode === "drawn") return;
  if (CAP.mode === "manual" && CAP.sel) {           // follow the chosen box as it moves a little
    let best = null, bi = 0;
    for (const p of CAP.props) { const v = iou(p.box, CAP.sel.box); if (v > bi) { bi = v; best = p; } }
    if (best && bi > 0.3) CAP.sel = best;
    return;
  }
  // auto: the box matching "What is it?", else the biggest, most central one
  const want = ($("pBase").selectedOptions[0]?.textContent || "").toLowerCase();
  const wantCls = ($("pBase").value || "").toLowerCase();
  const match = want && $("pBase").value ? CAP.props.filter((p) => {
    const l = String(p.label || "").toLowerCase();
    return l && (l === wantCls || l.includes(want) || want.includes(l));
  }) : [];
  const pool = match.length ? match : CAP.props;
  let best = null, bs = -1;
  for (const p of pool) {
    const [x1, y1, x2, y2] = p.box;
    const dx = (x1 + x2) / 2 / fw - 0.5, dy = (y1 + y2) / 2 / fh - 0.5;
    const s = Math.sqrt(area(p.box) / (fw * fh)) * (1.2 - Math.hypot(dx, dy));
    if (s > bs) { bs = s; best = p; }
  }
  CAP.sel = best;
}

function drawProps() {
  const img = $("live");
  if (!CAP.on) return;
  const [fw, fh] = CAP.frame;
  const { s, ox, oy } = frameMap(img, fw, fh, "contain");
  const place = (b) => `left:${ox + b[0] * s}px;top:${oy + b[1] * s}px;width:${(b[2] - b[0]) * s}px;height:${(b[3] - b[1]) * s}px`;
  const inside = (b) => (oy + b[1] * s < 26 ? " inside" : "");
  const others = CAP.mode === "drawn" ? [] : CAP.props.filter((p) => p !== CAP.sel && !(CAP.sel && iou(p.box, CAP.sel.box) > 0.9));
  $("props").innerHTML = others.map((p, i) => `<div class="prop${inside(p.box)}" data-i="${CAP.props.indexOf(p)}" style="${place(p.box)}"><span>${esc(cap(p.label || "Object"))}</span></div>`).join("")
    + (CAP.sel ? `<div class="prop sel${inside(CAP.sel.box)}" style="${place(CAP.sel.box)}"><span>This will be saved${CAP.sel.label && CAP.mode !== "drawn" ? ` · ${esc(cap(CAP.sel.label))}` : ""}</span></div>` : "");
  document.querySelectorAll(".prop[data-i]").forEach((el) => el.addEventListener("mousedown", (e) => {
    e.stopPropagation();
    CAP.sel = CAP.props[+el.dataset.i]; CAP.mode = "manual"; drawProps();
  }));
  const hint = $("capHint");
  if (CAP.mode === "drawn") hint.innerHTML = `${icon("check")}<span>Saving your box.</span> <button class="link" id="useAuto" style="color:#fff">Use the suggested boxes</button>`;
  else if (!CAP.props.length) hint.innerHTML = `${icon("target")}<span>No object found here. Drag on the picture to draw a box around the item.</span>`;
  else hint.innerHTML = `${icon("target")}<span>Click another box, or drag to draw your own.</span>`;
  const ua = $("useAuto"); if (ua) ua.onclick = (e) => { e.stopPropagation(); CAP.mode = "auto"; pickBox(); drawProps(); };
  updateTake();
}

// drag on the live picture to draw your own box
$("camView").addEventListener("mousedown", (e) => {
  if (!CAP.on || e.button !== 0 || e.target.closest("button")) return;
  const r = $("camView").getBoundingClientRect();
  CAP.drag = { x0: e.clientX - r.left, y0: e.clientY - r.top, r };
  e.preventDefault();
});
window.addEventListener("mousemove", (e) => {
  const d = CAP.drag; if (!d) return;
  const x = Math.max(0, Math.min(d.r.width, e.clientX - d.r.left)), y = Math.max(0, Math.min(d.r.height, e.clientY - d.r.top));
  d.x1 = x; d.y1 = y;
  Object.assign($("drawBox").style, { left: `${Math.min(d.x0, x)}px`, top: `${Math.min(d.y0, y)}px`, width: `${Math.abs(x - d.x0)}px`, height: `${Math.abs(y - d.y0)}px` });
  $("drawBox").hidden = false;
});
window.addEventListener("mouseup", () => {
  const d = CAP.drag; CAP.drag = null; $("drawBox").hidden = true;
  if (!d || d.x1 == null || Math.abs(d.x1 - d.x0) < 12 || Math.abs(d.y1 - d.y0) < 12) return;
  const [fw, fh] = CAP.frame;
  const { s, ox, oy } = frameMap($("live"), fw, fh, "contain");
  const fx = (v) => Math.round(Math.max(0, Math.min(fw, (v - ox) / s))), fy = (v) => Math.round(Math.max(0, Math.min(fh, (v - oy) / s)));
  const box = [fx(Math.min(d.x0, d.x1)), fy(Math.min(d.y0, d.y1)), fx(Math.max(d.x0, d.x1)), fy(Math.max(d.y0, d.y1))];
  if (box[2] - box[0] < 8 || box[3] - box[1] < 8) return;
  CAP.sel = { box, label: "", source: "drawn" }; CAP.mode = "drawn";
  drawProps();
});
window.addEventListener("resize", () => { drawProps(); if (lastLive && !CAP.on) drawBoxes($("boxes"), $("live"), lastLive, "contain"); });

function renderSlots() {
  const n = photos.filter(Boolean).length;
  const target = photos.findIndex((p) => !p);
  $("photos").innerHTML = photos.map((p, i) => `<button class="slot ${p ? "full" : ""} ${i === CAP.slot && !p ? "next" : ""}" data-i="${i}"
      ${p ? `style="background-image:url('${p}')"` : ""} title="${p ? "Click to take this photo again" : "Take a photo into this slot"}">
      <span class="sl">${i + 1}</span>${p ? '<span class="rt">Retake</span>' : ""}</button>`).join("");
  document.querySelectorAll(".slot").forEach((el) => (el.onclick = () => { CAP.slot = +el.dataset.i; takePhoto(); }));
  $("photoCount").textContent = `${n} of ${NPHOTOS}${n < MINPHOTOS ? ` · at least ${MINPHOTOS}` : ""}`;
  if (target !== -1 && photos[CAP.slot]) CAP.slot = target;
  checkItem();
}
function updateTake() {
  const n = photos.filter(Boolean).length;
  $("takeBtn").disabled = !CAP.sel;
  setBtn("takeBtn", "camera", n >= NPHOTOS ? "All photos taken" : `Take photo ${Math.min(NPHOTOS, CAP.slot + 1)}`);
  if (n >= NPHOTOS) $("takeBtn").disabled = true;
}
function checkItem() {
  const n = photos.filter(Boolean).length;
  const ok = $("pName").value.trim() && $("pBase").value && n >= MINPHOTOS;
  $("saveItem").disabled = !ok;
  $("saveItem").textContent = n < MINPHOTOS ? `Save item (${MINPHOTOS - n} more photo${MINPHOTOS - n === 1 ? "" : "s"} needed)`
    : !$("pName").value.trim() ? "Save item (add a name)" : !$("pBase").value ? "Save item (choose what it is)" : `Save item with ${n} photos`;
  updateTake();
}
async function takePhoto() {
  const sel = CAP.sel;
  if (!sel) { toast("Choose or draw a box around the item first.", "error"); return; }
  const i = CAP.slot;
  const [x1, y1, x2, y2] = sel.box.map(Math.round);
  const el = document.querySelector(`.slot[data-i="${i}"]`); if (el) el.classList.add("busy");
  try {
    let url;
    if (ER.demo) url = demoCrop(sel.box);
    else {
      const r = await fetch(`/capture.jpg?x1=${x1}&y1=${y1}&x2=${x2}&y2=${y2}&cls=${encodeURIComponent($("pBase").value)}&t=${Date.now()}`);
      if (!r.ok) throw new Error();
      const blob = await r.blob();
      url = await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(blob); });
    }
    photos[i] = url;
    const next = photos.findIndex((p) => !p);
    CAP.slot = next === -1 ? i : next;
    renderSlots();
  } catch {
    toast("Couldn't take a photo. Is the room camera connected?", "error");
    if (el) el.classList.remove("busy");
  }
}
$("takeBtn").onclick = takePhoto;
$("pName").oninput = checkItem;
$("pBase").onchange = () => { if (CAP.mode === "auto") { pickBox(); drawProps(); } checkItem(); };
$("upload").onchange = (e) => [...e.target.files].forEach((f) => {
  const fr = new FileReader();
  fr.onload = () => { const i = photos.findIndex((p) => !p); if (i === -1) return; photos[i] = fr.result; CAP.slot = Math.max(0, photos.findIndex((p) => !p)); renderSlots(); };
  fr.readAsDataURL(f);
});
$("saveItem").onclick = () => {
  ER.send({ cmd: "personal_add", name: $("pName").value.trim(), base_cls: $("pBase").value, photos: photos.filter(Boolean) });
  photos.fill(null); CAP.slot = 0;
  $("pName").value = ""; renderSlots();
  toast("Learning the item…");
};

// ---------------------------------------------------------------- phrases
$("phraseAdd").onclick = () => {
  const t = $("phraseIn").value.trim();
  if (t) { ER.send({ cmd: "phrase_add", text: t }); $("phraseIn").value = ""; }
};
$("phraseIn").addEventListener("keydown", (e) => e.key === "Enter" && $("phraseAdd").click());

// ---------------------------------------------------------------- test gestures
function faceView(on) {                 // read-only stream (fine in demo mode too)
  if (on) { if (!$("faceImg").src.endsWith("/face.mjpg")) $("faceImg").src = "/face.mjpg"; }
  else $("faceImg").removeAttribute("src");
}
function meterSpec(p, f) {
  const confirm = f.lips_confirm === "mouth_pucker" ? "Pucker" : "Eyebrows up";
  const eyes = { id: "help", name: "Eyes closed", how: "3 s = emergency", v: f.help_s ? (f.eyes_closed_s || 0) / f.help_s : 0, help: true };
  switch (f.mode || p.input) {
    case "lips": return [
      { id: "l", name: "Lips left", how: "← previous", v: f.lips_left, hot: f.lips_state === "prev", prog: f.lips_state === "prev" ? f.lips_progress : 0 },
      { id: "r", name: "Lips right", how: "next →", v: f.lips_right, hot: f.lips_state === "next", prog: f.lips_state === "next" ? f.lips_progress : 0 },
      { id: "c", name: confirm, how: "hold = choose", v: f.lips_pucker, hot: f.lips_state === "choose", prog: f.lips_state === "choose" ? f.lips_progress : 0 }, eyes];
    case "mouth": { const v = f.mouth || {}; return [
      { id: "l", name: "Mouth left", how: "← previous", v: v.prev, hot: f.mouth_active === "prev" },
      { id: "r", name: "Mouth right", how: "next →", v: v.next, hot: f.mouth_active === "next" },
      { id: "c", name: "Pucker", how: "= choose", v: v.choose, hot: f.mouth_active === "choose" }, eyes]; }
    case "winks": return [
      { id: "l", name: "Wink left", how: "← previous", v: f.wink_left, hot: f.wink_side === "left" },
      { id: "r", name: "Wink right", how: "next →", v: f.wink_right, hot: f.wink_side === "right" },
      { id: "c", name: "Hold a wink", how: "= choose", v: f.wink_choose_s ? f.wink_held_s / f.wink_choose_s : 0 }, eyes];
    default: return [
      { id: "r", name: "Gesture", how: "next", v: f.step ? f.sl_value : f.next },
      { id: "c", name: "Hold it", how: "= choose", v: f.step ? f.sl_progress : f.next_hold }, eyes];
  }
}
function renderMeters() {
  const f = lastFace || {};
  const spec = meterSpec(patientCfg, f);
  if ($("meters").dataset.sig !== spec.map((s) => s.id + s.name).join()) {
    $("meters").dataset.sig = spec.map((s) => s.id + s.name).join();
    $("meters").innerHTML = spec.map((s) => `<div class="meter-row ${s.help ? "help" : ""}" id="mr-${s.id}">
      <div class="mn">${esc(s.name)}<small>${esc(s.how)}</small></div>
      <div class="mbar"><i></i><span class="thr" style="left:${100 / 1.5}%"></span></div><div class="mv"></div></div>`).join("");
  }
  for (const s of spec) {
    const el = $(`mr-${s.id}`); if (!el) continue;
    const v = Math.max(0, s.v || 0);
    el.querySelector("i").style.width = `${Math.min(100, (v / 1.5) * 100)}%`;
    el.classList.toggle("hot", v >= 1 || !!s.hot);
    el.classList.toggle("fired", (s.prog || 0) >= 1);
    el.querySelector(".mv").textContent = `${Math.round(Math.min(v, 9.99) * 100)}%`;
  }
}
ER.on("face", (f) => {
  lastFace = f;
  $("faceState").textContent = f.present ? (f.quality && f.quality !== "ok" ? (f.quality_msg || "Face hard to see") : "Face found") : "Looking for a face…";
  $("selfText").textContent = f.calibrating ? "Learning the resting face. Ask the patient to relax for a moment."
    : f.present ? "Ask the patient to try each gesture. The line marks “enough”."
    : (f.quality_msg || "Can't see the patient's face. Check the Mac's camera and the light.");
  if (testOn()) renderMeters();
});

const TRY = [{ n: "Cup", ic: "cup" }, { n: "Phone", ic: "phone" }, { n: "Window", ic: "window" }, { n: "Call nurse", ic: "bell" }];
let tryIdx = 0;
function renderTry(picked) {
  $("tryRow").innerHTML = TRY.map((t, i) => `<div class="try-item ${i === tryIdx ? "on" : ""} ${picked && i === tryIdx ? "picked" : ""}">${icon(t.ic)}<span>${t.n}</span></div>`).join("");
}
ER.on("gesture", (m) => {
  if (!testOn()) return;
  if (m.g === "prev" || m.g === "next") { tryIdx = (tryIdx + (m.g === "prev" ? -1 : 1) + TRY.length) % TRY.length; renderTry(); }
  if (m.g === "choose") { renderTry(true); $("tryOut").textContent = `Chosen: ${TRY[tryIdx].n}. That works.`; setTimeout(() => renderTry(), 500); }
  if (m.g === "emergency") $("tryOut").textContent = "Emergency gesture detected (the patient screen raises the alarm).";
});

// ---------------------------------------------------------------- live log of requests and alerts
let LOG = [];
function renderLog(newest) {
  $("logCount").textContent = LOG.length ? `${LOG.length}` : "";
  if (!LOG.length) {
    $("logList").innerHTML = `<div class="log-empty">${icon("list")}<span>Requests and nurse alerts appear here as they happen.</span></div>`;
    return;
  }
  $("logList").innerHTML = LOG.slice(0, 200).map((e, i) => `<div class="lg ${esc(e.kind || "system")}${i === 0 && newest ? " new" : ""}">
    <time>${esc(clockTime(e.time))}</time><span class="k"></span><span class="t">${esc(e.text || "")}</span></div>`).join("");
}
ER.on("log", (m) => { LOG.unshift(m); renderLog(true); });
ER.on("log_history", (m) => { LOG = [...(m.items || [])].reverse(); renderLog(false); });


// ---------------------------------------------------------------- start
drawRuler();
renderSlots();
renderTry();
renderLog();
renderLights($("lights"), { pi: "Gimbal", video: "Video", face: "Face", model: "Recognition" }, true);
setInterval(() => room && renderScanState(), 30000);
{
  const q = new URLSearchParams(location.search);
  step = +q.get("step") || +store.get("eyereach.step") || 1;
  if (q.get("mode")) store.set("eyereach.mode", q.get("mode"));
}
if (!ER.demo) {
  $("live").src = "/live.mjpg";
  ER.connect();
} else {
  demo();
}
// no room message yet (offline): still show something
setTimeout(() => { if (!mode) setMode(store.get("eyereach.mode") || "setup"); }, 1500);

// ---------------------------------------------------------------- demo mode (?demo=1): fake data, sends nothing
function demoCrop(box) {
  const img = $("live"), [fw, fh] = CAP.frame;
  const c = document.createElement("canvas");
  const sx = img.naturalWidth / fw, sy = img.naturalHeight / fh;
  const [x1, y1, x2, y2] = box;
  c.width = Math.max(1, (x2 - x1) * sx); c.height = Math.max(1, (y2 - y1) * sy);
  c.getContext("2d").drawImage(img, x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}
function demo() {
  const now = Date.now() / 1000;
  const pose = { pan: -40, tilt: -15 };
  ER.onDemoSend = (msg) => { if (msg.cmd === "look") { ER.emit({ ...status, pose: { pan: msg.pan, tilt: msg.tilt } }); } };
  const status = { t: "status", pi: true, live: true, pose, fov: [49, 29.4], scan: { running: false, done: 36, total: 36 },
    health: { pi: { state: "ok", msg: "Connected" }, video: { state: "ok", fps: 13, msg: "Live · 13 fps" },
      model: { state: "ok", weights: "best.pt", msg: "Ready · best.pt" }, face: { state: "ok", msg: "Face found" } } };
  ER.emit(status);
  ER.emit({ t: "patient", input: "lips", scan_mode: "step", next_gesture: "brow_raise", speak_items: true });
  ER.emit({ t: "room", version: 384, scanned_at: now - 720, has_image: true, size: [3600, 640], tilt_range: [-32, 32], detector: "best.pt",
    fixed: [{ id: "f1", name: "window", pan: -20, tilt: 14, w: 14, h: 12 }, { id: "f2", name: "TV", pan: 164.8, tilt: 7 }],
    moving: [{ id: "m1", name: "Green doll", cls: "personal", pan: -56, tilt: -22 }, { id: "m2", name: "phone", cls: "cell phone", pan: -38, tilt: -24 },
      { id: "m3", name: "water bottle", cls: "bottle", pan: -26.6, tilt: -3 }, { id: "m4", name: "glasses", cls: "glasses", pan: -8, tilt: -26 },
      { id: "m5", name: "tissues", cls: "tissues", pan: 60, tilt: -4 }],
    suggestions: [{ id: "s1", name: "door", pan: 118, tilt: 6, conf: .52 }, { id: "s2", name: "lamp", pan: -128, tilt: 18, conf: .41 }],
    spots: [{ id: "p1", name: "Bedside table", pan: -40, tilt: -22 }, { id: "p2", name: "Tray", pan: 2, tilt: -24 }],
    personal: [{ id: "u1", name: "Green doll", base_class: "teddy bear", n_photos: 5 }],
    classes: [{ cls: "bottle", name: "water bottle" }, { cls: "cup", name: "cup" }, { cls: "cell phone", name: "phone" },
      { cls: "teddy bear", name: "teddy bear" }, { cls: "book", name: "book" }],
    own_phrases: ["Please call my daughter"],
    phrases: ["Yes", "No", "Thank you", "I'm uncomfortable", "Please adjust my pillow", "I'm in pain", "I love you", "Please call my daughter"] });
  $("live").src = `/crop.jpg?pan=${pose.pan}&tilt=${pose.tilt}&w=22.3&h=13.4&v=demo`;
  const fw = 640, fh = 386;
  const items = [
    { name: "Green doll", cls: "personal", personal: true, sim: .87, conf: .87, box: [30, 205, 215, 360], center_dist: .3 },
    { name: "phone", cls: "cell phone", conf: .81, clip: "phone", box: [235, 268, 520, 372], center_dist: .25 },
    { name: "water bottle", cls: "bottle", conf: .74, clip: "water bottle", box: [478, 10, 566, 150], center_dist: .4 },
  ];
  const pipe = { model: "best.pt", yolo_ms: 21, yolo_boxes: 3, clip_on: true, clip_ms: 64, kept: 2,
    dropped: [{ name: "TV remote", clip: "screwdriver" }], personal: [{ name: "Green doll", sim: .87 }], personal_items: 1,
    personal_ms: 180, personal_method: "proposals", tracks: 3 };
  const live = () => ER.emit({ t: "live", frame_w: fw, frame_h: fh, locked: false, pipe, items });
  $("live").onload = live;
  setInterval(live, 500);
  CAP.demoProps = { frame_w: fw, frame_h: fh, boxes: items.map((i) => ({ box: i.box, label: i.personal ? "teddy bear" : i.name, source: "yolo", conf: i.conf })) };
  ER.emit({ t: "log_history", items: [
    { time: now - 3600, kind: "system", text: "EyeReach started. Room camera connected." },
    { time: now - 2400, kind: "request", text: "Water bottle: Help me drink" },
    { time: now - 2390, kind: "alert", text: "Nurse alert: “Could you help me drink some water, please?”" },
    { time: now - 2100, kind: "system", text: "Request done: the water bottle was picked up" },
    { time: now - 600, kind: "request", text: "Say something: “Please adjust my pillow”" },
    { time: now - 120, kind: "emergency", text: "Emergency: eyes closed for 3 seconds. Alarm acknowledged." },
  ].reverse() });
  let t = 0;
  setInterval(() => {
    t += 0.12;
    const w = (Math.sin(t) + 1) / 2;
    ER.emit({ t: "face", present: true, mode: "lips", lips_left: 0.2 + 0.9 * w, lips_right: 0.1, lips_pucker: 0.35,
      lips_state: w > 0.82 ? "prev" : null, lips_progress: w > 0.82 ? 1 : 0, lips_confirm: "brow_raise", eyes_closed_s: 0.2, help_s: 3, quality: "ok" });
  }, 120);
  if (new URLSearchParams(location.search).has("photos")) {
    $("pName").value = "Grandpa's mug"; $("pBase").value = "teddy bear";
    $("live").addEventListener("load", () => { setTimeout(() => { for (let i = 0; i < 2; i++) { CAP.slot = i; photos[i] = demoCrop(items[0].box); } CAP.slot = 2; renderSlots(); }, 300); }, { once: true });
  }
}
