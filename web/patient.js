// EyeReach patient screen. Input is face gestures only (no mouse, no touch, no gaze):
//   prev / next -> move the highlight (the Mac says the name, the camera turns to it)
//   choose      -> pick the highlighted choice
//   emergency   -> HELP from anywhere (both eyes closed 3 s)
// One clear thing at a time: the highlighted choice is huge and centred; at most 6 choices per screen.
// ?demo=1 renders with fake data and sends nothing (see the bottom of this file).
const $ = (id) => document.getElementById(id);

let room = null, patient = { scan_mode: "two_switch", auto_scan_s: 2, speak_items: true };
const S = { screen: "home", tiles: [], idx: 0, item: null, from: null, sentAt: 0, t0: 0, gestures: 0, emergency: false,
  crumbs: ["Room"], busy: false, ringBlock: false, hlObj: null, hlAt: 0, seenNow: false };
let autoTimer = null;
const PER_PAGE = 4;          // objects / phrases per screen (+ Back + More = 6 at most)

// ---------------------------------------------------------------- fit the page to any screen (designed at 1736 x 1050)
function fit() {
  const z = Math.max(0.6, Math.min(window.innerWidth / 1736, window.innerHeight / 1050));
  document.documentElement.style.zoom = z;
  document.documentElement.style.setProperty("--vh", `${window.innerHeight / z}px`);
  $("app").style.height = `${window.innerHeight / z}px`;
}
window.addEventListener("resize", () => { fit(); paint(); });
fit();

// ---------------------------------------------------------------- the things in the room
// One entry per name (the most recently seen wins), so the patient never sees the same name twice.
function objects() {
  if (!room) return [];
  const all = [...(room.fixed || []).map((o) => ({ ...o, layer: "fixed" })), ...(room.moving || []).map((o) => ({ ...o, layer: "moving" }))]
    .filter((o) => o && o.name && !(o.cls === "personal" && o.name === "personal"));
  const by = new Map();
  for (const o of all) {
    const k = o.name.toLowerCase(), cur = by.get(k);
    if (!cur || (o.seen || 0) > (cur.seen || 0)) by.set(k, o);
  }
  return [...by.values()];
}
const byPan = (a, b) => a.pan - b.pan;
const objKey = (o) => String(o.name).toLowerCase();

// A STABLE list of the things in the room. Ordered left → right (by direction) when first seen;
// later room updates only update details in place, append new things at the end, and drop things
// that have gone (never the one that is highlighted right now). The patient's list never jumps.
const OBJ = { order: [], map: new Map() };
let imgVer = null;            // picture version used in crop URLs (changes only when the room picture changes)
// prune = false while the patient is browsing the list: things that have gone stay put until they leave the screen.
function mergeObjects(prune = true) {
  const fresh = new Map(objects().map((o) => [objKey(o), o]));
  const hl = S.hlObj ? objKey(S.hlObj) : null;
  const keep = [];
  for (const k of OBJ.order) {
    if (fresh.has(k)) { OBJ.map.set(k, fresh.get(k)); keep.push(k); }
    else if (!prune || k === hl) keep.push(k);             // still on screen / highlighted: keep it for now
    else OBJ.map.delete(k);
  }
  const added = [...fresh.keys()].filter((k) => !keep.includes(k)).map((k) => fresh.get(k)).sort(byPan);
  for (const o of added) { OBJ.map.set(objKey(o), o); keep.push(objKey(o)); }
  OBJ.order = keep;
}
const orderedObjects = () => OBJ.order.map((k) => OBJ.map.get(k)).filter(Boolean);
function cropUrl(o) {
  if (!room || !room.has_image) return null;
  if (imgVer == null) imgVer = room.version;
  return `/crop.jpg?pan=${o.pan}&tilt=${o.tilt}&w=${o.w || 10}&h=${o.h || 10}&px=900&v=${imgVer}`;
}
// keep each picture's URL unless the thing really moved (> 3°) or the room picture changed: no reloads, no flicker
const IMG = new Map();
function stableCrop(o) {
  const k = objKey(o), c = IMG.get(k);
  if (c && c.ver === imgVer && Math.abs(c.pan - o.pan) < 3 && Math.abs(c.tilt - o.tilt) < 3) return c.url;
  const url = cropUrl(o);
  IMG.set(k, { url, pan: o.pan, tilt: o.tilt, ver: imgVer });
  return url;
}
function objTile(o) {
  return { kind: "object", key: `obj:${objKey(o)}`, o, name: o.name, sub: directionWords(o.pan), img: stableCrop(o), icon: objectIcon(o.name, o.cls) };
}
const BACK = () => ({ kind: "back", key: "back", name: "Back", sub: "", icon: "back", cls: "back" });
const tileKey = (t) => t && (t.key || `${t.kind}:${t.name}`);

// ---------------------------------------------------------------- screens
function homeTiles() {
  const objs = orderedObjects();
  const shown = objs.length > 3 ? objs.slice(0, 2) : objs;          // 6 choices at most; the rest under "More things"
  const tiles = shown.map(objTile);
  if (objs.length > 3) tiles.push({ kind: "more", key: "more", name: "More things", sub: "", icon: "grid" });
  tiles.push({ kind: "recheck", key: "recheck", name: "Look around again", sub: "", icon: "refresh" });
  tiles.push({ kind: "phrases", key: "phrases", name: "Say something", sub: "", icon: "speech" });
  tiles.push({ kind: "help", key: "help", name: room?.help?.label || "Call nurse", sub: "", icon: "bell", cls: "help" });
  return tiles;
}
function home() {
  if (room) mergeObjects(true);                            // a fresh visit: now drop things that have gone
  show("home", ["Room"], "What would you like?", homeTiles(), 0);
}

function moreTiles(page) {
  const list = orderedObjects().slice(2);
  const pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
  page = ((page % pages) + pages) % pages;
  const tiles = [BACK(), ...list.slice(page * PER_PAGE, page * PER_PAGE + PER_PAGE).map(objTile)];
  if (pages > 1) tiles.push({ kind: "page", key: "page", target: "more", page: page + 1, name: page + 1 < pages ? "More" : "From the start", sub: "", icon: "more" });
  return { tiles, page };
}
function more(page = 0) {
  const r = moreTiles(page);
  S.from = { screen: "more", page: r.page };
  show("more", ["Room", "More things"], "What would you like?", r.tiles, 1);
}

// A room update while browsing: refresh the current list quietly. Same highlighted item (by identity),
// no speaking, no camera move, nothing reordered.
function refreshList() {
  const cur = tileKey(S.tiles[S.idx]);
  let tiles;
  if (S.screen === "home") tiles = homeTiles();
  else if (S.screen === "more") tiles = moreTiles(S.from?.page || 0).tiles;
  else return;
  const sig = (ts) => ts.map((t) => `${tileKey(t)}|${t.name}|${t.sub}|${t.img || ""}`).join("~");
  if (sig(tiles) === sig(S.tiles)) return;                   // nothing visible changed
  let idx = tiles.findIndex((t) => tileKey(t) === cur);
  if (idx === -1) idx = Math.min(S.idx, tiles.length - 1);
  renderTiles(tiles);
  S.idx = idx;
  paint();
  const t = S.tiles[S.idx];
  if (t && t.kind === "object" && S.hlObj && objKey(t.o) === objKey(S.hlObj)) {
    S.hlObj = t.o;                                           // fresher details, same thing: no "look", no speech
    $("capWhere").textContent = cap(directionWords(t.o.pan));
  }
}

function actionsFor(o) {
  const from = S.screen === "more" ? S.from : (S.screen === "actions" ? S.from : { screen: "home" });
  S.item = o;
  const acts = (o.actions || []).slice(0, 5).map((a) => ({ kind: "action", name: a.label, sub: "", act: a, icon: actionIcon(a.label, o.name), cls: "word" }));
  show("actions", ["Room", cap(o.name)], "What should happen?", [BACK(), ...acts], acts.length ? 1 : 0);
  S.from = from;
}

function phrases(page = 0) {
  const list = room?.phrases || [];
  const pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
  page = ((page % pages) + pages) % pages;
  const tiles = [BACK(), ...list.slice(page * PER_PAGE, page * PER_PAGE + PER_PAGE)
    .map((p) => ({ kind: "phrase", name: p, sub: "", icon: phraseIcon(p), cls: "word" }))];
  if (pages > 1) tiles.push({ kind: "page", target: "phrases", page: page + 1, name: page + 1 < pages ? "More" : "From the start",
    sub: "", icon: "more" });
  S.from = { screen: "home" };
  show("phrases", ["Room", "Say something"], "I'll say it out loud", tiles, list.length ? 1 : 0);
}

function sent(item, label, say, urgent) {
  S.screen = "sent"; S.sentAt = Date.now();
  S.tiles = [{ kind: "done", name: "Done", sub: "Back to the start" }]; S.idx = 0;
  $("chooser").hidden = true; $("looking").hidden = true;
  $("stage").classList.remove("is-looking"); $("lpanoWrap").hidden = true;
  const el = $("sent");
  el.hidden = false; el.className = `sent${urgent ? " urgent" : ""}`;
  el.style.animation = "none"; void el.offsetWidth; el.style.animation = "";
  $("sentKicker").innerHTML = `${icon(urgent ? "bell" : "check")}<span>${urgent ? "Nurse called" : "Asked for you"}</span>`;
  $("sentMain").textContent = urgent ? "Help is coming" : cap(label);
  $("sentItem").textContent = urgent ? "" : `Asked for: ${item}`;
  $("sentItem").hidden = urgent;
  $("sentNote").textContent = urgent ? "Someone is on the way. You don't need to do anything."
    : "The camera is pointing at it, so whoever comes in can see what you mean.";
  setCrumbs(urgent ? ["Room", "Call nurse"] : ["Room", cap(item), cap(label)]);
  $("backHint").hidden = true;
  $("sentDone").classList.remove("accepted");
  if (urgent) { S.hlObj = null; $("seen").hidden = true; showCaption(null); }
  stopAuto();
}

// "Look around again": calm full-screen state while the camera checks the room (status.rechecking / status.scan.running)
let lookFallback = null;
function looking(asked) {
  if (S.screen !== "looking") {
    S.screen = "looking"; S.tiles = []; S.lookBusySeen = false;
    $("chooser").hidden = true; $("sent").hidden = true; $("looking").hidden = false;
    $("stage").classList.add("is-looking"); $("lpanoWrap").hidden = false;
    lpanoLoad(true); lpanoView();
    $("lookKicker").innerHTML = `${icon("refresh")}<span>${asked ? "You asked me to look again" : "Checking the room"}</span>`;
    setCrumbs(["Room", "Look around again"]);
    $("backHint").hidden = true;
    showCaption(null);
    $("cam").classList.remove("idle");      // the live camera stays clear while it looks around
    stopAuto();
  }
  clearTimeout(lookFallback);
  // if the backend never reports that it is busy, go back home after a while
  if (asked) lookFallback = setTimeout(() => { if (S.screen === "looking" && !S.lookBusySeen) home(); }, 10000);
}
// the room picture strip: swap in each new version only once it has loaded (no flicker), cross-fading
let lpVer = null, lpFront = "lpA", lpPose = { pan: 0, tilt: 0 }, lpFov = [49, 29.4];
function lpanoLoad(force) {
  if (!room || !room.has_image) return;
  const v = room.version;
  if (!force && v === lpVer) return;
  lpVer = v;
  const url = `/room.jpg?v=${v}`;
  const pre = new Image();
  pre.onload = () => {
    if (lpVer !== v) return;
    const back = lpFront === "lpA" ? "lpB" : "lpA";
    $(back).src = url; $(back).style.zIndex = 2; $(lpFront).style.zIndex = 1;
    $(back).classList.add("show");
    const old = lpFront; lpFront = back;
    setTimeout(() => { if (lpFront !== old) $(old).classList.remove("show"); }, 520);
  };
  pre.src = url;
}
function lpanoView() {
  if (!room || !room.tilt_range) return;
  const [W, H] = room.size || [3600, 640];
  $("lpano").style.setProperty("--ar", W / H);
  const [tmin, tmax] = room.tilt_range;
  const x = ((((lpPose.pan + 180) % 360) + 360) % 360) / 360 * 100, y = (tmax - lpPose.tilt) / (tmax - tmin) * 100;
  const w = lpFov[0] / 360 * 100, h = lpFov[1] / (tmax - tmin) * 100;
  Object.assign($("lview").style, { left: `${x - w / 2}%`, top: `${y - h / 2}%`, width: `${w}%`, height: `${h}%` });
  $("lview").classList.add("on");
}
$("lruler").innerHTML = [[-180, "Behind"], [-90, "Left"], [0, "In front"], [90, "Right"], [180, "Behind"]].map(([p, t]) => {
  const x = (p + 180) / 360 * 100;
  const st = x <= 0 ? "left:0;transform:none" : x >= 100 ? "right:0;transform:none" : `left:${x}%`;
  return `<span style="${st}">${t}</span>`;
}).join("");
ER.on("room_image", (m) => {
  if (room) { room.version = m.version; room.has_image = true; }
  imgVer = m.version;
  if (S.screen === "looking") lpanoLoad();
});

function lookProgress(m) {
  const sc = m.scan || {};
  const scanning = !!sc.running && sc.total > 0;
  $("lookProg").hidden = !scanning;
  $("lookBar").style.width = scanning ? `${Math.min(100, (sc.done / sc.total) * 100)}%` : "0";
  $("lookCount").textContent = scanning ? `Photo ${sc.done} of ${sc.total}` : "";
  $("lookNote").textContent = scanning ? "The camera is looking all the way round the room."
    : "The camera is checking the usual places. This takes a moment.";
}

function show(screen, crumbs, prompt, tiles, start = 0) {
  S.screen = screen;
  $("sent").hidden = true; $("looking").hidden = true; $("chooser").hidden = false;
  $("stage").classList.remove("is-looking"); $("lpanoWrap").hidden = true;
  $("prompt").textContent = prompt;
  setCrumbs(crumbs);
  $("backHint").hidden = !tiles.some((t) => t.kind === "back");
  $("backHint").innerHTML = `${icon("back")}<span>Back is on the left</span>`;
  renderTiles(tiles);
  highlight(start, false);
  startAuto();
}

function setCrumbs(list) {
  S.crumbs = list;
  $("crumbs").innerHTML = list.map((c, i) => `${i ? icon("next") : ""}<span class="c">${esc(c)}</span>`).join("");
}

// ---------------------------------------------------------------- carousel
function renderTiles(tiles) {
  S.tiles = tiles;
  $("carousel").innerHTML = tiles.map((t, i) => {
    const long = String(t.name).length > 16 ? " long" : "";
    const pic = t.img ? `<img src="${t.img}" alt="" onerror="this.replaceWith(document.createRange().createContextualFragment(icon('${t.icon || "thing"}')))">`
      : icon(t.icon || "thing");
    return `<div class="slot" data-i="${i}"><div class="card ${t.cls || ""}">
      <div class="cring"></div>
      <div class="pic">${pic}</div>
      <div class="txt"><div class="name${long}">${esc(cap(t.name))}</div>${t.sub ? `<div class="sub">${esc(t.sub)}</div>` : ""}</div>
    </div></div>`;
  }).join("");
  $("pager").innerHTML = tiles.length > 1 ? tiles.map(() => "<i></i>").join("") : "";
}

// Place every card relative to the highlighted one (wraps round, like the highlight does).
function paint() {
  const n = S.tiles.length, car = $("carousel");
  if (!n || !car) return;
  const W = car.clientWidth, cw = 540, side = 0.6, gap = 44;
  const step = cw / 2 + gap + (cw * side) / 2;
  document.querySelectorAll(".slot").forEach((el) => {
    const i = +el.dataset.i;
    let off = (((i - S.idx) % n) + n) % n;
    if (off > n / 2) off -= n;
    if (n === 2 && off === -1) off = 1;
    const a = Math.abs(off);
    const x = off === 0 ? 0 : Math.sign(off) * (step + (a - 1) * (cw * side + gap));
    const sc = off === 0 ? 1 : side;
    el.style.transform = `translate(-50%, -50%) translateX(${x}px) scale(${sc})`;
    el.classList.toggle("on", off === 0);
    el.classList.toggle("side", a === 1);
    el.classList.toggle("gone", a > 1 || (Math.abs(x) - cw * sc / 2) > W / 2);
    el.style.zIndex = String(10 - a);
  });
  document.querySelectorAll("#pager i").forEach((d, i) => d.classList.toggle("on", i === S.idx));
}

function highlight(i, speakIt = true) {
  if (!S.tiles.length) return;
  S.idx = (i + S.tiles.length) % S.tiles.length;
  paint();
  const t = S.tiles[S.idx];
  const o = t.kind === "object" ? t.o : (S.screen === "actions" ? S.item : null);
  S.hlObj = o; S.hlAt = Date.now(); S.seenNow = false;
  $("seen").hidden = true;
  if (o) {
    ER.send({ cmd: "look", pan: o.pan, tilt: o.tilt });   // the camera turns to what's highlighted
    showCaption(o);
  } else {
    showCaption(null);
  }
  if (speakIt && patient.speak_items) ER.send({ cmd: "speak", text: t.name });
}

function showCaption(o) {
  $("caption").classList.toggle("empty", !o);
  $("cam").classList.toggle("idle", !o);
  if (o) { $("capName").textContent = cap(o.name); $("capWhere").textContent = cap(directionWords(o.pan)); }
  $("reticle").classList.toggle("on", !!o && camLive);
  if (!o) $("boxes").innerHTML = "";
}

// ---------------------------------------------------------------- choose
function accepted() {
  const el = S.screen === "sent" ? $("sentDone") : document.querySelector(".slot.on .card");
  if (!el) return;
  el.classList.remove("accepted"); void el.offsetWidth; el.classList.add("accepted");
  setTimeout(() => el.classList.remove("accepted"), 260);
}

function choose() {
  const t = S.tiles[S.idx];
  if (!t || S.busy) return;
  S.ringBlock = true;
  accepted();
  const secs = S.t0 ? (Date.now() - S.t0) / 1000 : 0;
  // say / send straight away; move to the next screen after the short "accepted" animation
  let next = null;
  switch (t.kind) {
    case "object": ER.send({ cmd: "speak", text: `${t.o.name}. What would you like?` }); next = () => actionsFor(t.o); break;
    case "more": next = () => more(0); break;
    case "page": next = () => (t.target === "more" ? more(t.page) : phrases(t.page)); break;
    case "phrases": next = () => phrases(0); break;
    case "recheck": ER.send({ cmd: "recheck", spoken: true }); next = () => looking(true); break;
    case "back":
      next = S.screen === "actions" && S.from?.screen === "more" ? () => more(S.from.page) : home;
      break;
    case "phrase": ER.send({ cmd: "speak", text: t.name }); toast(`Said: “${t.name}”`, "ok"); break;
    case "action":
      ER.send({ cmd: "request", item: S.item.name, cls: S.item.cls, action: t.act.label, say: t.act.say,
                priority: t.act.priority || "normal", seconds: secs, gestures: S.gestures });
      next = () => sent(S.item.name, t.act.label, t.act.say, t.act.priority === "high");
      S.t0 = 0; S.gestures = 0;
      break;
    case "help": {
      const h = room?.help || { label: "Call nurse", say: "I need help, please.", priority: "high" };
      ER.send({ cmd: "request", item: "nurse", action: h.label, say: h.say, priority: "high", seconds: secs, gestures: S.gestures });
      next = () => sent("Nurse", "I need help", h.say, true);
      S.t0 = 0; S.gestures = 0;
      break;
    }
    case "done": ER.send({ cmd: "center" }); next = home; break;
  }
  if (next) {
    S.busy = true;
    setTimeout(() => { S.busy = false; if (!S.emergency) { next(); startAuto(); } }, 240);
  }
}

// ---------------------------------------------------------------- auto scan (one-gesture patients)
let holding = false;     // the choose gesture has started: freeze the highlight
function startAuto(firstDelay = 1.0) {
  stopAuto();
  if (patient.scan_mode !== "auto" || S.screen === "sent") return;
  const step = () => {
    if (!S.emergency && !holding) highlight(S.idx + 1);
    autoTimer = setTimeout(step, patient.auto_scan_s * 1000);
  };
  autoTimer = setTimeout(step, (patient.auto_scan_s + firstDelay) * 1000);
}
function stopAuto() { clearTimeout(autoTimer); autoTimer = null; }

// ---------------------------------------------------------------- gesture legend (depends on the input mode)
const RING_LEN = 106.8;
function ringHTML(ic) {
  return `<span class="ring"><svg viewBox="0 0 40 40"><circle class="t" cx="20" cy="20" r="17"/><circle class="f" cx="20" cy="20" r="17"/></svg><span class="ring-ic">${icon(ic)}</span></span>`;
}
function setLegend(chips) {
  $("gests").innerHTML = chips.map((c) => `<div class="g" id="g-${c.id}">${ringHTML(c.icon)}<span><b>${esc(c.key)}</b><small>${esc(c.what)}</small></span></div>`).join("");
}
function legendFor(p) {
  const confirm = p.lips_confirm === "mouth_pucker" ? "Pucker, hold" : "Eyebrows up, hold";
  const one = { mouth_open: "Open mouth", smile: "Smile", brow_raise: "Raise eyebrows", mouth_pucker: "Pucker",
    eye_squeeze: "Squeeze eyes", mouth_left: "Mouth left", mouth_right: "Mouth right" }[p.next_gesture] || "Your gesture";
  switch (p.input) {
    case "lips": return [{ id: "prev", key: "Lips left", what: "← previous", icon: "left" },
      { id: "next", key: "Lips right", what: "next →", icon: "right" }, { id: "choose", key: confirm, what: "= choose", icon: "check" }];
    case "mouth": return [{ id: "prev", key: "Mouth left", what: "← previous", icon: "left" },
      { id: "next", key: "Mouth right", what: "next →", icon: "right" }, { id: "choose", key: "Pucker", what: "= choose", icon: "check" }];
    case "winks": return [{ id: "prev", key: "Wink left eye", what: "← previous", icon: "left" },
      { id: "next", key: "Wink right eye", what: "next →", icon: "right" }, { id: "choose", key: "Hold a wink", what: "= choose", icon: "check" }];
    case "one": case "pucker":
      if (p.scan_mode === "step") return [{ id: "next", key: `${one}, quick`, what: "next →", icon: "right" },
        { id: "choose", key: `${one}, hold`, what: "= choose", icon: "check" }];
      return [{ id: "next", key: "It moves by itself", what: "wait for your choice", icon: "right" },
        { id: "choose", key: `${p.input === "pucker" ? "Pucker" : one}, hold`, what: "= choose", icon: "check" }];
    default: return [{ id: "next", key: "Pucker", what: "next →", icon: "right" },
      { id: "choose", key: "Long blink", what: "= choose", icon: "check" }];
  }
}
function setRing(id, v, active) {
  const g = $(`g-${id}`);
  if (!g) return;
  g.querySelector(".f").style.strokeDashoffset = RING_LEN * (1 - Math.max(0, Math.min(1, v || 0)));
  g.classList.toggle("active", !!active);
}
function flash(id) {
  const el = $(`g-${id}`);
  if (!el) return;
  el.classList.remove("fired"); void el.offsetWidth; el.classList.add("fired");
  setTimeout(() => el.classList.remove("fired"), 320);
}
// fill: half the ring for "how far", the other half for "how long it's held"
const fill = (level, state, mine, prog) => (state === mine ? 0.5 + 0.5 * (prog || 0) : (level || 0) < 0.12 ? 0 : 0.5 * Math.min(1, level));

// ---------------------------------------------------------------- input
function onGesture(g) {
  if (g === "emergency") { ER.send({ cmd: "emergency" }); return; }
  if (S.emergency || S.screen === "looking") return;
  if (!S.t0 && S.screen === "home") S.t0 = Date.now();
  if (g === "next" || g === "prev" || g === "choose") S.gestures++;
  if (g === "next" || g === "prev") {
    flash(g);
    if (S.screen === "sent" || S.busy) return;
    if (patient.scan_mode !== "auto") highlight(S.idx + (g === "prev" ? -1 : 1));
  } else if (g === "choose") {
    flash("choose");
    choose();
    startAuto();
  }
}
ER.on("gesture", (m) => onGesture(m.g));

let faceGoneSince = 0, faceBadSince = 0;
ER.on("face", (f) => {
  let L = 0, R = 0, C = 0, aL = false, aR = false, aC = false, hold = 0;
  const m = f.mode;
  if (m === "lips") {
    const st = f.lips_state, pr = f.lips_progress;
    L = fill(f.lips_left, st, "prev", pr); R = fill(f.lips_right, st, "next", pr); C = fill(f.lips_pucker, st, "choose", pr);
    aL = st === "prev"; aR = st === "next"; aC = st === "choose"; hold = st === "choose" ? pr : 0;
  } else if (m === "mouth") {
    const st = f.mouth_active, pr = f.mouth_progress, v = f.mouth || {};
    L = fill(v.prev, st, "prev", pr); R = fill(v.next, st, "next", pr); C = fill(v.choose, st, "choose", pr);
    aL = st === "prev"; aR = st === "next"; aC = st === "choose"; hold = st === "choose" ? pr : 0;
  } else if (m === "one" && f.step) {
    R = f.sl_value; C = f.sl_progress; aR = f.sl_value >= 1 && f.sl_progress < 1; aC = f.sl_progress >= 1; hold = f.sl_progress;
  } else if (m === "one" || m === "pucker") {
    holding = f.next_hold > 0;
    R = f.next; C = f.next_hold; aR = f.next >= 1; aC = holding; hold = f.next_hold;
  } else if (m === "winks") {
    L = f.wink_left; R = f.wink_right; C = f.wink_side ? f.wink_held_s / f.wink_choose_s : 0;
    aL = f.wink_side === "left"; aR = f.wink_side === "right"; hold = C;
  } else {
    const c = f.eyes_closed_s || 0;
    R = f.next; C = Math.min(1, c / 3.0); aC = c >= f.choose_min && c <= f.choose_max; hold = aC ? C : 0;
  }
  setRing("prev", L, aL); setRing("next", R, aR); setRing("choose", C, aC);
  // emergency ring: eyes closed / help time
  const help = f.help_s ? Math.min(1, (f.eyes_closed_s || 0) / f.help_s) : 0;
  document.querySelector("#sos .f").style.strokeDashoffset = RING_LEN * (1 - help);
  // the focused card's ring fills while "choose" is held (not again until the gesture is released)
  if (!aC) S.ringBlock = false;
  const p = S.ringBlock ? 0 : Math.max(0, Math.min(1, hold || 0));
  const ring = document.querySelector(".slot.on .cring");
  if (ring) { ring.style.setProperty("--p", p); ring.classList.toggle("show", p > 0.02); }
  $("sentDone").style.setProperty("--p", p);

  // calm notice when the face can't be seen
  const now = Date.now();
  if (f.present === false) faceGoneSince ||= now; else faceGoneSince = 0;
  const bad = f.frozen || (f.quality && f.quality !== "ok");
  if (bad) faceBadSince ||= now; else faceBadSince = 0;
  const show = (faceGoneSince && now - faceGoneSince > 1500) || (faceBadSince && now - faceBadSince > 1500);
  if (show) {
    const q = f.quality;
    $("veilTitle").textContent = f.frozen ? "The face camera has paused" : "I can't see your face right now";
    $("veilSub").textContent = f.quality_msg || (f.frozen ? "It should come back in a moment."
      : q === "too_dark" ? "It's a little too dark. Some more light will help."
      : q === "too_far" ? "You're a little far from the screen."
      : q === "turned_away" ? "Your face is turned away a little."
      : "It will carry on by itself as soon as it can.");
  }
  $("veil").hidden = !show;
  $("calib").hidden = !f.calibrating || show;
  if (f.calibrating) $("calib").querySelector("span").textContent = f.calibrate_msg || "Getting to know your resting face. Relax for a moment.";
  // small self-view: green = face ok, amber = calibrating / hard to see, red = can't see
  const lvl = f.present === false || f.frozen ? "bad" : (f.calibrating || bad) ? "warn" : "ok";
  $("selfieDot").className = `selfie-dot ${lvl}`;
  $("selfieMsg").textContent = lvl === "ok" ? "" : f.calibrating ? (f.calibrate_msg || "Relax for a moment")
    : (f.quality_msg || (f.present === false ? "Can't see your face" : "Face hard to see"));
});

ER.on("room", (m) => {
  const first = !room; room = m;
  mergeObjects(!(S.screen === "home" || S.screen === "more"));
  if (first) { home(); return; }
  if (S.screen === "home" || S.screen === "more") refreshList();     // other screens never change on a room update
  else if (S.screen === "looking") { lpanoLoad(); lpanoView(); }
});
ER.on("patient", (p) => {
  patient = { ...patient, ...p };
  setLegend(legendFor(p));
  if (p.input === "lips" || p.input === "mouth" || p.input === "winks") { stopAuto(); return; }
  if (p.input === "one" || p.input === "pucker") {
    if (p.scan_mode === "step") { stopAuto(); return; }
    patient.scan_mode = "auto";
  }
  startAuto();
});
ER.on("face", (f) => {          // pick up the confirm gesture's name once (lips mode)
  if (f.lips_confirm && patient.input === "lips" && patient.lips_confirm !== f.lips_confirm) {
    patient.lips_confirm = f.lips_confirm; setLegend(legendFor(patient));
  }
});

// Live recognition: is the highlighted thing really there right now? (no numbers on this screen)
ER.on("live", (m) => {
  const o = S.hlObj;
  if (camLive) drawBoxes($("boxes"), $("live"), m, "cover", { only: o ? o.name : "\u0000", focus: o && o.name, plain: true });
  // one marker at a time: the box when the object is seen, otherwise the centre ring
  $("reticle").classList.toggle("on", camLive && !!o && !$("boxes").children.length);
  if (!o || !camLive || Date.now() - S.hlAt < 1200) return;       // give the camera time to arrive
  const hit = (m.items || []).some((it) => it.name === o.name && it.center_dist < 0.45);
  if (hit) S.seenNow = true;
  if (o.layer === "fixed" || !("cls" in o)) return;     // fixed things aren't detected live
  $("seen").hidden = false;
  $("seen").className = `seen ${S.seenNow ? "yes" : "no"}`;
  $("seen").innerHTML = S.seenNow ? `${icon("check")}Seen now` : "Not in view right now";
});
// After a request: the gimbal is locked on the object; when someone takes it away, the request is done.
ER.on("taken", () => {
  if (S.screen !== "sent") return;
  $("sent").classList.add("done");
  $("sentKicker").innerHTML = `${icon("check")}<span>Done</span>`;
  $("sentNote").textContent = "Someone picked it up. Thank you.";
  ER.send({ cmd: "speak", text: "Thank you." });
  setTimeout(() => { if (S.screen === "sent") { ER.send({ cmd: "center" }); home(); } }, 4000);
});

let camLive = true;
ER.on("status", (m) => {
  if (m.pose) lpPose = m.pose;
  if (m.fov) lpFov = m.fov;
  if (S.screen === "looking") lpanoView();
  const busy = !!m.rechecking || !!(m.scan && m.scan.running);
  if (busy) {
    if (S.screen !== "looking" && !S.emergency) looking(false);
    S.lookBusySeen = true;
    lookProgress(m);
  } else if (S.screen === "looking" && S.lookBusySeen) {
    home();
  }
  camLive = !!m.live;
  $("offline").hidden = camLive;
  $("offline").innerHTML = `${icon("camera")}<span>${m.pi ? "The room camera is starting…" : "The room camera is reconnecting…"}</span>`;
  $("live").style.opacity = camLive ? 1 : 0;
  $("reticle").classList.toggle("on", camLive && !!S.hlObj);
  if (!camLive) { $("seen").hidden = true; $("boxes").innerHTML = ""; }
});
ER.on("_health", () => renderLights($("lights"), { pi: "Camera", video: "Video", face: "Face", model: "Recognition" }));
ER.on("emergency", (m) => {
  S.emergency = m.on; $("emergency").hidden = !m.on;
  if (!m.on) home();
});

// caregiver keys (the patient never needs these): A = stop alarm.  Arrows/Enter = simulate gestures for testing.
document.addEventListener("keydown", (e) => {
  if (e.key === "a" || e.key === "A") ER.send({ cmd: "ack" });
  if (e.key === "ArrowLeft") onGesture("prev");
  if (e.key === "ArrowRight" || e.key === " ") onGesture("next");
  if (e.key === "Enter") onGesture("choose");
  if (e.key === "h" || e.key === "H") onGesture("emergency");
});
$("ackBtn").addEventListener("click", () => ER.send({ cmd: "ack" }));
$("sosIc").innerHTML = icon("eyeClosed");
$("emIcon").innerHTML = icon("bell");
$("veilIcon").innerHTML = icon("face");
$("calib").innerHTML = `${icon("smile")}<span>Getting to know your resting face. Relax for a moment.</span>`;
setLegend(legendFor({ input: "lips" }));
renderLights($("lights"), { pi: "Camera", video: "Video", face: "Face", model: "Recognition" });
// Back to the start automatically a minute after a request
setInterval(() => { if (S.screen === "sent" && Date.now() - S.sentAt > 60000) { ER.send({ cmd: "center" }); home(); } }, 2000);

$("faceImg").src = "/face.mjpg";      // read-only stream, also fine in demo mode
if (!ER.demo) {
  $("live").src = "/live.mjpg";
  ER.connect();
} else {
  demo();
}

// ---------------------------------------------------------------- demo mode (?demo=1): fake data, sends nothing
// &state= home | actions | hold | sent | taken | face | dark | calib | emergency | phrases | more | nurse | offline
function demo() {
  const q = new URLSearchParams(location.search), state = q.get("state") || "home";
  const acts = (n) => ({
    "water bottle": [{ label: "Bring it to me", say: "Could you bring me my water bottle, please?" }, { label: "Help me drink", say: "Could you help me drink some water, please?" }],
    cup: [{ label: "I'm thirsty", say: "I'm thirsty. Could I have a drink, please?" }, { label: "Bring it to me", say: "Could you bring me the cup, please?" }],
    phone: [{ label: "Bring my phone", say: "" }, { label: "Call my family", say: "" }],
    glasses: [{ label: "Put them on me", say: "" }],
    tissues: [{ label: "I need a tissue", say: "" }],
    window: [{ label: "Open it", say: "" }, { label: "Close it", say: "" }, { label: "Close the curtains", say: "" }],
    TV: [{ label: "Turn it on", say: "" }, { label: "Turn it off", say: "" }],
  }[n] || [{ label: "Bring it to me", say: "" }]);
  const now = Date.now() / 1000;
  const mv = [
    { id: "m1", name: "Green doll", cls: "personal", pan: -56, tilt: -22, w: 9, h: 8, seen: now - 50 },
    { id: "m2", name: "phone", cls: "cell phone", pan: -38, tilt: -24, w: 9, h: 6, seen: now - 5 },
    { id: "m3", name: "water bottle", cls: "bottle", pan: -26.6, tilt: -3, w: 6, h: 7, seen: now - 2 },
    { id: "m4", name: "glasses", cls: "glasses", pan: -8, tilt: -26, w: 9, h: 6, seen: now - 9 },
    { id: "m5", name: "tissues", cls: "tissues", pan: 60, tilt: -4, w: 8, h: 6, seen: now - 30 },
  ];
  const fx = [{ id: "f1", name: "window", pan: -20, tilt: 14, w: 14, h: 12 }, { id: "f2", name: "TV", pan: 164.8, tilt: 7, w: 8.8, h: 4.7 }];
  const R = { t: "room", version: 384, has_image: true, size: [3600, 640], tilt_range: [-32, 32], detector: "best.pt",
    fixed: fx.map((o) => ({ ...o, actions: acts(o.name) })), moving: mv.map((o) => ({ ...o, actions: acts(o.name) })),
    phrases: ["Yes", "No", "Thank you", "I'm uncomfortable", "Please adjust my pillow", "I'm in pain", "I love you"],
    help: { label: "Call nurse", say: "I need help, please.", priority: "high" } };
  const offline = state === "offline";
  const status = { t: "status", pi: !offline, live: !offline, pose: { pan: 0, tilt: 0 }, fov: [49, 29.4], scan: { running: false, done: 0, total: 0 },
    health: { pi: { state: offline ? "reconnecting" : "ok" }, video: { state: offline ? "down" : "ok", fps: 13 },
      model: { state: "ok", weights: "best.pt" }, face: { state: state === "face" || state === "dark" ? "lost" : "ok" } } };
  // the "camera": a crop of the room picture where the camera would point
  let lookAt = null;
  ER.onDemoSend = (msg) => {
    if (msg.cmd === "look") {
      lookAt = { pan: msg.pan, tilt: msg.tilt };
      $("live").src = `/crop.jpg?pan=${msg.pan}&tilt=${msg.tilt}&w=22.3&h=13.4&px=1000&v=demo`;
    }
    if (msg.cmd === "emergency") ER.emit({ t: "emergency", on: true });
    if (msg.cmd === "recheck") {
      setTimeout(() => ER.emit({ ...status, rechecking: true, pose: { pan: -40, tilt: -20 } }), 400);
      setTimeout(() => ER.emit({ ...status, rechecking: true, pose: { pan: 2, tilt: -22 } }), 2000);
      setTimeout(() => ER.emit({ ...status, rechecking: false }), 4000);
    }
    if (msg.cmd === "ack") ER.emit({ t: "emergency", on: false });
  };
  ER.emit({ t: "patient", scan_mode: "step", auto_scan_s: 2.2, speak_items: true, next_gesture: "brow_raise", input: "lips" });
  ER.emit(status);
  ER.emit(R);
  const face = (o = {}) => ER.emit({ t: "face", present: true, mode: "lips", lips_state: null, lips_progress: 0, lips_left: 0.05,
    lips_right: 0.04, lips_pucker: 0.08, lips_confirm: "brow_raise", eyes_closed_s: 0, help_s: 3, quality: "ok", ...o });
  let faceState = {};
  setInterval(() => {
    face(faceState);
    const o = S.hlObj;
    if (o && lookAt) {
      const fw = 640, fh = 384, bw = Math.min(380, (o.w || 8) / 49 * fw * 1.25), bh = Math.min(300, (o.h || 8) / 29.4 * fh * 1.25);
      ER.emit({ t: "live", frame_w: fw, frame_h: fh, items: o.layer === "fixed" ? [] : [{ name: o.name, cls: o.cls, conf: .9, center_dist: .03,
        box: [fw / 2 - bw / 2, fh / 2 - bh / 2, fw / 2 + bw / 2, fh / 2 + bh / 2] }] });
    }
  }, 120);
  const go = (fn) => fn();
  const find = (n) => objects().find((o) => o.name === n);
  if (state === "home") go(() => highlight(1, false));
  if (state === "hold") go(() => { highlight(1, false); faceState = { lips_state: "choose", lips_progress: 0.62, lips_pucker: 1 }; });
  if (state === "actions") go(() => { actionsFor(find("water bottle")); highlight(2, false); });
  if (state === "more") go(() => more(0));
  if (state === "phrases") go(() => phrases(0));
  if (state === "sent" || state === "taken") go(() => { actionsFor(find("water bottle")); sent("water bottle", "Help me drink", "", false);
    if (state === "taken") setTimeout(() => ER.emit({ t: "taken" }), 100); });
  if (state === "nurse") go(() => sent("Nurse", "I need help", "", true));
  if (state === "face") faceState = { present: false };
  if (state === "dark") faceState = { present: true, quality: "too_dark", quality_msg: "It's too dark in here. Turning a light on will help." };
  if (state === "calib") faceState = { calibrating: true };
  if (state === "emergency") go(() => ER.emit({ t: "emergency", on: true }));
  if (state === "churn") {      // room updates while browsing: the list must not jump
    let n = 0;
    setInterval(() => {
      n++;
      let mv2 = mv.map((o) => ({ ...o, seen: now + Math.random() * 100, pan: o.pan + (Math.random() - 0.5) }));
      if (n >= 2) mv2.push({ id: "m9", name: "book", cls: "book", pan: -70, tilt: -20, w: 8, h: 6, seen: now + 200 });
      if (n >= 3) mv2 = mv2.filter((o) => o.name !== "water bottle" && o.name !== "Green doll");
      ER.emit({ ...R, version: 384 + n, moving: mv2.map((o) => ({ ...o, actions: acts(o.name) })) });
    }, 700);
  }
  if (state === "looking") go(() => { highlight(2, false); ER.emit({ ...status, pose: { pan: -40, tilt: -15 }, scan: { running: true, done: 14, total: 36 } }); });
}
