// EyeReach: shared browser code (connection, demo mode, icons, directions in plain words, status lights, boxes).
//
// Demo mode: add ?demo=1 to any page. The page then renders with fake data and sends NO commands
// (no gimbal moves, no speech). Pages feed themselves fake messages with ER.emit(...).

const ER = {
  ws: null,
  handlers: {},
  demo: new URLSearchParams(location.search).has("demo"),
  connected: false,
  onDemoSend: null,          // demo pages can react to what would have been sent
  on(type, fn) { (this.handlers[type] ||= []).push(fn); },
  emit(m) { (this.handlers[m.t] || []).forEach((fn) => { try { fn(m); } catch (e) { console.error(e); } }); },
  send(msg) {
    if (this.demo) { if (this.onDemoSend) this.onDemoSend(msg); return; }
    if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(msg));
  },
  connect() {
    if (this.demo) return;
    const ws = new WebSocket(`ws://${location.host}/ws`);
    this.ws = ws;
    ws.onopen = () => { this.connected = true; this.emit({ t: "_conn", on: true }); };
    ws.onmessage = (e) => {
      let m;
      try { m = JSON.parse(e.data); } catch { return; }
      this.emit(m);
    };
    ws.onclose = () => {
      if (this.connected) this.emit({ t: "_conn", on: false });
      this.connected = false;
      setTimeout(() => this.connect(), 1000);
    };
  },
};

// ---------------------------------------------------------------- small helpers
const cap = (s) => (s ? String(s).charAt(0).toUpperCase() + String(s).slice(1) : "");
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Direction from the patient's point of view (the camera sits beside their head).
function directionWords(pan) {
  const a = Math.abs(pan), side = pan > 0 ? "right" : "left";
  if (a < 20) return "in front";
  if (a < 65) return `front ${side}`;
  if (a < 120) return side;
  if (a < 160) return `behind, ${side}`;
  return "behind";
}

function timeAgo(ts) {
  if (!ts) return "";
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}

function clockTime(ts) {
  if (typeof ts === "string" && /^\d{1,2}:\d{2}/.test(ts)) return ts.slice(0, 5);
  const d = ts ? new Date(typeof ts === "number" ? (ts < 1e12 ? ts * 1000 : ts) : ts) : new Date();
  if (isNaN(d)) return String(ts || "");
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
}

// ---------------------------------------------------------------- icons (simple line icons, 24x24)
const ICON_PATHS = {
  back: '<path d="M15 5l-7 7 7 7"/>',
  next: '<path d="M9 5l7 7-7 7"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  up: '<path d="M12 19V5M6 11l6-6 6 6"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  speech: '<path d="M4 6.5A2.5 2.5 0 0 1 6.5 4h11A2.5 2.5 0 0 1 20 6.5v7a2.5 2.5 0 0 1-2.5 2.5H10l-4.5 4v-4h-1A.5.5 0 0 1 4 15.5z"/>',
  bell: '<path d="M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z"/><path d="M10 20.5h4"/>',
  cup: '<path d="M5 8h11v6a5 5 0 0 1-5 5h-1a5 5 0 0 1-5-5z"/><path d="M16 10h1.5a2.5 2.5 0 0 1 0 5H16"/><path d="M8.5 3.5c0 1 1 1.2 1 2.2M12 3.5c0 1 1 1.2 1 2.2"/>',
  bottle: '<path d="M10 3h4v3l1.5 2.5V19a2 2 0 0 1-2 2h-3a2 2 0 0 1-2-2V8.5L10 6z"/><path d="M8.5 12h7"/>',
  drink: '<path d="M6 7h12l-1.5 12.5a1.5 1.5 0 0 1-1.5 1.5H9a1.5 1.5 0 0 1-1.5-1.5z"/><path d="M14 7l2-4.5h2.5"/><path d="M6.6 12h10.8"/>',
  phone: '<rect x="7" y="2.5" width="10" height="19" rx="2.5"/><path d="M11 18.5h2"/>',
  glasses: '<circle cx="6.5" cy="14" r="3.5"/><circle cx="17.5" cy="14" r="3.5"/><path d="M10 14c1.2-1 2.8-1 4 0M3 14l1-6M21 14l-1-6"/>',
  tissues: '<path d="M4 11h16v8a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 19z"/><path d="M9 11c0-3 1-5.5 3-7 1.5 1.5 3 3.5 3 7"/>',
  food: '<path d="M3.5 12h17a8.5 8.5 0 0 1-17 0z"/><path d="M8 8c0-1.5 1-1.5 1-3M12 8c0-1.5 1-1.5 1-3M16 8c0-1.5 1-1.5 1-3"/>',
  book: '<path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H11v16H5.5A1.5 1.5 0 0 1 4 18.5z"/><path d="M20 5.5A1.5 1.5 0 0 0 18.5 4H13v16h5.5a1.5 1.5 0 0 0 1.5-1.5z"/>',
  remote: '<rect x="8" y="2.5" width="8" height="19" rx="3"/><circle cx="12" cy="7" r="1.5"/><path d="M10.5 12h3M10.5 15h3"/>',
  window: '<rect x="4" y="3.5" width="16" height="17" rx="1.5"/><path d="M12 3.5v17M4 12h16"/>',
  door: '<path d="M6 21V4.5A1.5 1.5 0 0 1 7.5 3h9A1.5 1.5 0 0 1 18 4.5V21"/><path d="M4 21h16"/><circle cx="14.5" cy="12.5" r=".8" fill="currentColor"/>',
  tv: '<rect x="3" y="5" width="18" height="12" rx="2"/><path d="M8 20.5h8M12 17v3.5"/>',
  light: '<path d="M9 17.5h6M10 20.5h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.4.3.5.7.5 1.1v.5h6V15c0-.4.2-.8.5-1.1A6 6 0 0 0 12 3z"/>',
  power: '<path d="M12 3v8"/><path d="M7 6.5a7 7 0 1 0 10 0"/>',
  hand: '<path d="M8 13V6.5a1.5 1.5 0 0 1 3 0V12M11 11V4.5a1.5 1.5 0 0 1 3 0V11M14 11V6a1.5 1.5 0 0 1 3 0v8a7 7 0 0 1-7 7h-.5a6 6 0 0 1-4.7-2.3L3 16.3a1.5 1.5 0 0 1 2.3-2L8 16"/>',
  thing: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>',
  heart: '<path d="M12 20s-7.5-4.5-7.5-10A4.3 4.3 0 0 1 12 7.3 4.3 4.3 0 0 1 19.5 10c0 5.5-7.5 10-7.5 10z"/>',
  grid: '<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>',
  more: '<circle cx="6" cy="12" r="1.3" fill="currentColor"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/><circle cx="18" cy="12" r="1.3" fill="currentColor"/>',
  camera: '<path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2l1.5-2.5h6L16.5 7h2A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z"/><circle cx="12" cy="13" r="3.5"/>',
  video: '<rect x="3" y="6.5" width="13" height="11" rx="2"/><path d="M16 10.5l5-3v9l-5-3"/>',
  face: '<circle cx="12" cy="12" r="8.5"/><path d="M9 10v.5M15 10v.5M9 15c1.7 1.4 4.3 1.4 6 0"/>',
  eyeClosed: '<path d="M3 10c2.5 3.5 5.5 5 9 5s6.5-1.5 9-5"/><path d="M6.5 13.8L5 16M12 15v2.7M17.5 13.8L19 16"/>',
  brain: '<path d="M9 4.5a3 3 0 0 0-3 3 3 3 0 0 0-1.5 5.5A3 3 0 0 0 9 19.5V4.5zM15 4.5a3 3 0 0 1 3 3 3 3 0 0 1 1.5 5.5 3 3 0 0 1-4.5 6.5V4.5z"/>',
  scan: '<path d="M20 12a8 8 0 1 1-2.3-5.6"/><path d="M20 4v4h-4"/>',
  pin: '<path d="M12 21s6.5-6 6.5-11a6.5 6.5 0 0 0-13 0C5.5 15 12 21 12 21z"/><circle cx="12" cy="10" r="2.3"/>',
  trash: '<path d="M5 7h14M10 7V5h4v2M7 7l1 13h8l1-13"/>',
  refresh: '<path d="M4 12a8 8 0 0 1 13.7-5.6L20 8.5M20 4v4.5h-4.5M20 12a8 8 0 0 1-13.7 5.6L4 15.5M4 20v-4.5h4.5"/>',
  sparkle: '<path d="M12 3.5l1.8 5.2 5.2 1.8-5.2 1.8L12 17.5l-1.8-5.2L5 10.5l5.2-1.8z"/>',
  list: '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.5" cy="6" r=".9" fill="currentColor"/><circle cx="4.5" cy="12" r=".9" fill="currentColor"/><circle cx="4.5" cy="18" r=".9" fill="currentColor"/>',
  play: '<path d="M7 5v14l12-7z"/>',
  external: '<path d="M14 4h6v6M20 4l-9 9M18 14v4.5a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 4 18.5v-11A1.5 1.5 0 0 1 5.5 6H10"/>',
  photo: '<rect x="3.5" y="5" width="17" height="14" rx="2"/><circle cx="9" cy="10" r="1.7"/><path d="M20.5 16l-5-5-8.5 8"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4.5M12 17.3v.2"/>',
  moon: '<path d="M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10z"/>',
  pulse: '<path d="M3 12h4l2.5-6 4.5 12 2.5-6H21"/>',
  smile: '<circle cx="12" cy="12" r="8.5"/><path d="M8.5 14c1.9 2 5.1 2 7 0"/><path d="M9 9.8v.4M15 9.8v.4"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
};
function icon(name, cls = "") {
  return `<svg class="ic ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"
    stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name] || ICON_PATHS.thing}</svg>`;
}

// A sensible icon for an object name / class.
function objectIcon(name = "", cls = "") {
  const s = `${name} ${cls}`.toLowerCase();
  const map = [["bottle", "bottle"], ["cup", "cup"], ["mug", "cup"], ["glass", "drink"], ["phone", "phone"],
    ["glasses", "glasses"], ["spectacle", "glasses"], ["tissue", "tissues"], ["food", "food"], ["bowl", "food"],
    ["book", "book"], ["remote", "remote"], ["window", "window"], ["curtain", "window"], ["door", "door"],
    ["tv", "tv"], ["television", "tv"], ["light", "light"], ["lamp", "light"], ["bear", "heart"], ["doll", "heart"]];
  for (const [k, ic] of map) if (s.includes(k)) return ic;
  return "thing";
}
// ...and for an action label ("Help me drink", "Bring it to me", ...)
function actionIcon(label = "", item = "") {
  const s = label.toLowerCase();
  if (/drink|thirst/.test(s)) return "drink";
  if (/hungry|eat/.test(s)) return "food";
  if (/call/.test(s)) return "phone";
  if (/read/.test(s)) return "book";
  if (/tissue/.test(s)) return "tissues";
  if (/put them on/.test(s)) return "glasses";
  if (/light/.test(s)) return "light";
  if (/turn (it )?(on|off)|tv/.test(s)) return "power";
  if (/curtain|open|close/.test(s)) return objectIcon(item);
  if (/bring|take/.test(s)) return "hand";
  return objectIcon(item);
}
function phraseIcon(p = "") {
  const s = p.toLowerCase();
  if (/^yes\b/.test(s)) return "check";
  if (/^no\b/.test(s)) return "x";
  if (/thank|love/.test(s)) return "heart";
  if (/pain|uncomfortable/.test(s)) return "pulse";
  return "speech";
}

// ---------------------------------------------------------------- toast
let toastTimer = null;
function toast(text, kind = "info") {
  const el = document.getElementById("toast");
  if (!el) return;
  const ic = kind === "error" ? "alert" : kind === "ok" ? "check" : "list";
  el.innerHTML = `${kind === "info" ? "" : icon(ic)}<span>${esc(text)}</span>`;
  el.className = `toast show ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = `toast ${kind}`), 3800);
}
ER.on("toast", (m) => toast(m.text, m.kind));

// ---------------------------------------------------------------- status lights (Pi / video / face / model)
// Uses status.health when the backend sends it, otherwise falls back to the older fields.
// level: ok | warn | bad | idle
const HEALTH = {
  pi: { state: "idle", msg: "Connecting…" },
  video: { state: "idle", msg: "Connecting…" },
  face: { state: "idle", msg: "Waiting for the face camera…" },
  model: { state: "idle", msg: "Loading…" },
};
function healthLevel(state) {
  if (["ok"].includes(state)) return "ok";
  if (["reconnecting", "slow", "loading", "lost", "poor", "idle", undefined, null, ""].includes(state)) return state === "idle" || !state ? "idle" : "warn";
  return "bad";      // down, stalled, missing, ...
}
const HEALTH_DEFAULT_MSG = {
  pi: { ok: "Gimbal connected", reconnecting: "Reconnecting to the gimbal…", down: "Gimbal not connected" },
  video: { ok: "Video is live", slow: "Video is slow", stalled: "Video has stalled", down: "No video" },
  face: { ok: "Face found", lost: "Can't see the face", poor: "Face hard to see" },
  model: { ok: "Recognition ready", loading: "Recognition loading…", missing: "Recognition model missing" },
};
function updateHealth(src) {
  // src: {pi?, video?, face?, model?} with {state, msg, ...}
  for (const k of Object.keys(HEALTH)) {
    const v = src && src[k];
    if (!v) continue;
    const state = v.state || "idle";
    let msg = v.msg || (HEALTH_DEFAULT_MSG[k] || {})[state] || cap(state);
    if (k === "video" && state === "ok" && typeof v.fps === "number" && !v.msg) msg = `Video is live · ${Math.round(v.fps)} fps`;
    HEALTH[k] = { ...v, state, msg };
  }
  ER.emit({ t: "_health", health: HEALTH });
}
let _hasHealth = false;
ER.on("status", (m) => {
  if (m.health) { _hasHealth = true; updateHealth(m.health); return; }
  if (_hasHealth) return;
  updateHealth({
    pi: { state: m.pi ? "ok" : "down" },
    video: { state: m.live ? "ok" : (m.pi ? "stalled" : "down") },
  });
});
ER.on("room", (m) => {
  if (_hasHealth) return;
  updateHealth({ model: { state: m.detector ? "ok" : "loading", msg: m.detector ? "Recognition ready" : "Recognition loading…" } });
});
let _faceSeen = 0;
ER.on("face", (f) => {
  if (_hasHealth) return;
  if (f.present) _faceSeen = Date.now();
  const q = f.quality && f.quality !== "ok" ? "poor" : null;
  const state = f.present ? (q || "ok") : "lost";
  updateHealth({ face: { state, msg: f.quality_msg || undefined } });
});
ER.on("_conn", (m) => {
  if (!m.on) updateHealth({ pi: { state: "down", msg: "Lost connection to the Mac" }, video: { state: "down", msg: "Lost connection to the Mac" } });
});

// Render lights into a container. labels: {pi:"Camera", ...}; withMsg shows the short message.
function renderLights(el, labels, withMsg = false) {
  if (!el) return;
  el.innerHTML = Object.entries(labels).map(([k, label]) => {
    const h = HEALTH[k] || {};
    const lvl = healthLevel(h.state);
    return `<div class="light ${lvl}" title="${esc(h.msg || "")}"><i></i><span class="l-name">${esc(label)}</span>${
      withMsg ? `<span class="l-msg">${esc(h.msg || "")}</span>` : ""}</div>`;
  }).join("");
}

// ---------------------------------------------------------------- live boxes
// The mapping from camera-frame pixels to on-screen pixels for an <img> drawn with object-fit.
function frameMap(img, fw, fh, fit) {
  const W = img.clientWidth, H = img.clientHeight;
  const s = fit === "cover" ? Math.max(W / fw, H / fh) : Math.min(W / fw, H / fh);
  return { s, ox: (W - fw * s) / 2, oy: (H - fh * s) / 2, W, H };
}

// Draw live YOLO / CLIP boxes over a camera <img>. fit = "cover" or "contain".
// opts: a focus name (string, older callers) or {focus, only, plain}
//   only: draw only the box with this name; plain: no numbers / ticks (patient screen)
function drawBoxes(layer, img, m, fit, opts) {
  if (!layer || !img || !m || !m.frame_w) return;
  if (!img.naturalWidth && !img.complete) { layer.innerHTML = ""; return; }
  const o = typeof opts === "string" ? { focus: opts } : (opts || {});
  const { s, ox, oy } = frameMap(img, m.frame_w, m.frame_h, fit);
  const items = (m.items || []).filter((it) => !o.only || it.name === o.only);
  layer.innerHTML = items.map((it) => {
    const [x1, y1, x2, y2] = it.box;
    const personal = it.personal || it.source === "personal";
    const top = oy + y1 * s;
    const cls = ["box", personal ? "personal" : "", top < 30 ? "inside" : "", it.clip ? "confirmed" : "", it.stable === false ? "unstable" : "",
      o.focus && it.name === o.focus ? "focus" : ""].join(" ");
    const tag = o.plain ? cap(it.name)
      : personal ? `${esc(it.name)} · ${Math.round((it.sim || it.conf || 0) * 100)}%`
      : `${esc(it.name)}${it.clip ? " ✓" : ""}`;
    return `<div class="${cls}" style="left:${ox + x1 * s}px;top:${top}px;width:${(x2 - x1) * s}px;height:${(y2 - y1) * s}px">
      <span>${tag}</span></div>`;
  }).join("");
}
