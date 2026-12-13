"""The whole live recognition pipeline in one place: YOLO -> per-class thresholds -> action-class filter ->
CLIP verify -> personal items (CLIP on region proposals) -> temporal smoothing with stable track IDs.

    rec = Recognizer(CFG, detector, verifier=verifier, personal=personal, discovery=discovery, actions=ACTIONS)
    out = rec.process(img_bgr)          # live frames: only stable, smoothed items, with track_id
    items = rec.detect_once(img_bgr)    # scan photos: same item format, no smoothing, track_id None
    rec.reset()                         # after a big gimbal move: tracks restart

Item format:
    {"track_id", "name", "cls", "source": "yolo"|"personal", "personal": bool, "conf", "box": [x1, y1, x2, y2],
     "center_dist", "clip", "clip_p", "sim", "stable": True, "hits", "age_s", "held"}
    held = True while it's only being kept on screen after it disappeared (up to recognition.hold_s).

Config (all optional, defaults in DEFAULTS below):
    detector.conf_threshold, detector.class_conf {cls or friendly name: thr}, detector.live_imgsz, detector.imgsz
    friendly_names, allow_classes / ignore_classes (only used when recognition.only_action_classes is false)
    personal.threshold, personal.live_min_sim, personal.live_margin
    recognition.*
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np

DEFAULTS = {
    "smooth_hits": 4,              # shown once matched in this many...
    "smooth_window": 6,            # ...of the last N processed frames
    "hold_s": 0.6,                 # keep showing a stable item this long after it disappears
    "box_alpha": 0.5,              # box smoothing: weight of the newest box (1 = no smoothing)
    "match_iou": 0.3,              # same name + IoU >= this = same object
    "match_center": 0.5,           # ...or centres closer than this x the box diagonal (fast small objects)
    "only_action_classes": True,   # show only names that actions.yaml by_name uses (+ personal items)
    "personal_interval_s": 1.0,    # personal-item search at most this often (live)
    "proposal_conf": 0.10,         # YOLO boxes (any class) at least this confident are personal-item proposals
    "proposal_pad": 0.10,          # pad proposals by this x the longer side
    "discovery_interval_s": 1.0,   # YOLOE proposals at most this often (cached in between)
    "personal_patch_fallback": True,  # old fixed-patch search when no proposal qualifies...
    "personal_patch_interval_s": 3.0,  # ...at most this often live (~100 CLIP crops, 300-500 ms)
    "verify_pad": 0.08,            # crop padding for the CLIP double-check
    "verify_cache_s": 0.5,         # live: reuse a CLIP verdict this long for the same name at the same spot
    "refine_rounds": 4,            # patch fallback: hill-climb the winning patch this many rounds...
    "refine_tol": 0.02,            # ...shrinks may cost up to a quarter of this in similarity
    "proposal_list_conf": 0.15,    # Recognizer.proposals(): YOLO boxes (any class) at least this confident
}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def center_dist(box, w, h):
    x1, y1, x2, y2 = box
    return round(math.hypot((x1 + x2) / 2 - w / 2, (y1 + y2) / 2 - h / 2) / (math.hypot(w, h) / 2), 3)


def pad_box(box, pad, w, h):
    x1, y1, x2, y2 = box
    p = int(pad * max(x2 - x1, y2 - y1))
    return [max(0, x1 - p), max(0, y1 - p), min(w, x2 + p), min(h, y2 + p)]


class _Track:
    __slots__ = ("id", "name", "box", "det", "hist", "first", "last", "confirmed", "conf")

    def __init__(self, tid, det, now, window):
        self.id, self.name = tid, det["name"]
        self.box = [float(v) for v in det["box"]]
        self.det, self.conf = det, float(det["conf"])
        self.hist = deque([True], maxlen=window)
        self.first = self.last = now
        self.confirmed = False

    def update(self, det, now, alpha):
        self.box = [alpha * float(n) + (1 - alpha) * o for n, o in zip(det["box"], self.box)]
        self.conf = alpha * float(det["conf"]) + (1 - alpha) * self.conf
        self.det, self.last = det, now
        self.hist.append(True)


class Recognizer:
    def __init__(self, cfg: dict, detector, verifier=None, personal=None, discovery=None,
                 actions: dict | None = None):
        self.cfg = cfg or {}
        self.det, self.verifier, self.personal, self.discovery = detector, verifier, personal, discovery
        self.actions = actions or {}
        self.lock = threading.RLock()
        self._next_id = 0                     # track IDs keep increasing across reset()
        self.reload_config()
        self.reset()
        self._disc_failed = False
        self._det_version = getattr(detector, "version", None)

    # ------------------------------------------------------------------ config
    def reload_config(self, cfg: dict | None = None, actions: dict | None = None):
        """Re-read thresholds/filters (e.g. after config.yaml or actions.yaml changed)."""
        if cfg is not None:
            self.cfg = cfg
        if actions is not None:
            self.actions = actions
        c = self.cfg
        d = c.get("detector") or {}
        r = {**DEFAULTS, **(c.get("recognition") or {})}
        self.r = r
        self.default_conf = float(d.get("conf_threshold", c.get("conf_threshold", 0.45)))
        self.class_conf = {str(k): float(v) for k, v in (d.get("class_conf") or {}).items()}
        self.live_imgsz = d.get("live_imgsz") or d.get("imgsz")
        self.scan_imgsz = d.get("imgsz")
        self.friendly_map = dict(c.get("friendly_names") or {})
        self.allow = set(c.get("allow_classes") or [])
        self.ignore = set(c.get("ignore_classes") or [])
        self.action_names = set((self.actions.get("by_name") or {}).keys())
        p = c.get("personal") or {}
        self.p_min_sim = float(p.get("live_min_sim", 0.80))
        self.p_margin = float(p.get("live_margin", 0.08))
        self.hits_needed = int(r["smooth_hits"])
        self.window = max(int(r["smooth_window"]), self.hits_needed)

    def friendly(self, cls):
        return self.friendly_map.get(cls, str(cls).replace("_", " "))

    def threshold_for(self, cls, name):
        if cls in self.class_conf:
            return self.class_conf[cls]
        if name in self.class_conf:
            return self.class_conf[name]
        return self.default_conf

    def wanted(self, cls, name):
        if self.r["only_action_classes"]:
            return name in self.action_names
        return cls not in self.ignore and (not self.allow or cls in self.allow)

    def _run_conf(self, personal_due):
        lo = min([self.default_conf] + list(self.class_conf.values()))
        if personal_due:
            lo = min(lo, float(self.r["proposal_conf"]))
        return max(0.01, lo)

    def _has_personal(self):
        try:
            return bool(self.personal is not None and self.personal.list())
        except Exception:
            return False

    # ------------------------------------------------------------------ state
    def reset(self):
        """Forget all tracks and the cached personal/discovery results (call after the gimbal moved a lot)."""
        with self.lock:
            self.tracks: list[_Track] = []
            self._pers_t = self._patch_t = float("-inf")
            self._vcache: list[dict] = []
            self._pers_found: list[dict] = []
            self._pers_ms, self._pers_method = 0, None
            self._disc_t, self._disc_boxes = float("-inf"), []

    # ------------------------------------------------------------------ stages
    def _yolo(self, img, imgsz, conf):
        out = self.det.detect(img, imgsz, conf=conf, filter=False)
        return out["items"]

    def _classify(self, raw):
        """Per-class threshold + friendly name + action filter."""
        keep = []
        for it in raw:
            name = self.friendly(it["cls"])
            if it["conf"] < self.threshold_for(it["cls"], name) or not self.wanted(it["cls"], name):
                continue
            keep.append({**it, "name": name, "source": "yolo", "personal": False,
                         "clip": None, "clip_p": None, "sim": None})
        return keep

    def _verify(self, img, items, dropped, now=None):
        """CLIP double-check. Live (now given): a verdict is reused for up to verify_cache_s for a box of the same
        name at the same spot (IoU >= 0.5), so a steady object costs no CLIP time every frame."""
        if self.verifier is None or not items:
            return items
        h, w = img.shape[:2]
        ttl = float(self.r["verify_cache_s"])
        verdicts = [None] * len(items)
        if now is not None and ttl > 0:
            self._vcache = [c for c in self._vcache if now - c["t"] <= ttl]
            for i, it in enumerate(items):
                hit = [c for c in self._vcache if c["name"] == it["name"] and iou(c["box"], it["box"]) >= 0.5]
                if hit:
                    verdicts[i] = max(hit, key=lambda c: iou(c["box"], it["box"]))["v"]
        todo = [i for i, v in enumerate(verdicts) if v is None]
        if todo:
            crops = []
            for i in todo:
                x1, y1, x2, y2 = pad_box(items[i]["box"], self.r["verify_pad"], w, h)
                crops.append(img[y1:y2, x1:x2])
            try:
                checks = self.verifier.check(crops, [items[i]["name"] for i in todo])
            except Exception as e:  # noqa: BLE001
                print("[verify] skipped:", e)
                return items
            for i, v in zip(todo, checks):
                verdicts[i] = tuple(v)
                if now is not None and ttl > 0:
                    self._vcache.append({"name": items[i]["name"], "box": list(items[i]["box"]), "t": now,
                                         "v": tuple(v)})
        kept = []
        for it, (keep, best, prob) in zip(items, verdicts):
            it["clip"], it["clip_p"] = best, prob
            if keep:
                kept.append(it)
            else:
                dropped.append({"name": it["name"], "clip": best})
        return kept

    def _discovery_dets(self, img, now, cached):
        """YOLOE detections [{"name","conf","box"}], run at most once per discovery_interval_s when cached."""
        if self.discovery is None or self._disc_failed:
            return []
        if cached and now - self._disc_t < float(self.r["discovery_interval_s"]):
            return self._disc_boxes
        try:
            self._disc_boxes = list(self.discovery.detect(img))
        except Exception as e:  # noqa: BLE001
            print("[recognition] discovery proposals off:", e)
            self._disc_failed, self._disc_boxes = True, []
        self._disc_t = now
        return self._disc_boxes

    def proposals(self, img_bgr, conf: float | None = None) -> list[dict]:
        """Object-shaped regions for the caregiver's photo UI: YOLO boxes of any class (conf >= 0.15) plus cached
        YOLOE boxes, de-duplicated by IoU, biggest*most-confident first.
        -> [{"box": [x1,y1,x2,y2], "label": str, "source": "yolo"|"yoloe", "conf": float}]"""
        conf = float(self.r["proposal_list_conf"]) if conf is None else float(conf)
        with self.lock:
            h, w = img_bgr.shape[:2]
            raw = self._yolo(img_bgr, self.live_imgsz, conf)
            cands = [{"box": [int(v) for v in it["box"]], "label": it["cls"], "source": "yolo",
                      "conf": round(float(it["conf"]), 3)} for it in raw if it["conf"] >= conf]
            cands += [{"box": [int(v) for v in d["box"]], "label": d["name"], "source": "yoloe",
                       "conf": round(float(d["conf"]), 3)}
                      for d in self._discovery_dets(img_bgr, time.time(), True) if d["conf"] >= conf]
        def score(c):
            b = c["box"]
            return max(0, b[2] - b[0]) * max(0, b[3] - b[1]) / float(w * h) * c["conf"]
        out = []
        for c in sorted(cands, key=lambda c: -c["conf"]):        # dedupe: keep the more confident one
            b = c["box"]
            if b[2] - b[0] < 12 or b[3] - b[1] < 12 or any(iou(b, o["box"]) > 0.7 for o in out):
                continue
            out.append(c)
        out.sort(key=lambda c: -score(c))
        return out

    def find_personal(self, img, raw, now=None, cached_discovery=True, live=False):
        """Personal items on region proposals (YOLO boxes of any class + YOLOE boxes), falling back to fixed
        patches when no proposal qualifies. Returns (items, method)."""
        if not self._has_personal():
            return [], None
        now = time.time() if now is None else now
        h, w = img.shape[:2]
        pmin = float(self.r["proposal_conf"])
        props = [list(it["box"]) for it in raw if it["conf"] >= pmin]
        props += [list(d["box"]) for d in self._discovery_dets(img, now, cached_discovery)]
        uniq = []
        for b in props:
            b = [max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))]
            if b[2] - b[0] < 12 or b[3] - b[1] < 12:
                continue
            if b[2] - b[0] > 0.95 * w and b[3] - b[1] > 0.95 * h:
                continue                                   # the whole frame is not a proposal
            if any(iou(b, u) > 0.85 for u in uniq):
                continue
            uniq.append(b)
        found = []
        if uniq:
            padded = [pad_box(b, self.r["proposal_pad"], w, h) for b in uniq]
            bg = self._background_patches(w, h)
            res = self.personal.find_any([img[y1:y2, x1:x2] for x1, y1, x2, y2 in padded + bg])
            sims = np.array([r[1] for r in res], np.float32)
            med = float(np.median(sims)) if len(sims) else 0.0
            n = len(uniq)
            for name in {r[2] for r in res[:n] if r[2]}:
                idx = [i for i in range(n) if res[i][2] == name]
                top = max(idx, key=lambda i: sims[i])
                best = float(sims[top])
                ok = best >= self.personal.threshold or (best >= self.p_min_sim and best - med >= self.p_margin)
                if ok:
                    found.append(self._personal_item(name, best, best - med, uniq[top], w, h))
        if found:
            return self._nms_personal(found), "proposals"
        if self.r["personal_patch_fallback"] and (not live or now - self._patch_t >= float(
                self.r["personal_patch_interval_s"])):
            if live:
                self._patch_t = now
            return self._patch_search(img, uniq), "patches"
        return [], "proposals"

    @staticmethod
    def _background_patches(w, h):
        s = int(0.5 * min(w, h))
        out = []
        for fy in (0.0, 0.5, 1.0):
            for fx in (0.0, 0.5, 1.0):
                x, y = int(fx * (w - s)), int(fy * (h - s))
                out.append([x, y, x + s, y + s])
        return out

    @staticmethod
    def _personal_item(name, sim, margin, box, w, h):
        return {"cls": "personal", "name": name, "source": "personal", "personal": True,
                "conf": round(float(sim), 3), "sim": round(float(sim), 2), "margin": round(float(margin), 2),
                "clip": None, "clip_p": None, "box": [int(v) for v in box], "center_dist": center_dist(box, w, h)}

    @staticmethod
    def _nms_personal(found):
        found = sorted(found, key=lambda d: -d["sim"])
        out = []
        for f in found:                           # two items on the same box: the more similar one wins
            if not any(iou(f["box"], o["box"]) > 0.5 for o in out):
                out.append(f)
        return out

    def _patch_search(self, img, proposals=()):
        """Fallback (the old server.find_personal) when no proposal matched: square and wide patches at several
        sizes; an item is found when its best patch is clearly more similar to the item's photos than the rest of
        the picture. The winning patch is then shrunk with smaller sub-patches around it, and snapped to a
        YOLO/YOLOE proposal box if one covers the same spot (one object = one tight box)."""
        h, w = img.shape[:2]
        wins = []
        for fw, fh in ((0.7, 0.7), (0.45, 0.45), (0.8, 0.45), (0.6, 0.33), (0.45, 0.25)):
            ww, hh = int(h * fw), int(h * fh)
            for y in range(0, max(1, h - hh + 1), max(1, hh // 2)):
                for x in range(0, max(1, w - ww + 1), max(1, ww // 2)):
                    wins.append((x, y, x + ww, y + hh))
        res = self.personal.find_any([img[y1:y2, x1:x2] for x1, y1, x2, y2 in wins])
        sims = np.array([r[1] for r in res])
        med = float(np.median(sims)) if len(sims) else 0.0
        found = []
        for name in {r[2] for r in res if r[2]}:
            idx = [i for i, r in enumerate(res) if r[2] == name]
            top = max(idx, key=lambda i: sims[i])
            best = float(sims[top])
            if best < self.p_min_sim or best - med < self.p_margin:
                continue
            bx = self._refine(img, list(wins[top]), name, best)
            snap = [p for p in proposals if iou(p, bx) > 0.4]
            if snap:
                bx = max(snap, key=lambda p: iou(p, bx))
            found.append(self._personal_item(name, best, best - med, bx, w, h))
        return self._nms_personal(found)

    def _refine(self, img, box, name, sim):
        """Tighten a patch box by hill-climbing on CLIP similarity: each round tries moving every side in or out by
        15% and a centred 80% shrink, and keeps the best candidate. Shrinks are taken while the similarity stays
        within refine_tol (so the box hugs the object); other moves must improve it."""
        h, w = img.shape[:2]
        tol = float(self.r["refine_tol"])
        floor = sim - tol                       # never drift further than this below the starting similarity
        for _ in range(int(self.r["refine_rounds"])):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            dx, dy = max(4, int(0.15 * bw)), max(4, int(0.15 * bh))
            cands = []
            for nb, shrink in (([x1 + dx, y1, x2, y2], True), ([x1, y1, x2 - dx, y2], True),
                               ([x1, y1 + dy, x2, y2], True), ([x1, y1, x2, y2 - dy], True),
                               ([x1 + bw // 10, y1 + bh // 10, x2 - bw // 10, y2 - bh // 10], True),
                               ([x1 - dx, y1, x2, y2], False), ([x1, y1, x2 + dx, y2], False),
                               ([x1, y1 - dy, x2, y2], False), ([x1, y1, x2, y2 + dy], False)):
                nb = [max(0, nb[0]), max(0, nb[1]), min(w, nb[2]), min(h, nb[3])]
                if nb[2] - nb[0] >= 32 and nb[3] - nb[1] >= 32 and nb != box:
                    cands.append((nb, shrink))
            if not cands:
                break
            res = self.personal.find_any([img[b[1]:b[3], b[0]:b[2]] for b, _ in cands])
            best_box, best_sim = None, -1.0
            for (nb, shrink), r in zip(cands, res):
                if r[2] != name:
                    continue
                ok = r[1] > sim + 0.005 or (shrink and r[1] >= max(sim - tol / 4, floor))
                if ok and r[1] > best_sim:
                    best_box, best_sim = nb, r[1]
            if best_box is None:
                break
            box, sim = best_box, best_sim
        return box

    def _follow_personal(self, raw, w, h):
        """Between personal searches: move each cached personal box onto the current YOLO box (any class) at the
        same spot, so the label follows the object without re-running CLIP."""
        out = []
        pmin = float(self.r["proposal_conf"])
        for p in self._pers_found:
            p = dict(p)
            cands = [it["box"] for it in raw if it["conf"] >= pmin and iou(it["box"], p["box"]) > 0.5]
            if cands:
                p["box"] = [int(v) for v in max(cands, key=lambda b: iou(b, p["box"]))]
                p["center_dist"] = center_dist(p["box"], w, h)
            out.append(p)
        self._pers_found = [dict(p) for p in out]
        return out

    @staticmethod
    def _merge_personal(items, pers):
        """A personal item replaces generic YOLO boxes on the same spot."""
        if not pers:
            return items
        return [it for it in items if not any(iou(it["box"], p["box"]) > 0.3 for p in pers)] + pers

    # ------------------------------------------------------------------ tracking
    def _track(self, dets, now, w, h):
        a = float(self.r["box_alpha"])
        min_iou, max_cd = float(self.r["match_iou"]), float(self.r["match_center"])
        pairs = []
        for ti, t in enumerate(self.tracks):
            diag = math.hypot(t.box[2] - t.box[0], t.box[3] - t.box[1]) or 1.0
            tc = ((t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2)
            for di, d in enumerate(dets):
                if d["name"] != t.name:
                    continue
                o = iou(t.box, d["box"])
                b = d["box"]
                cd = math.hypot((b[0] + b[2]) / 2 - tc[0], (b[1] + b[3]) / 2 - tc[1]) / diag
                if o >= min_iou or cd <= max_cd:
                    pairs.append((o - cd, ti, di))      # best overlap first, centre distance breaks ties
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(dets[di], now, a)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.hist.append(False)
        for di, d in enumerate(dets):
            if di not in used_d:
                self._next_id += 1
                self.tracks.append(_Track(self._next_id, d, now, self.window))
        hold = float(self.r["hold_s"])
        alive, shown = [], []
        for t in self.tracks:
            hits = sum(t.hist)
            if hits >= self.hits_needed:
                t.confirmed = True
            seen_now = bool(t.hist[-1])
            if t.confirmed:
                if not seen_now and now - t.last > hold:
                    continue                            # gone for longer than the hold time
            elif hits == 0:
                continue                                # never confirmed and no longer seen
            alive.append(t)
            if t.confirmed:
                box = [int(round(v)) for v in t.box]
                d = t.det
                shown.append({"track_id": t.id, "name": t.name, "cls": d["cls"], "source": d["source"],
                              "personal": d["source"] == "personal", "conf": round(t.conf, 3), "box": box,
                              "center_dist": center_dist(box, w, h), "clip": d.get("clip"),
                              "clip_p": d.get("clip_p"), "sim": d.get("sim"), "stable": True, "hits": hits,
                              "age_s": round(now - t.first, 2), "held": not seen_now})
        self.tracks = alive
        shown.sort(key=lambda d: d["center_dist"])
        return shown

    # ------------------------------------------------------------------ public
    def process(self, img_bgr, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        with self.lock:
            v = getattr(self.det, "version", None)
            if v != self._det_version:                 # new weights hot-swapped: class names may differ
                self._det_version = v
                self.tracks = []
            h, w = img_bgr.shape[:2]
            has_pers = self._has_personal()
            personal_due = has_pers and now - self._pers_t >= float(self.r["personal_interval_s"])
            t0 = time.perf_counter()
            raw = self._yolo(img_bgr, self.live_imgsz, self._run_conf(has_pers))
            t1 = time.perf_counter()
            items = self._classify(raw)
            dropped = []
            items = self._verify(img_bgr, items, dropped, now)
            t2 = time.perf_counter()
            if personal_due:
                self._pers_t = now
                try:
                    self._pers_found, self._pers_method = self.find_personal(img_bgr, raw, now, live=True)
                except Exception as e:  # noqa: BLE001
                    print("[personal] search failed:", e)
                    self._pers_found, self._pers_method = [], None
                self._pers_ms = round((time.perf_counter() - t2) * 1000)
            elif not has_pers:
                self._pers_found, self._pers_method, self._pers_ms = [], None, 0
            pers = self._follow_personal(raw, w, h) if not personal_due else [dict(p) for p in self._pers_found]
            dets = self._merge_personal(items, pers)
            if pers:   # one object = one box: a generic track on a personal item's spot ends now
                self.tracks = [t for t in self.tracks if t.det["source"] == "personal"
                               or not any(iou(t.box, p["box"]) > 0.3 for p in pers)]
            shown = self._track(dets, now, w, h)
            pipe = {"model": getattr(self.det, "weights", None), "yolo_ms": round((t1 - t0) * 1000),
                    "yolo_boxes": len(raw), "clip_on": self.verifier is not None,
                    "clip_ms": round((t2 - t1) * 1000), "kept": len(items), "dropped": dropped,
                    "personal": [{"name": p["name"], "sim": p["sim"]} for p in pers],
                    "personal_items": len(self.personal.list()) if has_pers else 0,
                    "personal_ms": self._pers_ms, "personal_method": self._pers_method,
                    "personal_ran": personal_due, "tracks": len(self.tracks),
                    "total_ms": round((time.perf_counter() - t0) * 1000)}
            return {"frame_w": w, "frame_h": h, "items": shown, "pipe": pipe}

    def detect_once(self, img_bgr) -> list[dict]:
        """One photo, no smoothing (scan photos). Same item format; track_id None, hits 1, age_s 0."""
        with self.lock:
            h, w = img_bgr.shape[:2]
            has_pers = self._has_personal()
            raw = self._yolo(img_bgr, self.scan_imgsz, self._run_conf(has_pers))
            items = self._verify(img_bgr, self._classify(raw), [])
            pers = []
            if has_pers:
                try:
                    pers, _ = self.find_personal(img_bgr, raw, cached_discovery=False)
                except Exception as e:  # noqa: BLE001
                    print("[personal] scan search failed:", e)
            out = []
            for it in self._merge_personal(items, pers):
                out.append({"track_id": None, "name": it["name"], "cls": it["cls"], "source": it["source"],
                            "personal": it["source"] == "personal", "conf": it["conf"], "box": list(it["box"]),
                            "center_dist": center_dist(it["box"], w, h), "clip": it.get("clip"),
                            "clip_p": it.get("clip_p"), "sim": it.get("sim"), "stable": True, "hits": 1,
                            "age_s": 0.0, "held": False})
            out.sort(key=lambda d: d["center_dist"])
            return out
