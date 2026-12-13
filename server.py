#!/usr/bin/env python3
"""EyeReach backend (Mac). Serves the screens as web pages and talks to the Pi.

    .venv/bin/python server.py            # then open http://localhost:8420/setup

Pages:   /        patient screen (face gestures only)      /setup   caregiver setup (mouse/touch)
Data:    /room.jpg  room picture      /live.mjpg  what the gimbal camera sees now      /ws  live state
"""
import asyncio
import json
import math
import os
import subprocess
import time

import csv
from datetime import datetime

import cv2
import numpy as np
import yaml
from aiohttp import WSMsgType, web

from pilink import MjpegRelay, PiClient
from room import Room, angdiff


def directionWords(pan):
    a, side = abs(pan), ("right" if pan > 0 else "left")
    return "in front" if a < 20 else f"front {side}" if a < 65 else side if a < 120 else f"behind, {side}" if a < 160 else "behind"


def Detector_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
PI_HOST = CFG["pi_host"]


def load_yaml(name):
    raw = yaml.safe_load(open(os.path.join(HERE, name)))
    # YAML 1.1 reads bare yes/no keys as booleans
    return {({True: "yes", False: "no"}.get(k, k) if isinstance(k, bool) else k): v for k, v in raw.items()}


PATIENT = load_yaml("patient.yaml")
ACTIONS = load_yaml("actions.yaml")


class EyeReach:
    def __init__(self):
        self.pi = PiClient(f"ws://{PI_HOST}:{CFG['ws_port']}")
        self.live = MjpegRelay(f"http://{PI_HOST}:{CFG['stream_port']}/stream")
        self.room = Room(HERE, CFG.get("room", {}).get("px_per_deg", 10),
                         tuple(CFG.get("room", {}).get("tilt_range", [-45, 20])))
        self.clients = set()
        self.pose = {"pan": 0.0, "tilt": 0.0}
        self.scan = {"running": False, "done": 0, "total": 0, "started": 0.0, "last": 0.0}
        self.toast = None
        self.say_proc = None
        self.alarm_task = None
        self.events = asyncio.Queue()
        self.face = None
        self.room_dirty_t = 0.0
        self.det = None                      # main YOLO detector (on this Mac)
        self.personal = None                 # personal items (CLIP), optional
        self.verifier = None                 # CLIP second opinion on YOLO boxes, optional
        self.rec = None                      # recognition.Recognizer: the whole live pipeline
        self._last_rec_pose = None
        self.lock_names, self.lock_seen, self.lock_last, self.lock_cmd_t = None, False, 0.0, 0.0
        self.pose_t = 0.0                    # when the gimbal was last told to move
        self.discovery = None                # open-vocabulary suggestions (setup sweep + personal proposals)
        self.suggestions, self._sugg_raw = [], []
        self.logs = []                       # live log for the caregiver screen
        self.rechecking = False
        self.searching = None                # name of the object being searched for
        self.missing = {}                    # name -> last known (pan, tilt), waiting to be searched for
        self.last_known = {}                 # name -> (pan, tilt) of the last place it was seen
        self.last_items = []                 # latest stable live detections (with pan/tilt)
        self.last_look_t = 0.0               # last time the patient/caregiver moved the camera
        self.health = None                   # health.Health (status lights + Pi watchdog)
        try:
            from health import Health
            self.health = Health(self.pi, self.live, detector=lambda: self.det, face=lambda: self.face, cfg=CFG)
        except Exception as e:
            print("[health] not available:", e)
        hf = CFG["pi"].get("hfov_deg", 49)
        self.fov = [hf, round(hf * 0.6, 1)]          # updated from real frame sizes during a scan

    # ----------------------------------------------------------------- helpers
    def friendly(self, cls):
        return (CFG.get("friendly_names") or {}).get(cls, cls.replace("_", " "))

    def actions_for(self, name):
        acts = (ACTIONS.get("by_name") or {}).get(name) or ACTIONS.get("default") or []
        return [{"label": a["label"], "say": a.get("say", "").replace("{name}", name),
                 "priority": a.get("priority", "normal")} for a in acts]

    def room_payload(self):
        r = self.room.summary()
        for layer in ("fixed", "moving"):
            r[layer] = [{**o, "actions": o.get("actions") or self.actions_for(o["name"])} for o in r[layer]]
        r["own_phrases"] = list(r.get("phrases") or [])
        r["phrases"] = list(ACTIONS.get("phrases") or []) + r["own_phrases"]
        r["personal"] = self.personal.list() if self.personal else []
        r["suggestions"] = self.suggestions
        allow = set(CFG.get("allow_classes") or [])
        names = self.det.names.values() if self.det else []
        r["classes"] = [{"cls": c, "name": self.friendly(c)} for c in names if not allow or c in allow]
        r["detector"] = self.det.info()["weights"] if self.det else None
        r["help"] = ACTIONS.get("help", {"label": "Call nurse", "say": "I need help, please.", "priority": "high"})
        return r

    def speak(self, text):
        if self.say_proc and self.say_proc.poll() is None:
            self.say_proc.terminate()
        voice = PATIENT.get("voice")
        self.say_proc = subprocess.Popen(["say"] + (["-v", voice] if voice else []) + [text])

    def log_request(self, item, action, priority, seconds, gestures):
        path = os.path.join(HERE, "requests.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp", "item", "action", "priority", "seconds", "gestures", "scan_mode"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), item, action, priority,
                        round(seconds, 1), gestures, PATIENT.get("scan_mode", "two_switch")])

    def alert(self, text, priority="normal"):
        """Nurse alert. Today: log + sound. Later: pager / phone notification."""
        line = f"{datetime.now().isoformat(timespec='seconds')}\t{CFG.get('bed_label', 'Bed')}\t{priority}\t{text}\n"
        with open(os.path.join(HERE, "alerts.log"), "a") as f:
            f.write(line)
        snd = "/System/Library/Sounds/Glass.aiff" if priority != "high" else "/System/Library/Sounds/Sosumi.aiff"
        subprocess.Popen(["afplay", snd])
        print("[ALERT]", line.strip())

    async def alarm(self):
        try:
            while True:
                subprocess.Popen(["afplay", "/System/Library/Sounds/Sosumi.aiff"])
                await asyncio.sleep(1.2)
        except asyncio.CancelledError:
            pass

    def status(self):
        if self.health is not None:
            try:
                health = self.health.status()
            except Exception as e:
                health = {"pi": {"state": "down", "msg": str(e)}}
        else:
            face = self.face.levels() if self.face else {}
            health = {
                "pi": {"state": "ok" if self.pi.connected else "down",
                       "msg": "Room camera connected" if self.pi.connected else "Can't reach the room camera"},
                "video": {"state": "ok" if self.live.live else "down", "msg": "Live" if self.live.live else "No video"},
                "model": {"state": "ok" if self.det else "loading", "weights": self.det.weights if self.det else None,
                          "msg": f"Recognition ready ({self.det.weights})" if self.det else "Loading recognition"},
                "face": {"state": "ok" if face.get("present") and face.get("quality", "ok") == "ok" else "lost",
                         "msg": face.get("quality_msg") or ("Face found" if face.get("present") else "Can't see the face")}}
        return {"t": "status", "pi": self.pi.connected, "live": self.live.live, "pose": self.pose, "fov": self.fov,
                "health": health, "rechecking": self.rechecking, "searching": self.searching,
                "scan": {k: self.scan[k] for k in ("running", "done", "total")}}

    async def broadcast(self, msg):
        data = json.dumps(msg)
        for ws in list(self.clients):
            try:
                await ws.send_str(data)
            except Exception:
                self.clients.discard(ws)

    async def send_room(self):
        await self.broadcast({"t": "room", **self.room_payload()})

    async def log(self, kind, text):
        """Live log for the caregiver screen: request | alert | emergency | system."""
        item = {"time": datetime.now().strftime("%H:%M:%S"), "kind": kind, "text": text}
        self.logs = (self.logs + [item])[-80:]
        await self.broadcast({"t": "log", **item})

    async def say_toast(self, text, kind="info"):
        await self.broadcast({"t": "toast", "text": text, "kind": kind})

    def scan_stops(self, tilts):
        hfov = CFG["pi"].get("hfov_deg", 49)
        lo, hi = CFG.get("pan_limits_deg", [-175, 175])
        n = max(1, int(math.ceil((hi - lo) / (hfov * CFG["pi"].get("scan_step_frac", 0.7)))))
        return (n + 1) * len(tilts)

    # ----------------------------------------------------------------- commands from the screens
    async def handle(self, msg):
        cmd = msg.get("cmd")
        if cmd == "scan":
            if self.scan["running"]:
                return
            if not self.pi.connected:
                return await self.say_toast("The room camera isn't connected.", "error")
            tilts = CFG["pi"].get("scan_tilts", [-25, 0])
            self.room.begin_scan(os.path.join(HERE, "scans", time.strftime("%Y%m%d-%H%M%S")))
            self._sugg_raw, self.suggestions = [], []
            self.scan.update(running=True, done=0, total=self.scan_stops(tilts), started=time.time(),
                             last=time.time())
            self.pi.send({"type": "scan", "frames": True, "tilts": tilts})
            await self.broadcast(self.status())
        elif cmd == "look":
            self.lock_names = None
            self.last_look_t = time.time()
            pan, tilt = float(msg["pan"]), float(msg["tilt"])
            if pan > 180:
                pan -= 360
            lim = CFG.get("pan_limits_deg", [-175, 175])
            tl = CFG.get("tilt_limits_deg", [-30, 30])
            pan, tilt = max(lim[0], min(lim[1], pan)), max(tl[0], min(tl[1], tilt))
            self.pi.send({"type": "point", "pan_deg": round(pan, 2), "tilt_deg": round(tilt, 2)})
            self.pose = {"pan": pan, "tilt": tilt}
            self.pose_t = time.time()
            await self.broadcast(self.status())
        elif cmd == "fixed_add":                       # caregiver names a fixed thing on the room picture
            name = str(msg.get("name", "")).strip()[:40]
            if name:
                self.room.fixed.append({"id": f"f{int(time.time() * 1000) % 10**9}", "name": name,
                                        "pan": round(float(msg["pan"]), 1), "tilt": round(float(msg["tilt"]), 1),
                                        "w": float(msg.get("w", 14)), "h": float(msg.get("h", 12))})
                self.room.save()
                await self.send_room()
        elif cmd == "fixed_remove":
            self.room.fixed = [o for o in self.room.fixed if o["id"] != msg.get("id")]
            self.room.save()
            await self.send_room()
        elif cmd in ("suggest_accept", "suggest_dismiss"):
            sug = next((x for x in self.suggestions if x["id"] == msg.get("id")), None)
            self.suggestions = [x for x in self.suggestions if x["id"] != msg.get("id")]
            if sug and cmd == "suggest_accept":
                self.room.fixed.append({"id": "f" + sug["id"], "name": msg.get("name") or sug["name"],
                                        "pan": sug["pan"], "tilt": sug["tilt"], "w": sug["w"], "h": sug["h"]})
                self.room.save()
            await self.send_room()
        elif cmd == "phrase_add":
            text = str(msg.get("text", "")).strip()[:120]
            if text and text not in self.room.phrases:
                self.room.phrases.append(text)
                self.room.save()
                await self.send_room()
        elif cmd == "phrase_remove":
            self.room.phrases = [p for p in self.room.phrases if p != msg.get("text")]
            self.room.save()
            await self.send_room()
        elif cmd == "personal_add":                    # name + what it is + 3 photos (JPEG base64)
            await self.add_personal(msg)
        elif cmd == "personal_remove":
            if self.personal:
                self.personal.remove(msg.get("id"))
            await self.send_room()
        elif cmd == "speak":
            self.speak(str(msg.get("text", ""))[:300])
        elif cmd == "request":
            text = msg.get("say") or f"{msg.get('action')}: {msg.get('item')}"
            pr = msg.get("priority", "normal")
            self.speak(text)
            self.alert(f"{msg.get('item', '')} - {msg.get('action', '')} ({text})", pr)
            await self.log("alert" if pr == "high" else "request", f"{msg.get('item', '')}: {msg.get('action', '')}")
            self.log_request(msg.get("item", ""), msg.get("action", ""), pr, float(msg.get("seconds", 0)),
                             int(msg.get("gestures", 0)))
            # the gimbal holds on the chosen object (by its spoken name, incl. personal names)
            if msg.get("item") and msg.get("item") != "nurse":
                name = msg["item"]
                self.lock_names = {name}
                self.lock_seen, self.lock_last = False, time.time()

                async def ensure_seen(name=name):
                    await asyncio.sleep(2.5)
                    if not self.lock_seen and not self.seen_now(name):
                        self.lock_names = None
                        found = await self.find_object(name, spoken=False)
                        if found:
                            self.lock_names = {name}
                            self.lock_seen, self.lock_last = False, time.time()
                asyncio.create_task(ensure_seen())
        elif cmd == "emergency":
            self.alert("EMERGENCY - patient closed their eyes for 3 seconds", "high")
            await self.log("emergency", "Emergency: patient closed their eyes for 3 seconds")
            self.speak("Help, please. I need help now.")
            if not self.alarm_task:
                self.alarm_task = asyncio.create_task(self.alarm())
            await self.broadcast({"t": "emergency", "on": True})
        elif cmd == "ack":
            if self.alarm_task:
                self.alarm_task.cancel()
                self.alarm_task = None
            await self.broadcast({"t": "emergency", "on": False})
            await self.log("system", "Emergency acknowledged by caregiver")
        elif cmd == "pause_input":
            if self.face:
                self.face.paused = bool(msg.get("on"))
        elif cmd == "find":
            if msg.get("name"):
                asyncio.create_task(self.find_object(str(msg["name"]), spoken=bool(msg.get("spoken"))))
        elif cmd == "clear_moving":
            n = self.room.clear_moving()
            await self.log("system", f"Cleared {n} moving object(s) from the map")
            await self.send_room()
        elif cmd == "spot_add":
            self.room.add_spot(str(msg.get("name", "spot"))[:40], float(msg["pan"]), float(msg["tilt"]))
            await self.send_room()
        elif cmd == "spot_remove":
            self.room.remove_spot(msg.get("id"))
            await self.send_room()
        elif cmd == "recheck":                         # from setup, or the patient's "Look around again"
            if not self.rechecking and not self.scan["running"]:
                asyncio.create_task(self.recheck(spoken=bool(msg.get("spoken"))))
        elif cmd == "center":
            self.lock_names = None
            self.pi.send({"type": "center"})
            self.pose = {"pan": 0.0, "tilt": 0.0}
            await self.broadcast(self.status())

    # ----------------------------------------------------------------- messages from the Pi
    async def pump(self):
        loop = asyncio.get_running_loop()
        last_status = 0.0
        was = None
        while True:
            try:
                while True:
                    m = self.pi.inbox.get_nowait()
                    await self.on_pi(m, loop)
            except Exception:
                pass
            while not self.events.empty():
                g = self.events.get_nowait()
                if g == "ready":
                    subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])
                    continue
                await self.broadcast({"t": "gesture", "g": g})
            now = time.time()
            if self.face and now - getattr(self, "_face_t", 0) > 0.08:
                self._face_t = now
                await self.broadcast({"t": "face", **self.face.levels()})
            if self.scan["running"] and now - self.scan["last"] > 25:
                self.scan["running"] = False
                await self.say_toast("The scan stopped. Check the room camera and try again.", "error")
            if self.room_dirty_t and now - self.room_dirty_t > 2.0:
                self.room_dirty_t = 0.0
                self.room.save()
                # Only push to the screens when the SET of objects changed (appeared / disappeared), or at most
                # every 30 s for position refreshes - so the patient's choices never jump while browsing.
                sig = tuple(sorted((o["name"], "f" if o in self.room.fixed else "m")
                                   for o in self.room.fixed + self.room.moving))
                if sig != getattr(self, "_room_sig", None) or now - getattr(self, "_room_sent_t", 0) > 30:
                    self._room_sig, self._room_sent_t = sig, now
                    await self.send_room()
            cur = (self.pi.connected, self.live.live)
            if self.health is not None:
                try:
                    cur += tuple(v.get("state") for k, v in self.health.status().items()
                                 if k in ("pi", "video", "model", "face") and isinstance(v, dict))
                except Exception:
                    pass
            if now - last_status > 1.0 or cur != was:
                last_status, was = now, cur
                await self.broadcast(self.status())
            await asyncio.sleep(0.02)

    async def add_personal(self, msg):
        import base64
        name, base = str(msg.get("name", "")).strip()[:40], str(msg.get("base_cls", "")).strip()
        imgs = []
        for b64 in msg.get("photos", [])[:6]:
            try:
                raw = base64.b64decode(b64.split(",")[-1])
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    imgs.append(im)
            except Exception:
                pass
        if not name or not base or len(imgs) < 1:
            return await self.say_toast("Add a name, what it is, and at least one photo.", "error")
        loop = asyncio.get_running_loop()
        try:
            if self.personal is None:
                from personal import PersonalItems
                self.personal = await loop.run_in_executor(
                    None, lambda: PersonalItems(HERE, threshold=CFG.get("personal", {}).get("threshold", 0.8)))
            await loop.run_in_executor(None, self.personal.add, name, base, imgs)
            self._pers_t = 0.0
            if self.rec is not None:
                self.rec.personal = self.personal
                self.rec.reset()
            await self.log("system", f"Taught a personal item: {name} ({len(imgs)} photos)")
            await self.say_toast(f"Added “{name}”. EyeReach will now recognise it.", "ok")
        except Exception as e:
            print("[personal] add failed:", e)
            await self.say_toast("Couldn't add the item (recognition model not ready).", "error")
        await self.send_room()

    def proposals(self):
        """Candidate object boxes in the current camera frame (for the caregiver's photo-taking UI)."""
        jpg = self.live.jpeg
        if jpg is None:
            return None
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if self.rec is not None:
            boxes = self.rec.proposals(img)
        else:
            boxes = []
            if self.det:
                for it in self.det.detect(img, conf=0.15, filter=False)["items"]:
                    if it["cls"] != "person":
                        boxes.append({"box": it["box"], "label": self.friendly(it["cls"]), "source": "yolo",
                                      "conf": it["conf"]})
            boxes.sort(key=lambda b: -((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) * b["conf"]))
        return {"frame_w": w, "frame_h": h, "boxes": boxes[:8]}

    def capture_crop(self, base_cls=None, box=None):
        """A photo for a personal item: exactly the box the caregiver chose (frame pixels), or else the
        detected object nearest the centre of the room camera."""
        jpg = self.live.jpeg
        if jpg is None:
            return None
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
            y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                pad = int(0.06 * max(x2 - x1, y2 - y1))
                crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
                ok, out = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                return out.tobytes() if ok else None
        box = None
        if self.det:
            items = [it for it in self.det.detect(img)["items"] if not base_cls or it["cls"] == base_cls]
            if items:
                box = items[0]["box"]
        if box is None:                                 # nothing detected: use the middle of the picture
            box = [int(w * .3), int(h * .2), int(w * .7), int(h * .8)]
        x1, y1, x2, y2 = box
        pad = int(0.1 * max(x2 - x1, y2 - y1))
        crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        ok, out = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return out.tobytes() if ok else None

    def discover(self, img, pan, tilt, hfov):
        """Setup sweep only: open-vocabulary names for things YOLO doesn't know (window, door, lamp...)."""
        if not CFG.get("discovery", {}).get("enabled", True):
            return
        try:
            if self.discovery is None:
                from discovery import Discovery
                self.discovery = Discovery()
            h, w = img.shape[:2]
            f, cx, cy = Room.intrinsics(hfov, w, h)
            fixed_vocab = set(CFG.get("discovery", {}).get("fixed_things", [
                "window", "door", "curtain", "lamp", "ceiling light", "light switch", "television", "wardrobe",
                "clock", "picture frame", "sink", "air conditioner", "fan", "call button"]))
            min_conf = CFG.get("discovery", {}).get("min_conf", 0.35)
            for d in self.discovery.detect(img):
                if d["name"] not in fixed_vocab or d["conf"] < min_conf:
                    continue
                x1, y1, x2, y2 = d["box"]
                p, t = Room.pixel_to_angle((x1 + x2) / 2, (y1 + y2) / 2, pan, tilt, f, cx, cy)
                p1, t1 = Room.pixel_to_angle(x1, y1, pan, tilt, f, cx, cy)
                p2, t2 = Room.pixel_to_angle(x2, y2, pan, tilt, f, cx, cy)
                self._sugg_raw.append({"name": d["name"], "conf": float(d["conf"]), "pan": round(p, 1), "tilt": round(t, 1),
                                       "w": round(abs(p2 - p1), 1), "h": round(abs(t1 - t2), 1)})
        except Exception as e:
            print("[discovery] skipped:", e)
            CFG.setdefault("discovery", {})["enabled"] = False

    def finish_suggestions(self):
        known = {o["name"].lower() for o in self.room.fixed + self.room.moving}
        yolo_names = {n.lower() for n in (CFG.get("friendly_names") or {}).values()} | \
            ({str(n).lower() for n in self.det.names.values()} if self.det else set())
        merged = []
        for s_ in sorted(self._sugg_raw, key=lambda d: -d["conf"]):
            n = s_["name"].lower()
            if n in yolo_names or any(k == n and True for k in known):
                continue          # YOLO handles it, or the caregiver already named it
            if any(m["name"] == s_["name"] and abs(angdiff(m["pan"], s_["pan"])) < 15 for m in merged):
                continue
            merged.append({**s_, "id": f"s{len(merged) + 1}"})
        self.suggestions = merged[:20]

    def seen_now(self, name, max_age=1.0):
        if time.time() - getattr(self, "last_items_t", 0) > max_age:
            return None
        for it in self.last_items:
            if it["name"] == name:
                return it
        return None

    async def find_object(self, name, where=None, spoken=False):
        """Smart search for a moved object: where it was, then nearby, then lower; full scan only if needed."""
        if self.searching or self.scan["running"]:
            return False
        self.searching = name
        await self.broadcast(self.status())
        try:
            if spoken:
                self.speak(f"Let me find the {name}." if not name[:1].isupper() else f"Let me find {name}.")
            pan0, tilt0 = where or self.last_known.get(name) or (self.pose["pan"], self.pose["tilt"])
            lim = CFG.get("pan_limits_deg", [-175, 175])
            cands = [(pan0, tilt0)] + [(pan0 + d, tilt0) for d in (35, -35, 70, -70)] + \
                    [(pan0 + d, -20.0) for d in (0, 35, -35)]
            for pan, tilt in cands:
                pan = max(lim[0], min(lim[1], pan))
                self.pi.send({"type": "point", "pan_deg": round(pan, 2), "tilt_deg": round(tilt, 2)})
                self.pose, self.pose_t = {"pan": pan, "tilt": tilt}, time.time()
                t_end = time.time() + 2.2              # arrive (~0.6 s) + let recognition become stable
                while time.time() < t_end:
                    await asyncio.sleep(0.15)
                    it = self.seen_now(name) if time.time() - self.pose_t > 0.9 else None
                    if it:
                        self.missing.pop(name, None)
                        self.room_dirty_t = self.room_dirty_t or time.time()
                        await self.log("system", f"Found {name} ({directionWords(it['pan'])})")
                        await self.send_room()
                        return it
            await self.log("system", f"Couldn't find {name} nearby. Use 'Look around again' to scan the room.")
            self.missing.pop(name, None)
            if spoken:
                self.speak(f"I can't see the {name} nearby.")
            return None
        finally:
            self.searching = None
            await self.broadcast(self.status())

    def things_sentence(self):
        names = [o["name"] for o in self.room.fixed + self.room.moving]
        names = list(dict.fromkeys(names))
        if not names:
            return "I can't see anything I know yet."
        the = [f"the {n}" if not n[:1].isupper() else n for n in names[:6]]
        body = the[0] if len(the) == 1 else ", ".join(the[:-1]) + " and " + the[-1]
        return f"Done. I can see {body}."

    async def recheck(self, spoken=False):
        """Look at the usual spots and last-known places first; full scan only if something is missing."""
        self.rechecking = True
        self.recheck_spoken = spoken
        if spoken:
            self.speak("Looking around.")
        await self.broadcast(self.status())
        try:
            before = {(o["name"], round(o["pan"])) for o in self.room.moving}
            places = [(s_["pan"], s_["tilt"], s_["name"]) for s_ in self.room.spots] + \
                     [(o["pan"], o["tilt"], o["name"]) for o in self.room.moving]
            await self.log("system", f"Re-checking {len(places)} place(s)")
            for pan, tilt, name in places:
                self.lock_names = None
                self.pi.send({"type": "point", "pan_deg": round(pan, 2), "tilt_deg": round(tilt, 2)})
                self.pose, self.pose_t = {"pan": pan, "tilt": tilt}, time.time()
                await asyncio.sleep(5.0)          # arrive + settle + 4 s of looking (ageing needs 4 s)
            after = {(o["name"], round(o["pan"])) for o in self.room.moving}
            lost = {n for n, _ in before} - {n for n, _ in after}
            self.pi.send({"type": "center"})
            self.pose = {"pan": 0.0, "tilt": 0.0}
            if lost:
                await self.log("system", f"Couldn't find {', '.join(sorted(lost))} at the usual places - full scan")
                await self.handle({"cmd": "scan"})
            else:
                await self.log("system", "Re-check done: everything is where it was")
                if spoken:
                    self.speak(self.things_sentence())
            await self.send_room()
        finally:
            self.rechecking = False
            await self.broadcast(self.status())

    def label(self, img, items):
        """Friendly name for each detection; CLIP double-checks it; personal items (CLIP) override the name."""
        for it in items:
            it["name"] = self.friendly(it["cls"])
        if self.verifier is not None and items:
            h, w = img.shape[:2]
            crops = []
            for it in items:
                x1, y1, x2, y2 = it["box"]
                p = int(0.08 * max(x2 - x1, y2 - y1))
                crops.append(img[max(0, y1 - p):min(h, y2 + p), max(0, x1 - p):min(w, x2 + p)])
            try:
                checks = self.verifier.check(crops, [it["name"] for it in items])
                kept, dropped = [], []
                for it, (keep, best, prob) in zip(items, checks):
                    it["clip"], it["clip_p"] = best, prob
                    (kept if keep else dropped).append(it)
                self._last_dropped = [{"name": d["name"], "clip": d["clip"]} for d in dropped]
                items = kept
            except Exception as e:
                print("[verify] skipped:", e)
            if self.personal is not None:
                x1, y1, x2, y2 = it["box"]
                crop = img[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    try:
                        item, sim = self.personal.match(crop, it["cls"])
                        if item:
                            it["name"], it["personal"], it["sim"] = item["name"], True, round(float(sim), 2)
                    except Exception as e:
                        print("[personal] match failed:", e)
        return items

    async def live_loop(self):
        """Recognise what the gimbal camera sees, ~10 times a second, on this Mac."""
        loop = asyncio.get_running_loop()
        d = CFG.get("detector", {})
        period = 1.0 / d.get("live_fps", 10)
        last_jpg = None
        while True:
            t0 = time.time()
            jpg = self.live.jpeg
            if self.det and jpg is not None and jpg is not last_jpg and not self.scan["running"]:
                last_jpg = jpg
                pose = dict(self.pose)
                moving = time.time() - self.pose_t < 0.8
                lp = self._last_rec_pose
                if self.rec is not None and lp and (abs(angdiff(pose["pan"], lp["pan"])) > 4 or abs(pose["tilt"] - lp["tilt"]) > 4):
                    self.rec.reset()
                self._last_rec_pose = pose
                try:
                    out = await loop.run_in_executor(None, self._detect_jpeg, jpg)
                    await self.on_live(out, pose, moving)
                except Exception as e:
                    print("[live] error:", e)
            await asyncio.sleep(max(0.01, period - (time.time() - t0)))

    def find_personal(self, img):
        """CLIP looks for the patient's own items anywhere in the picture (no YOLO class needed).
        Square and wide patches at several sizes; an item is found when its best patch is clearly more
        similar to the item's photos than the rest of the picture is (background-relative)."""
        if not self.personal or not self.personal.list():
            return []
        pc = CFG.get("personal", {})
        min_sim, margin = pc.get("live_min_sim", 0.80), pc.get("live_margin", 0.08)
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
            if best < min_sim or best - med < margin:
                continue
            # box = union of the near-best patches that overlap the best one (covers the whole item)
            bx = list(wins[top])
            for i in idx:
                if sims[i] >= best - 0.03 and Detector_iou(wins[i], wins[top]) > 0.1:
                    x1, y1, x2, y2 = wins[i]
                    bx = [min(bx[0], x1), min(bx[1], y1), max(bx[2], x2), max(bx[3], y2)]
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            found.append({"cls": "personal", "name": name, "personal": True, "conf": round(best, 2),
                          "sim": round(best, 2), "margin": round(best - med, 2), "box": [int(v) for v in bx],
                          "center_dist": round(math.hypot(cx - w / 2, cy - h / 2) / math.hypot(w / 2, h / 2), 3)})
        return found

    def _detect_jpeg(self, jpg):
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if self.rec is not None:
            return self.rec.process(img)
        t0 = time.time()
        out = self.det.detect(img, CFG.get("detector", {}).get("live_imgsz"))
        t1 = time.time()
        n_yolo = len(out["items"])
        self._last_dropped = []
        out["items"] = self.label(img, out["items"])
        t2 = time.time()
        pipe = {"model": self.det.weights, "yolo_ms": round((t1 - t0) * 1000), "yolo_boxes": n_yolo,
                "clip_on": self.verifier is not None, "clip_ms": round((t2 - t1) * 1000),
                "kept": len(out["items"]), "dropped": list(self._last_dropped)}
        # personal items: about once a second (heavier: many patches)
        if self.personal and time.time() - getattr(self, "_pers_t", 0) > 1.0:
            self._pers_t = time.time()
            try:
                self._pers_found = self.find_personal(img)
            except Exception as e:
                print("[personal] search failed:", e)
                self._pers_found = []
            pipe["personal_ms"] = round((time.time() - self._pers_t) * 1000)
            self._pers_ms = pipe["personal_ms"]
        pf = [dict(p) for p in getattr(self, "_pers_found", [])]
        out["items"] = [it for it in out["items"] if not any(
            Detector_iou(it["box"], p["box"]) > 0.3 for p in pf)] + pf
        pipe["personal"] = [{"name": p["name"], "sim": p["sim"]} for p in pf]
        pipe["personal_items"] = len(self.personal.list()) if self.personal else 0
        pipe["personal_ms"] = getattr(self, "_pers_ms", 0)
        out["pipe"] = pipe
        return out

    async def on_live(self, out, pose, moving):
        self.pipe = out.get("pipe")
        hfov = self.fov[0]
        w, h = out["frame_w"], out["frame_h"]
        f, cx, cy = Room.intrinsics(hfov, w, h)
        items = []
        for it in out["items"]:
            x1, y1, x2, y2 = it["box"]
            pan, tilt = Room.pixel_to_angle((x1 + x2) / 2, (y1 + y2) / 2, pose["pan"], pose["tilt"], f, cx, cy)
            items.append({**it, "pan": round(pan, 1), "tilt": round(tilt, 1)})
        self.last_items, self.last_items_t = items, time.time()
        for it in items:
            if "pan" in it:
                self.last_known[it["name"]] = (it["pan"], it["tilt"])
        if not moving and self.room.update_live(items):
            self.room_dirty_t = self.room_dirty_t or time.time()
        if not moving and not self.scan["running"]:
            gone = self.room.check_missing(pose["pan"], pose["tilt"], hfov, hfov * h / w,
                                           [(it["name"], it["pan"], it["tilt"]) for it in items], time.time())
            for g in gone:
                self.room_dirty_t = self.room_dirty_t or time.time()
                await self.log("system", f"{g} is no longer where it was")
                self.missing[g] = self.last_known.get(g) or (pose["pan"], pose["tilt"])
            # (no automatic camera movement: searching only happens when someone asks)
        # lock-on: keep the chosen object centred (the workshop tracker's centring), notice when it's taken
        locked = None
        if self.lock_names:
            now = time.time()
            cands = [it for it in items if it["name"] in self.lock_names]
            if cands:
                locked = min(cands, key=lambda d: d["center_dist"])
                x1, y1, x2, y2 = locked["box"]
                ex, ey = (x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5
                if (abs(ex) > 0.04 or abs(ey) > 0.05) and now - self.lock_cmd_t > 0.3:
                    k = CFG.get("detector", {}).get("lock_gain", 0.5)
                    lim, tl = CFG.get("pan_limits_deg", [-175, 175]), CFG.get("tilt_limits_deg", [-30, 30])
                    pan = max(lim[0], min(lim[1], pose["pan"] + k * ex * hfov))
                    tilt = max(tl[0], min(tl[1], pose["tilt"] - k * ey * hfov * h / w))
                    self.pi.send({"type": "point", "pan_deg": round(pan, 2), "tilt_deg": round(tilt, 2), "ack": False})
                    self.pose, self.pose_t, self.lock_cmd_t = {"pan": pan, "tilt": tilt}, now, now
                self.lock_seen, self.lock_last = True, now
            elif self.lock_seen and now - self.lock_last > CFG.get("detector", {}).get("lock_lost_s", 5.0):
                self.lock_names = None
                await self.broadcast({"t": "taken"})
                self.alert("Request done: the object was picked up", "normal")
                await self.log("request", "Done: the object was picked up")
        await self.broadcast({"t": "live", "frame_w": w, "frame_h": h, "locked": bool(locked), "pipe": out.get("pipe"),
                              "items": [{k: it[k] for k in ("name", "cls", "conf", "box", "center_dist", "pan", "tilt",
                                                            "sim", "clip", "clip_p", "track_id", "source", "held")
                                         if k in it} | {"personal": it.get("personal", False)} for it in items]})

    async def on_pi(self, m, loop):
        t = m.get("type")
        if t == "pose":
            self.pose = {"pan": m["pan_deg"], "tilt": m["tilt_deg"]}
        elif t == "scan_progress" and self.scan["running"]:
            import base64
            jpg = base64.b64decode(m["jpeg_b64"]) if m.get("jpeg_b64") else None
            self.pose = {"pan": m["pan_deg"], "tilt": m["tilt_deg"]}
            hf = m.get("hfov_deg", 49)
            self.fov = [hf, round(hf * m["frame_h"] / m["frame_w"], 1)]
            def work():
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
                if img is not None and self.rec is not None:
                    items = self.rec.detect_once(img)
                else:
                    items = self.label(img, self.det.detect(img)["items"]) if (img is not None and self.det) else []
                if img is not None:
                    self.discover(img, m["pan_deg"], m["tilt_deg"], m.get("hfov_deg", 49))
                self.room.add_frame(jpg, m["pan_deg"], m["tilt_deg"], m.get("hfov_deg", 49), m["frame_w"],
                                    m["frame_h"], items, self.friendly, img=img)
                self.room.render()
            await loop.run_in_executor(None, work)
            self.scan["done"] += 1
            self.scan["last"] = time.time()
            await self.broadcast(self.status())
            await self.broadcast({"t": "room_image", "version": self.room.version})
        elif t == "scan_result" and self.scan["running"]:
            await loop.run_in_executor(None, self.room.finish_scan)
            if self.rec is not None:
                self.rec.reset()
            self.finish_suggestions()
            self.scan["running"] = False
            self.pi.send({"type": "center"})
            self.pose = {"pan": 0.0, "tilt": 0.0}
            await self.broadcast(self.status())
            await self.send_room()
            n = len(self.room.moving)
            await self.say_toast(f"Room scanned. Found {n} thing{'s' if n != 1 else ''} that can move.", "ok")
            await self.log("system", f"Room scanned: {n} moving object(s)")
            if getattr(self, "recheck_spoken", False):
                self.recheck_spoken = False
                self.speak(self.things_sentence())
        elif t == "error":
            await self.say_toast(f"Room camera: {m.get('message')}", "error")


# --------------------------------------------------------------------- web
async def page(request, name):
    return web.FileResponse(os.path.join(HERE, "web", name), headers={"Cache-Control": "no-cache"})


def make_app():
    er = EyeReach()
    app = web.Application()

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        er.clients.add(ws)
        await ws.send_str(json.dumps(er.status()))
        await ws.send_str(json.dumps({"t": "room", **er.room_payload()}))
        await ws.send_str(json.dumps({"t": "log_history", "items": er.logs}))
        await ws.send_str(json.dumps({"t": "patient", "scan_mode": PATIENT.get("scan_mode", "two_switch"),
                                      "auto_scan_s": PATIENT.get("auto_scan_s", 2.0),
                                      "speak_items": PATIENT.get("speak_items", True),
                                      "next_gesture": PATIENT.get("next", {}).get("gesture", "mouth_pucker"),
                                      "input": PATIENT.get("input", "winks")}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        await er.handle(json.loads(msg.data))
                    except Exception as e:
                        print("[ws] bad command:", e)
        finally:
            er.clients.discard(ws)
        return ws

    async def room_jpg(request):
        if not os.path.exists(er.room.img_path):
            raise web.HTTPNotFound()
        return web.FileResponse(er.room.img_path, headers={"Cache-Control": "no-store"})

    async def live_mjpg(request):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-store"})
        await resp.prepare(request)
        last = None
        try:
            while True:
                jpg = er.live.jpeg
                if jpg is not None and jpg is not last:
                    last = jpg
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(0.01)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def crop(request):
        """A picture of one object, cut from the room picture by its direction."""
        q = request.query
        img = cv2.imread(er.room.img_path)
        if img is None:
            raise web.HTTPNotFound()
        pan, tilt = float(q.get("pan", 0)), float(q.get("tilt", 0))
        w, h = max(14.0, float(q.get("w", 10)) * 2.2), max(10.0, float(q.get("h", 10)) * 2.2)
        w = max(w, h * 1.4)                                    # tiles are landscape
        x, y = er.room.to_px(pan, tilt)
        ppd = er.room.ppd
        x0, x1 = int(x - w * ppd / 2), int(x + w * ppd / 2)
        y0, y1 = max(0, int(y - h * ppd / 2)), min(img.shape[0], int(y + h * ppd / 2))
        cols = np.arange(x0, x1) % img.shape[1]
        part = img[y0:y1][:, cols]
        px = max(120, min(1200, int(float(q.get("px", 360)))))      # output width (bigger = sharper card)
        part = cv2.resize(part, (px, int(px * part.shape[0] / max(1, part.shape[1]))), interpolation=cv2.INTER_CUBIC)
        ok, jpg = cv2.imencode(".jpg", part, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return web.Response(body=jpg.tobytes(), content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def face_mjpg(request):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-store"})
        await resp.prepare(request)
        last = None
        try:
            while True:
                jpg = er.face.jpeg if er.face else None
                if jpg is not None and jpg is not last:
                    last = jpg
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(1 / 15)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def start_pump(app):
        loop = asyncio.get_running_loop()
        try:
            from face_input import FaceInput
            er.face = FaceInput(CFG, PATIENT, lambda e: loop.call_soon_threadsafe(er.events.put_nowait, e))
            er.face.start()
        except Exception as e:
            print("[face] gesture input unavailable:", e)
        try:
            from detector import Detector
            er.det = await loop.run_in_executor(None, Detector, CFG)
        except Exception as e:
            print("[detector] not available:", e)
        if CFG.get("verify", {}).get("enabled", True):
            try:
                from verify import Verifier
                allow = CFG.get("allow_classes") or []
                labels = sorted({er.friendly(c) for c in allow})
                er.verifier = await loop.run_in_executor(
                    None, lambda: Verifier(labels, CFG.get("verify", {}).get("min_prob", 0.2)))
                print(f"[verify] CLIP double-check on ({len(labels)} names)")
            except Exception as e:
                print("[verify] CLIP not available yet:", str(e).splitlines()[0])
        try:
            from personal import PersonalItems
            er.personal = PersonalItems(HERE, threshold=CFG.get("personal", {}).get("threshold", 0.88))
            if er.personal.list():
                print(f"[personal] {len(er.personal.list())} item(s): " + ", ".join(i["name"] for i in er.personal.list()))
        except Exception as e:
            print("[personal] not available yet:", e)
        try:
            from recognition import Recognizer
            er.rec = Recognizer(CFG, er.det, verifier=er.verifier, personal=er.personal, actions=ACTIONS)
            if CFG.get("discovery", {}).get("enabled", True):
                try:
                    from discovery import Discovery
                    er.discovery = er.discovery or Discovery()
                    er.rec.discovery = er.discovery
                except Exception as e:
                    print("[discovery] not available:", e)
            print("[recognition] pipeline ready (smoothing, per-class thresholds, CLIP verify, personal proposals)")
        except Exception as e:
            print("[recognition] not available, using simple path:", e)
            er.rec = None
        if er.health is not None:
            er.health.start_watchdog()
        task = asyncio.create_task(er.pump())
        live_task = asyncio.create_task(er.live_loop())
        yield
        task.cancel()
        live_task.cancel()

    app.cleanup_ctx.append(start_pump)
    app.router.add_get("/", lambda r: page(r, "patient.html"))
    app.router.add_get("/setup", lambda r: page(r, "setup.html"))
    app.router.add_get("/gestures", lambda r: page(r, "gestures.html"))
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/room.jpg", room_jpg)
    app.router.add_get("/live.mjpg", live_mjpg)
    app.router.add_get("/face.mjpg", face_mjpg)
    app.router.add_get("/crop.jpg", crop)

    async def capture(request):
        q = request.query
        box = [q.get(k) for k in ("x1", "y1", "x2", "y2")]
        box = [float(v) for v in box] if all(v not in (None, "") for v in box) else None
        jpg = await asyncio.get_running_loop().run_in_executor(None, er.capture_crop, q.get("cls"), box)
        if not jpg:
            raise web.HTTPServiceUnavailable(text="room camera offline")
        return web.Response(body=jpg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
    app.router.add_get("/capture.jpg", capture)

    async def proposals_json(request):
        out = await asyncio.get_running_loop().run_in_executor(None, er.proposals)
        if out is None:
            raise web.HTTPServiceUnavailable(text="room camera offline")
        return web.json_response(out, headers={"Cache-Control": "no-store"})
    app.router.add_get("/proposals.json", proposals_json)
    app.router.add_get("/health.json", lambda r: web.json_response(er.health.status() if er.health else {}))
    __import__("train_ui").setup(app, er)          # /train: take photos, label, train (web/train.html)
    app.router.add_static("/static", os.path.join(HERE, "web"))
    return app


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--open", choices=["setup", "patient", "none"], default="setup")
    a = ap.parse_args()
    if a.open != "none":
        url = f"http://localhost:{a.port}/" + ("setup" if a.open == "setup" else "")
        subprocess.Popen(["/bin/sh", "-c", f'sleep 1.5; open -na "Google Chrome" --args --app={url}'])
    web.run_app(make_app(), host="127.0.0.1", port=a.port, print=lambda *_: print(f"EyeReach on :{a.port}"))
