"""The "Train our model" page (/train): take photos, auto-label, check boxes, train - no terminal needed.

Registered from server.py with  train_ui.setup(app, er).  Uses the scripts in training/ as subprocesses.
Only one long job (auto-label or train) runs at a time; its state lives here, so the page survives reloads.

Routes
    GET  /train                     the page (web/train.html)
    GET  /train/status.json         capture counts, current job (log, epoch, mAP), review tool, chart, model weights
    POST /train/capture/start       {"cls": "cup"}  -> saves the latest live frame every 0.5 s into <data>/raw/
    POST /train/capture/stop
    POST /train/autolabel           training/autolabel.py <data>/raw --out <data>/labeled
    POST /train/train               EPOCHS=40 bash training/run_all.sh
    POST /train/cancel              stop the running job
    POST /train/review/start        training/review.py on :8431 (if not running)
    GET  /train/thumbs.json         labelled photos + boxes, newest first
    GET  /train/img/{name}          one labelled photo
    GET  /train/chart.png           training/eval/chart.png

EYEREACH_TRAIN_DATA=<folder> uses another data folder (raw/, labeled/, dataset/) - for tests.
The camera is never moved from here (no gimbal commands).
"""
import asyncio
import collections
import json
import os
import re
import signal
import socket
import sys
import time
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "training"
CLASSES = ["water_bottle", "cup", "phone", "glasses", "tissues"]
TARGETS = {"empty": 15}
DEFAULT_TARGET = 30
EVERY_S = 0.5
REVIEW_PORT = 8431
EPOCHS = 40
NAME_RE = re.compile(r"^(.+?)_\d{8}_\d{6}")
EPOCH_RE = re.compile(r"^\s*(\d+)/(\d+)\s+\S*G?\s")
MAP_RE = re.compile(r"^\s*all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")


def clean_name(s):
    s = re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")
    return {"nothing": "empty", "none": "empty", "bottle": "water_bottle", "water_bottle": "water_bottle"}.get(s, s)[:32]


class Trainer:
    def __init__(self, er, data=None):
        self.er = er
        self.data = Path(data or os.environ.get("EYEREACH_TRAIN_DATA") or TRAIN / "data")
        self.raw, self.labeled = self.data / "raw", self.data / "labeled"
        self.test_mode = data is not None or "EYEREACH_TRAIN_DATA" in os.environ
        self.cap = {"on": False, "cls": None, "last_save": 0.0, "saved": 0}
        self._cap_task = None
        self.job = {"kind": None, "running": False, "rc": None, "started": 0.0, "ended": 0.0,
                    "epoch": 0, "epochs": 0, "map50": None, "map": None, "cancelled": False}
        self.lines = collections.deque(maxlen=400)
        self.proc = None
        self.review_proc = None

    # ------------------------------------------------------------------ capture (latest live frame -> raw/)
    def counts(self):
        c = collections.Counter()
        if self.raw.exists():
            for p in self.raw.iterdir():
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    m = NAME_RE.match(p.stem)
                    c[m.group(1) if m else p.stem.split("_")[0]] += 1
        return dict(c)

    async def _capture_loop(self):
        last = None
        try:
            while self.cap["on"]:
                jpg = getattr(self.er.live, "jpeg", None)
                if jpg is not None and jpg is not last:
                    last = jpg
                    self.raw.mkdir(parents=True, exist_ok=True)
                    t = time.time()
                    name = f"{self.cap['cls']}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(t))}_{int(t * 1000) % 1000:03d}.jpg"
                    (self.raw / name).write_bytes(jpg)
                    self.cap["last_save"], self.cap["saved"] = t, self.cap["saved"] + 1
                await asyncio.sleep(EVERY_S)
        except asyncio.CancelledError:
            pass

    def start_capture(self, cls):
        cls = clean_name(cls)
        if not cls:
            raise web.HTTPBadRequest(text="name needed")
        self.cap.update(on=True, cls=cls)
        if self._cap_task is None or self._cap_task.done():
            self._cap_task = asyncio.create_task(self._capture_loop())

    def stop_capture(self):
        self.cap["on"] = False

    # ------------------------------------------------------------------ jobs (one at a time)
    def autolabel_cmd(self):
        return [sys.executable, "-u", str(TRAIN / "autolabel.py"), str(self.raw), "--out", str(self.labeled)]

    def train_cmd(self):
        return ["bash", str(TRAIN / "run_all.sh")]

    def train_env(self):
        env = {"EPOCHS": str(EPOCHS), "PY": sys.executable, "LABELED": str(self.labeled)}
        if self.test_mode:
            env.update(DATASET=str(self.data / "dataset"), NO_DEPLOY="1", OUT=str(self.data / "test_model.pt"),
                       EVAL_OUT=str(self.data / "eval"))
        return env

    async def run(self, kind, cmd, extra_env=None):
        if self.job["running"]:
            raise web.HTTPConflict(text=f"{self.job['kind']} is still running")
        self.lines.clear()
        self.job = {"kind": kind, "running": True, "rc": None, "started": time.time(), "ended": 0.0,
                    "epoch": 0, "epochs": EPOCHS if kind == "train" else 0, "map50": None, "map": None, "cancelled": False}
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **(extra_env or {})}
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=str(ROOT), env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True)
        except Exception as e:
            self.lines.append(f"Could not start: {e}")
            self.job.update(running=False, rc=-1, ended=time.time())
            return
        asyncio.create_task(self._pump(self.proc))

    async def _pump(self, proc):
        buf = b""
        try:
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for raw in parts:
                    self._line(raw.decode("utf-8", "replace"))
            if buf:
                self._line(buf.decode("utf-8", "replace"))
            rc = await proc.wait()
        except Exception as e:
            self._line(f"(log stopped: {e})")
            rc = -1
        self.job.update(running=False, rc=rc, ended=time.time())
        self.proc = None

    def _line(self, s):
        s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s).rstrip()
        if not s.strip():
            return
        m = EPOCH_RE.match(s)
        if m and self.job["kind"] == "train":
            self.job["epoch"], self.job["epochs"] = int(m.group(1)), int(m.group(2))
            # tqdm redraws the same epoch line many times: keep only the newest one in the log
            if self.lines and EPOCH_RE.match(self.lines[-1]):
                self.lines[-1] = s
                return
        m = MAP_RE.match(s)
        if m and self.job["kind"] == "train":
            self.job["map50"], self.job["map"] = float(m.group(3)), float(m.group(4))
        self.lines.append(s[:300])

    def cancel(self):
        self.stop_capture()
        p = self.proc
        if p and p.returncode is None:
            self.job["cancelled"] = True
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                p.terminate()

    # ------------------------------------------------------------------ review tool (:8431)
    @staticmethod
    def port_open(port):
        with socket.socket() as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", port)) == 0

    async def start_review(self):
        if self.port_open(REVIEW_PORT):
            return
        self.review_proc = await asyncio.create_subprocess_exec(
            sys.executable, str(TRAIN / "review.py"), "--dir", str(self.labeled), "--port", str(REVIEW_PORT), "--no-browser",
            cwd=str(ROOT), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            await asyncio.sleep(0.25)
            if self.port_open(REVIEW_PORT):
                return

    # ------------------------------------------------------------------ status / photos
    def chart_path(self):
        return (self.data / "eval" / "chart.png") if self.test_mode else (TRAIN / "eval" / "chart.png")

    def labeled_summary(self):
        imgs = self.labeled / "images"
        n = len(list(imgs.glob("*.jpg"))) if imgs.exists() else 0
        review = {}
        rj = self.labeled / "review.json"
        if rj.exists():
            try:
                review = json.loads(rj.read_text())
            except Exception:
                review = {}
        vals = list(review.values()) if isinstance(review, dict) else []
        stat = lambda v: v if isinstance(v, str) else (v.get("status") if isinstance(v, dict) else None)  # noqa: E731
        return {"photos": n, "accepted": sum(1 for v in vals if stat(v) in ("accepted", "empty", "ok")),
                "rejected": sum(1 for v in vals if stat(v) == "rejected")}

    def status(self):
        weights = None
        try:
            weights = (self.er.health.status() or {}).get("model", {}).get("weights") if getattr(self.er, "health", None) else None
        except Exception:
            pass
        if not weights:
            det = getattr(self.er, "det", None)
            weights = getattr(det, "weights", None)
        cp = self.chart_path()
        return {"capture": {**self.cap, "counts": self.counts(), "targets": TARGETS, "default_target": DEFAULT_TARGET,
                            "classes": CLASSES, "every_s": EVERY_S},
                "job": {**self.job, "lines": list(self.lines)[-200:]},
                "labeled": self.labeled_summary(),
                "review": {"running": self.port_open(REVIEW_PORT), "port": REVIEW_PORT},
                "chart": cp.exists(), "chart_t": cp.stat().st_mtime if cp.exists() else 0,
                "model_weights": str(weights) if weights else None,
                "live": bool(getattr(self.er.live, "live", False)), "test_mode": self.test_mode}

    def thumbs(self, limit=48):
        imgs = self.labeled / "images"
        if not imgs.exists():
            return []
        files = sorted(imgs.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        out = []
        for p in files:
            boxes = []
            lt = self.labeled / "labels" / f"{p.stem}.txt"
            if lt.exists():
                for ln in lt.read_text().splitlines():
                    v = ln.split()
                    if len(v) == 5:
                        try:
                            boxes.append([int(v[0])] + [float(x) for x in v[1:]])
                        except ValueError:
                            pass
            out.append({"name": p.name, "boxes": boxes, "t": p.stat().st_mtime})
        return out


def setup(app, er, data=None):
    tr = Trainer(er, data)
    app["trainer"] = tr

    async def page(_):
        return web.FileResponse(ROOT / "web" / "train.html", headers={"Cache-Control": "no-cache"})

    async def status(_):
        return web.json_response(tr.status(), headers={"Cache-Control": "no-store"})

    async def body(request):
        try:
            return await request.json()
        except Exception:
            return {}

    async def cap_start(request):
        tr.start_capture((await body(request)).get("cls", ""))
        return web.json_response({"ok": True})

    async def cap_stop(_):
        tr.stop_capture()
        return web.json_response({"ok": True})

    async def autolabel(_):
        tr.stop_capture()
        if not tr.raw.exists() or not any(tr.raw.iterdir()):
            raise web.HTTPBadRequest(text="No photos yet - take some in step 1.")
        await tr.run("autolabel", tr.autolabel_cmd())
        return web.json_response({"ok": True})

    async def train(_):
        tr.stop_capture()
        await tr.run("train", tr.train_cmd(), tr.train_env())
        return web.json_response({"ok": True})

    async def cancel(_):
        tr.cancel()
        return web.json_response({"ok": True})

    async def review(_):
        await tr.start_review()
        return web.json_response({"ok": True, "running": tr.port_open(REVIEW_PORT), "port": REVIEW_PORT})

    async def thumbs(_):
        return web.json_response({"items": tr.thumbs(), "classes": CLASSES}, headers={"Cache-Control": "no-store"})

    async def img(request):
        name = request.match_info["name"]
        if not re.fullmatch(r"[\w.\-]+\.jpg", name):
            raise web.HTTPNotFound()
        p = tr.labeled / "images" / name
        if not p.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(p, headers={"Cache-Control": "max-age=60"})

    async def chart(_):
        p = tr.chart_path()
        if not p.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(p, headers={"Cache-Control": "no-store"})

    app.router.add_get("/train", page)
    app.router.add_get("/train/status.json", status)
    app.router.add_post("/train/capture/start", cap_start)
    app.router.add_post("/train/capture/stop", cap_stop)
    app.router.add_post("/train/autolabel", autolabel)
    app.router.add_post("/train/train", train)
    app.router.add_post("/train/cancel", cancel)
    app.router.add_post("/train/review/start", review)
    app.router.add_get("/train/thumbs.json", thumbs)
    app.router.add_get("/train/img/{name}", img)
    app.router.add_get("/train/chart.png", chart)
    return tr
