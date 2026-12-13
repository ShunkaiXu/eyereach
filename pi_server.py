#!/usr/bin/env python3
"""EyeReach Pi server: gimbal control + on-demand YOLO + MJPEG stream.

Run on the Pi inside ~/gimbal/.venv:
    cd ~/gimbal && .venv/bin/python pi_server.py [--config config.yaml] [--no-servo] [--no-yolo]

WebSocket (JSON) on ws_port, MJPEG on http://<pi>:stream_port/stream.
Servo protocol is the workshop one: scservo_sdk PortHandler + sms_sts.WritePosEx.
"""
import argparse
import asyncio
import base64
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import yaml
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

START_T = time.monotonic()


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("pi", {})
    return cfg


# ---------------------------------------------------------------- servos
class Gimbal:
    """Absolute pan/tilt in degrees relative to the calibrated centre (2048).

    point() only sets a target. A 50 Hz control thread moves a setpoint towards it with a
    speed + acceleration limit (smooth ease-in/ease-out) and streams it to the servos, so
    frequent small targets from the head/eye pointer give fluid motion instead of stop-start jumps.
    """

    def __init__(self, cfg, enabled=True):
        p = cfg["pi"]
        self.p = p
        self.pan_lim = cfg.get("pan_limits_deg", [-90, 90])
        self.tilt_lim = cfg.get("tilt_limits_deg", [-30, 30])
        self.tgt = [0.0, 0.0]        # target (deg)
        self.sp = [0.0, 0.0]         # current smoothed setpoint (deg)
        self.vel = [0.0, 0.0]        # setpoint velocity (deg/s)
        self.moving = False
        self.stopped_at = time.monotonic()
        self.mode = "pos"            # "pos" = go to target, "vel" = joystick (turn at a commanded speed)
        self.cmd_vel = [0.0, 0.0]
        self.cmd_t = 0.0
        self.lock = threading.Lock()
        self.serial_lock = threading.Lock()
        self.enabled = enabled
        self.port_ok = False         # serial port open (False = unplugged / ESP32 reset; retried)
        self.fail_count = 0          # consecutive failed servo writes
        self.errors = 0              # total servo write errors (for /health)
        self._next_open = 0.0
        self._last_err_log = 0.0
        self.port = None
        if enabled:
            from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts
            self.COMM_SUCCESS = COMM_SUCCESS
            self._PortHandler, self._sms_sts = PortHandler, sms_sts
            if not self._open_port():
                print("[servo] serial port not available yet - video keeps running, retrying every 2 s")
        self._last_written = [None, None]
        try:
            self._write_all(force=True)
        except Exception as e:
            self._serial_error(e)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- serial port (re)opening: a USB hiccup or ESP32 reset must not kill the server
    def _open_port(self):
        p = self.p
        dev = p.get("serial_port", "/dev/ttyUSB0")
        with self.serial_lock:
            try:
                if self.port is not None:
                    try:
                        self.port.closePort()
                    except Exception:
                        pass
                self.port = self._PortHandler(dev)
                self.packet = self._sms_sts(self.port)
                if not self.port.openPort():
                    raise RuntimeError(f"cannot open {dev}")
                if not self.port.setBaudRate(p.get("baudrate", 115200)):
                    raise RuntimeError("cannot set baudrate")
                self.port_ok, self.fail_count = True, 0
                self._last_written = [None, None]          # re-send the pose after a reopen
                print(f"[servo] serial port {dev} open")
                return True
            except Exception as e:
                self.port_ok = False
                self._next_open = time.monotonic() + 2.0
                now = time.monotonic()
                if now - self._last_err_log > 10:
                    self._last_err_log = now
                    print(f"[servo] serial open failed: {e}")
                return False

    def _serial_error(self, e):
        self.errors += 1
        now = time.monotonic()
        if now - self._last_err_log > 5:
            self._last_err_log = now
            print(f"[servo] write error ({self.errors} total): {e!r} - reopening the serial port")
        self.port_ok = False
        self._next_open = now + 0.5

    # compatibility with the rest of the server
    @property
    def pan_deg(self):
        return self.sp[0]

    @property
    def tilt_deg(self):
        return self.sp[1]

    @property
    def ready_at(self):
        """Monotonic time after which the camera is still (inf while moving)."""
        if self.moving:
            return float("inf")
        return self.stopped_at + self.p.get("settle_s", 0.3)

    def _steps(self, deg, sign):
        c = self.p.get("center_steps", 2048)
        s = int(round(c + sign * deg / self.p.get("deg_per_step", 360 / 4096)))
        return max(0, min(4095, s))

    def _write(self, sid, pos):
        if not self.enabled:
            return True
        if not self.port_ok:
            return False
        with self.serial_lock:
            res, err = self.packet.WritePosEx(sid, pos, self.p.get("track_speed", 3400),
                                              self.p.get("track_acc", 0))
        ok = res == self.COMM_SUCCESS and err == 0
        if ok:
            self.fail_count = 0
        else:
            self.fail_count += 1
            self.errors += 1
            # ~2 s of nothing but failed writes: the adapter is probably gone -> reopen it
            if self.fail_count >= 2 * self.p.get("control_hz", 50) * 2:
                self._serial_error(RuntimeError(f"{self.fail_count} failed writes in a row (res={res}, err={err})"))
        return ok

    def _write_all(self, force=False):
        if self.enabled and not self.port_ok:
            if time.monotonic() < self._next_open or not self._open_port():
                return
        ids = (self.p.get("pan_id", 1), self.p.get("tilt_id", 2))
        signs = (self.p.get("pan_sign", -1), self.p.get("tilt_sign", 1))
        for k in range(2):
            st = self._steps(self.sp[k], signs[k])
            if force or st != self._last_written[k]:
                if self._write(ids[k], st):
                    self._last_written[k] = st

    def _loop(self):
        hz = self.p.get("control_hz", 50)
        dt = 1.0 / hz
        vmax = (self.p.get("max_speed_deg_s", 120), self.p.get("max_speed_tilt_deg_s", 80))
        amax = self.p.get("max_accel_deg_s2", 400)
        k = self.p.get("follow_gain", 5.0)       # 1/s: how eagerly the setpoint chases the target
        nxt = time.monotonic()
        while self.running:
            with self.lock:
                moving = False
                if self.mode == "vel":
                    stale = time.monotonic() - self.cmd_t > 0.3          # safety: stop if commands stop
                    lims = (self.pan_lim, self.tilt_lim)
                    for i in range(2):
                        want = 0.0 if stale else max(-vmax[i], min(vmax[i], self.cmd_vel[i]))
                        dv = max(-amax * dt, min(amax * dt, want - self.vel[i]))
                        self.vel[i] += dv
                        self.sp[i] += self.vel[i] * dt
                        lo, hi = lims[i]
                        if self.sp[i] <= lo or self.sp[i] >= hi:
                            self.sp[i] = max(lo, min(hi, self.sp[i]))
                            self.vel[i] = 0.0
                        if abs(self.vel[i]) > 0.2:
                            moving = True
                        self.tgt[i] = self.sp[i]
                for i in range(2 if self.mode == "pos" else 0):
                    err = self.tgt[i] - self.sp[i]
                    want = max(-vmax[i], min(vmax[i], k * err))
                    # brake in time: never faster than what can stop within the remaining distance
                    brake = math.sqrt(2 * amax * abs(err)) if err else 0.0
                    want = max(-brake, min(brake, want))
                    dv = max(-amax * dt, min(amax * dt, want - self.vel[i]))
                    self.vel[i] += dv
                    self.sp[i] += self.vel[i] * dt
                    if abs(err) < 0.05 and abs(self.vel[i]) < 1.0:
                        self.sp[i], self.vel[i] = self.tgt[i], 0.0
                    else:
                        moving = True
                if self.moving and not moving:
                    self.stopped_at = time.monotonic()
                self.moving = moving
            try:
                self._write_all()
            except Exception as e:          # serial unplugged, ESP32 reset, ...: log + reopen
                self._serial_error(e)
            nxt += dt
            now_m = time.monotonic()
            if nxt < now_m - 0.5:           # fell far behind (e.g. a slow reopen): don't burst-catch-up
                nxt = now_m
            time.sleep(max(0.0, nxt - now_m))

    def set_velocity(self, pan_dps, tilt_dps):
        with self.lock:
            self.mode = "vel"
            self.cmd_vel = [float(pan_dps), float(tilt_dps)]
            self.cmd_t = time.monotonic()
            if abs(pan_dps) > 0.2 or abs(tilt_dps) > 0.2:
                self.moving = True

    def point(self, pan, tilt):
        pan = max(self.pan_lim[0], min(self.pan_lim[1], float(pan)))
        tilt = max(self.tilt_lim[0], min(self.tilt_lim[1], float(tilt)))
        with self.lock:
            self.mode = "pos"
            self.tgt = [pan, tilt]
            if abs(pan - self.sp[0]) > 0.05 or abs(tilt - self.sp[1]) > 0.05:
                self.moving = True
        return pan, tilt

    def close(self):
        self.running = False
        time.sleep(0.05)
        if self.enabled:
            try:
                self.port.closePort()
            except Exception:
                pass


# ---------------------------------------------------------------- camera
class Camera(threading.Thread):
    """Continuously grabs frames so the latest one is always fresh."""

    REOPEN_AFTER = 20        # failed reads in a row (~1 s) -> close and reopen the camera
    STALE_S = 3.0            # read() hanging this long (no new frame) -> reopen from the watchdog thread

    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.p = cfg["pi"]
        self.cap = None
        self.frame = None
        self.stamp = 0.0
        self.cond = threading.Condition()
        self.running = True
        self.reopens = 0
        self.fails = 0
        self._cap_lock = threading.Lock()
        if not self._open():
            print("[camera] cannot open camera yet - retrying in the background")
        threading.Thread(target=self._stale_watch, daemon=True).start()

    def _open(self):
        p = self.p
        with self._cap_lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
            cap = cv2.VideoCapture(p.get("camera_index", 0))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, p.get("frame_w", 640))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, p.get("frame_h", 480))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            self.fails = 0
            return cap.isOpened()

    def _reopen(self, why):
        self.reopens += 1
        print(f"[camera] {why} - reopening the camera (#{self.reopens})")
        time.sleep(0.5)
        if not self._open():
            print("[camera] reopen failed, will retry")
            time.sleep(1.5)

    def _stale_watch(self):
        """If cap.read() hangs (USB glitch), release it from here so read() returns and run() reopens."""
        grace_until = 0.0
        while self.running:
            time.sleep(1.0)
            now = time.monotonic()
            # fails == 0 means read() is hanging (failing reads are handled by run() itself)
            if self.stamp and now - self.stamp > self.STALE_S and now > grace_until and self.fails == 0 \
                    and self.cap is not None and self._cap_lock.acquire(timeout=0.5):
                try:
                    print("[camera] no frame for %.0f s - releasing the stuck camera" % (now - self.stamp))
                    self.cap.release()
                except Exception:
                    pass
                finally:
                    self._cap_lock.release()
                grace_until = now + 5.0              # give the reopen time before checking again

    def run(self):
        while self.running:
            try:
                cap = self.cap
                ok, f = cap.read() if cap is not None and cap.isOpened() else (False, None)
            except Exception as e:
                ok, f = False, None
                print("[camera] read error:", e)
            if not ok or f is None:
                self.fails += 1
                if self.fails >= self.REOPEN_AFTER:
                    self._reopen(f"{self.fails} failed reads")
                else:
                    time.sleep(0.05)
                continue
            self.fails = 0
            with self.cond:
                self.frame, self.stamp = f, time.monotonic()
                self.cond.notify_all()

    def frame_after(self, t, timeout=2.0):
        """Return a frame captured after monotonic time t."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while self.frame is None or self.stamp <= t:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(left)
            return None if self.frame is None else self.frame.copy()

    def latest(self):
        with self.cond:
            return None if self.frame is None else self.frame.copy()


# ---------------------------------------------------------------- detector
class Detector:
    """Runs one or more YOLO models (e.g. pretrained COCO + our trained model) and merges results."""

    def __init__(self, cfg, enabled=True):
        self.cfg = cfg
        self.models = []
        if enabled:
            from ultralytics import YOLO
            paths = cfg.get("model_path", "yolo11n.pt")
            for pth in ([paths] if isinstance(paths, str) else paths):
                m = YOLO(pth)
                self.models.append(m)
                print(f"[yolo] {pth}: {list(m.names.values())}")
        self.lock = threading.Lock()
        self.last = {"items": [], "t": 0.0}

    @staticmethod
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    def detect(self, frame, imgsz=None):
        h, w = frame.shape[:2]
        thr = self.cfg.get("conf_threshold", 0.45)
        ignore = set(self.cfg.get("ignore_classes") or [])
        allow = set(self.cfg.get("allow_classes") or [])
        half_diag = math.hypot(w, h) / 2
        found = []
        for model in self.models:
            with self.lock:
                res = model(frame, imgsz=imgsz or self.cfg["pi"].get("imgsz", 640), verbose=False, conf=thr)
            for b in res[0].boxes:
                conf = float(b.conf[0])
                cls = model.names[int(b.cls[0])]
                if conf < thr or cls in ignore or (allow and cls not in allow):
                    continue
                found.append({"cls": cls, "conf": round(conf, 3),
                              "box": [int(v) for v in b.xyxy[0].tolist()]})
        # Same object seen by two models (e.g. 'bottle' and 'water_bottle'): keep the most confident.
        items = []
        for f in sorted(found, key=lambda d: -d["conf"]):
            if all(self.iou(f["box"], k["box"]) < 0.6 for k in items):
                x1, y1, x2, y2 = f["box"]
                f["center_dist"] = round(math.hypot((x1 + x2) / 2 - w / 2, (y1 + y2) / 2 - h / 2) / half_diag, 3)
                items.append(f)
        items.sort(key=lambda d: d["center_dist"])
        self.last = {"items": items, "t": time.monotonic()}
        return {"type": "detections", "frame_w": w, "frame_h": h, "items": items}


class LiveDetector(threading.Thread):
    """Runs YOLO continuously on the newest frame, reports what it sees, and can lock onto one object:
    keeps it centred (the workshop tracker's centring idea) and reports when it has been taken away."""

    def __init__(self, cfg, cam, det, gimbal, push):
        super().__init__(daemon=True)
        self.cfg, self.cam, self.det, self.gimbal, self.push = cfg, cam, det, gimbal, push
        self.on = False
        self.paused = False          # during a room scan
        self.lock_cls, self.lock_seen, self.lock_last = None, False, 0.0

    def set_lock(self, classes):
        self.lock_cls = set(classes) if classes else None
        self.lock_seen, self.lock_last = False, time.monotonic()

    def run(self):
        p = self.cfg["pi"]
        hfov = p.get("hfov_deg", 49)
        period = 1.0 / p.get("live_fps", 6)
        while True:
            t0 = time.monotonic()
            if not self.on or self.paused:
                time.sleep(0.1)
                continue
            frame = self.cam.latest()
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                out = self.det.detect(frame, imgsz=p.get("live_imgsz", 416))
            except Exception as e:      # keep the thread alive
                print("[live] detect error:", repr(e))
                time.sleep(0.5)
                continue
            w, h = out["frame_w"], out["frame_h"]
            msg = {"type": "live", "pan_deg": round(self.gimbal.pan_deg, 2), "tilt_deg": round(self.gimbal.tilt_deg, 2),
                   "frame_w": w, "frame_h": h, "hfov_deg": hfov, "items": out["items"], "locked": None}
            if self.lock_cls:
                cands = [it for it in out["items"] if it["cls"] in self.lock_cls]
                now = time.monotonic()
                if cands:
                    it = min(cands, key=lambda d: d["center_dist"])
                    x1, y1, x2, y2 = it["box"]
                    ex, ey = (x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5
                    vfov = hfov * h / w
                    if abs(ex) > 0.04 or abs(ey) > 0.05:       # small deadzone, then gently re-centre
                        k = p.get("lock_gain", 0.5)
                        self.gimbal.point(self.gimbal.pan_deg + k * ex * hfov, self.gimbal.tilt_deg - k * ey * vfov)
                    self.lock_seen, self.lock_last = True, now
                    msg["locked"] = it
                elif self.lock_seen and now - self.lock_last > p.get("lock_lost_s", 5.0):
                    self.push({"type": "lock_lost"})            # someone picked it up and took it away
                    self.lock_cls = None
            self.push(msg)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


def draw(frame, det, gimbal):
    h, w = frame.shape[:2]
    if time.monotonic() - det.last["t"] < 6.0:
        for i, it in enumerate(det.last["items"]):
            x1, y1, x2, y2 = it["box"]
            col = (90, 210, 110)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            label = f"{it['cls']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), col, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------- MJPEG
class StreamEncoder(threading.Thread):
    """Encode each new camera frame ONCE; every viewer gets the same JPEG (saves CPU on the Pi)."""

    def __init__(self, cfg, cam, det, gimbal):
        super().__init__(daemon=True)
        p = cfg["pi"]
        self.cam, self.det, self.gimbal = cam, det, gimbal
        self.fps, self.sw = p.get("stream_fps", 15), p.get("stream_width", 640)
        self.q = [int(cv2.IMWRITE_JPEG_QUALITY), p.get("jpeg_quality", 60)]
        self.jpg, self.seq, self.t = None, 0, 0.0
        self.cond = threading.Condition()

    def run(self):
        while True:
            try:
                self._run()
            except Exception as e:      # never let the shared encoder die
                print("[mjpeg] encoder error:", repr(e))
                time.sleep(0.2)

    def _run(self):
        last_stamp = 0.0
        while True:
            t0 = time.monotonic()
            with self.cam.cond:
                f, stamp = self.cam.frame, self.cam.stamp
            if f is not None and stamp != last_stamp:
                last_stamp = stamp
                if f.shape[1] > self.sw:
                    f = cv2.resize(f, (self.sw, int(f.shape[0] * self.sw / f.shape[1])), interpolation=cv2.INTER_AREA)
                else:
                    f = f.copy()
                ok, jpg = cv2.imencode(".jpg", draw(f, self.det, self.gimbal), self.q)
                if ok:
                    with self.cond:
                        self.jpg, self.seq, self.t = jpg.tobytes(), self.seq + 1, time.monotonic()
                        self.cond.notify_all()
            time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - t0)))

    def wait_new(self, seq, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout)
            return self.jpg, self.seq


def start_mjpeg(cfg, cam, det, gimbal):
    p = cfg["pi"]
    enc = StreamEncoder(cfg, cam, det, gimbal)
    enc.start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/health"):        # for the watchdogs: is the camera/servo alive?
                now = time.monotonic()
                body = json.dumps({
                    "ok": True, "uptime_s": round(now - START_T, 1),
                    "camera_age_s": round(now - cam.stamp, 2) if cam.stamp else None,
                    "camera_reopens": cam.reopens, "stream_seq": enc.seq,
                    "servo_port_ok": bool(gimbal.port_ok or not gimbal.enabled), "servo_errors": gimbal.errors,
                    "pan_deg": round(gimbal.pan_deg, 2), "tilt_deg": round(gimbal.tilt_deg, 2)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if not self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b'<html><body style="margin:0;background:#000">'
                                 b'<img src="/stream" style="width:100%"></body></html>')
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            # Small send buffer: on a slow link, frames are dropped instead of queued (no seconds of lag).
            try:
                import socket
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, p.get("stream_sndbuf", 32768))
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            # a new viewer gets the current frame at once - unless it is stale (frozen camera)
            seq = -1 if time.monotonic() - enc.t < 1.0 else enc.seq
            try:
                while True:
                    prev = seq
                    jpg, seq = enc.wait_new(seq)
                    if jpg is not None and seq != prev:   # only new frames: a frozen camera shows as a stall
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception as e:
                print("[mjpeg] viewer dropped:", repr(e))

    srv = ThreadingHTTPServer(("0.0.0.0", cfg.get("stream_port", 8080)), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[mjpeg] http://0.0.0.0:{cfg.get('stream_port', 8080)}/stream")


# ---------------------------------------------------------------- websocket
async def main_async(cfg, gimbal, cam, det):
    loop = asyncio.get_running_loop()
    clients = set()

    async def _broadcast(text):
        for c in list(clients):
            try:
                await c.send(text)
            except Exception:
                clients.discard(c)

    def push(msg):          # called from the live detector thread
        asyncio.run_coroutine_threadsafe(_broadcast(json.dumps(msg)), loop)

    live = LiveDetector(cfg, cam, det, gimbal, push)
    live.start()

    async def settled(timeout=8.0):
        """Wait until the gimbal has stopped and settled; return that time."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            r = gimbal.ready_at
            if r != float("inf") and time.monotonic() >= r:
                return r
            await asyncio.sleep(0.02)
        return time.monotonic()

    async def detect_at(pan, tilt):
        pan, tilt = gimbal.point(pan, tilt)
        await asyncio.sleep(0.03)
        t_ready = await settled()
        frame = await loop.run_in_executor(None, cam.frame_after, t_ready)
        if frame is None:
            raise RuntimeError("no camera frame")
        out = await loop.run_in_executor(None, det.detect, frame)
        out["_frame"] = frame
        return pan, tilt, out

    async def do_scan(ws, msg):
        """Sweep the room, return every object with its absolute pan/tilt angle."""
        p = cfg["pi"]
        hfov = p.get("hfov_deg", 62.0)
        lo, hi = cfg.get("pan_limits_deg", [-90, 90])
        step = msg.get("step_deg", hfov * p.get("scan_step_frac", 0.7))     # 0.7 = 30% overlap side to side
        n = max(1, int(math.ceil((hi - lo) / step)))
        pans = [lo + i * (hi - lo) / n for i in range(n + 1)]
        tilts = msg.get("tilts", p.get("scan_tilts", [0]))
        # Start at the nearer end so the first move is short.
        if abs(pans[-1] - gimbal.pan_deg) < abs(pans[0] - gimbal.pan_deg):
            pans.reverse()
        found = []
        for ti, tilt in enumerate(tilts):
            row = pans if ti % 2 == 0 else list(reversed(pans))
            for pan in row:
                pan, tilt_r, out = await detect_at(pan, tilt)
                w, h = out["frame_w"], out["frame_h"]
                vfov = hfov * h / w
                for it in out["items"]:
                    x1, y1, x2, y2 = it["box"]
                    a_pan = pan + ((x1 + x2) / 2 / w - 0.5) * hfov
                    a_tilt = tilt_r - ((y1 + y2) / 2 / h - 0.5) * vfov
                    found.append({"cls": it["cls"], "conf": it["conf"], "pan_deg": round(a_pan, 1),
                                  "tilt_deg": round(a_tilt, 1), "center_dist": it["center_dist"]})
                prog = {"type": "scan_progress", "pan_deg": round(pan, 2), "tilt_deg": round(tilt_r, 2),
                        "n_found": len(found), "frame_w": w, "frame_h": h, "hfov_deg": hfov,
                        "items": out["items"]}
                if msg.get("frames"):     # the Mac stitches these into one room picture
                    ok, jpg = cv2.imencode(".jpg", out["_frame"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        prog["jpeg_b64"] = base64.b64encode(jpg.tobytes()).decode()
                await ws.send(json.dumps(prog))
        # Merge duplicates seen from neighbouring stops: keep the most central view.
        merged = []
        for f in sorted(found, key=lambda d: d["center_dist"]):
            if not any(m["cls"] == f["cls"] and abs(m["pan_deg"] - f["pan_deg"]) < 20
                       and abs(m["tilt_deg"] - f["tilt_deg"]) < 20 for m in merged):
                merged.append(f)
        merged.sort(key=lambda d: d["pan_deg"])
        print("[scan]", [(m["cls"], m["pan_deg"]) for m in merged])
        return {"type": "scan_result", "objects": merged}

    async def handler(ws):
        print("[ws] client connected", ws.remote_address)
        clients.add(ws)
        try:
            async for raw in ws:
                t = None
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        raise ValueError("message must be a JSON object")
                    t = msg.get("type")
                    if t == "point":
                        if not msg.get("keep_lock"):
                            live.set_lock(None)
                        pan, tilt = gimbal.point(msg.get("pan_deg", 0), msg.get("tilt_deg", 0))
                        if msg.get("ack", True):
                            await ws.send(json.dumps({"type": "pose", "pan_deg": pan, "tilt_deg": tilt}))
                    elif t == "velocity":
                        gimbal.set_velocity(msg.get("pan_dps", 0), msg.get("tilt_dps", 0))
                        now_m = time.monotonic()
                        if now_m - getattr(ws, "_pose_t", 0) > 0.1:      # report the pose ~10 Hz
                            ws._pose_t = now_m
                            await ws.send(json.dumps({"type": "pose", "pan_deg": round(gimbal.pan_deg, 2),
                                                      "tilt_deg": round(gimbal.tilt_deg, 2)}))
                    elif t == "center":
                        live.set_lock(None)
                        pan, tilt = gimbal.point(0, 0)
                        await ws.send(json.dumps({"type": "pose", "pan_deg": pan, "tilt_deg": tilt}))
                    elif t == "detect":
                        t_ready = await settled()
                        frame = await loop.run_in_executor(None, cam.frame_after, t_ready)
                        if frame is None:
                            raise RuntimeError("no camera frame")
                        out = await loop.run_in_executor(None, det.detect, frame)
                        print("[detect]", [(i["cls"], i["conf"]) for i in out["items"]])
                        await ws.send(json.dumps(out))
                    elif t == "scan":
                        live.paused = True
                        try:
                            await ws.send(json.dumps(await do_scan(ws, msg)))
                        finally:
                            live.paused = False
                    elif t == "live":
                        live.on = bool(msg.get("on", True))
                    elif t == "lock":
                        live.on = True
                        live.set_lock(msg.get("classes"))
                    elif t == "unlock":
                        live.set_lock(None)
                    elif t == "get_frame":
                        t_ready = await settled()
                        frame = await loop.run_in_executor(None, cam.frame_after, t_ready)
                        if frame is None:
                            raise RuntimeError("no camera frame")
                        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        await ws.send(json.dumps({"type": "frame",
                                                  "jpeg_b64": base64.b64encode(jpg.tobytes()).decode()}))
                    elif t == "ping":
                        await ws.send(json.dumps({"type": "pong", "t": msg.get("t")}))
                    else:
                        raise ValueError(f"unknown type {t!r}")
                except ConnectionClosed:
                    raise
                except Exception as e:  # report, keep the connection alive
                    print(f"[ws] error handling {str(raw)[:80]!r}: {e!r}")
                    try:
                        await ws.send(json.dumps({"type": "error", "message": str(e) or type(e).__name__,
                                                  "request": t if isinstance(t, str) else None}))
                    except Exception:
                        pass
        except ConnectionClosed as e:
            print(f"[ws] connection closed: {e}")
        except Exception as e:
            print(f"[ws] handler error: {e!r}")
        finally:
            clients.discard(ws)
            print("[ws] client disconnected")

    async with serve(handler, "0.0.0.0", cfg.get("ws_port", 8765), max_size=None):
        print(f"[ws] listening on :{cfg.get('ws_port', 8765)}")
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-servo", action="store_true", help="run without the ESP32/servos")
    ap.add_argument("--no-yolo", action="store_true", help="skip loading YOLO")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gimbal = Gimbal(cfg, enabled=not args.no_servo)
    # Recognition now runs on the Mac; the Pi only streams and moves the gimbal (pi.detect: false).
    det = Detector(cfg, enabled=not args.no_yolo and cfg["pi"].get("detect", True))
    cam = Camera(cfg)
    cam.start()
    start_mjpeg(cfg, cam, det, gimbal)
    try:
        asyncio.run(main_async(cfg, gimbal, cam, det))
    except KeyboardInterrupt:
        pass
    finally:
        cam.running = False
        try:
            gimbal.point(0, 0)
            time.sleep(1.5)
        except Exception:
            pass
        gimbal.close()
        print("bye")


if __name__ == "__main__":
    main()
