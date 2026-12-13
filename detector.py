"""Main object detector, running on the Mac (the Pi only streams video and moves the gimbal).

Uses our own trained YOLO model (config `detector.model_path`, e.g. best.pt from ModelScope; also
`training/eyereach.pt`) and falls back to the pretrained COCO yolo11n.pt until one exists. The weights file is
watched: when it appears or is replaced (new mtime) the model is reloaded on the next detect() call, without
restarting the server (checked at most every 2 s; a failed load keeps the old model).

Results use the same format as the old Pi detector:
    {"cls", "conf", "box": [x1, y1, x2, y2], "center_dist"}   (center_dist: 0 = frame centre, 1 = corner)
"""
import math
import os
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = [HERE, os.path.join(HERE, "models"), os.path.join(HERE, "training"), os.path.join(HERE, "training", "weights")]
EXTRA_CANDIDATES = [os.path.join("training", "eyereach.pt")]   # also picked up if present (after model_path)
RELOAD_CHECK_S = 2.0          # look at the weights file at most this often
SETTLE_S = 1.0                # a file modified less than this long ago may still be being written


def find_weights(name):
    if os.path.isabs(name) and os.path.exists(name):
        return name
    for d in SEARCH:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        d = cfg.get("detector", {})
        self.thr = float(d.get("conf_threshold", cfg.get("conf_threshold", 0.45)))
        self.imgsz = int(d.get("imgsz", 640))
        self.allow = set(cfg.get("allow_classes") or [])
        self.ignore = set(cfg.get("ignore_classes") or [])
        self.lock = threading.Lock()
        self.model, self.weights, self.names = None, None, {}
        self.path, self.mtime, self.loaded_at, self.version = None, None, None, 0
        self.device = d.get("device")
        self.main = d.get("model_path", "best.pt")
        self.fallback = d.get("fallback", "yolo11n.pt")
        self.extra = list(d.get("extra_weights", EXTRA_CANDIDATES) or [])
        self.watch = bool(d.get("watch_weights", True))
        self._last_check = 0.0
        self._bad = None                       # (path, mtime) that failed to load: don't retry until it changes
        path = self._primary()
        if path is None:
            print(f"[detector] {self.main} not found yet, using {self.fallback} (pretrained COCO)")
            path = find_weights(self.fallback) or self.fallback      # ultralytics downloads yolo11n.pt if missing
        self._load(path)

    # ------------------------------------------------------------------ weights
    def _primary(self):
        """Our own trained weights, if any are on disk (model_path first, then the extra candidates)."""
        for name in [self.main] + self.extra:
            p = find_weights(name) if name else None
            if p:
                return p
        return None

    def _load(self, path):
        from ultralytics import YOLO
        import numpy as np
        if self.device is None:
            try:
                import torch
                self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        t = time.time()
        model = YOLO(path)
        model(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, device=self.device, verbose=False)  # warm-up
        # swap only after it loaded and ran
        self.model, self.path, self.mtime = model, path, _mtime(path)
        self.weights = os.path.basename(path)
        self.names = dict(model.names)
        self.loaded_at = time.time()
        self.version += 1
        print(f"[detector] {self.weights} on {self.device}, {len(self.names)} classes, "
              f"load+warm-up {time.time() - t:.1f}s")

    def _maybe_reload(self):
        """Hot-swap: reload when our own weights appear or change. Call with self.lock held."""
        if not self.watch:
            return
        now = time.time()
        if now - self._last_check < RELOAD_CHECK_S:
            return
        self._last_check = now
        path = self._primary()
        if path is None:
            return                              # nothing new: keep whatever is loaded
        mt = _mtime(path)
        if mt is None or (path == self.path and mt == self.mtime) or self._bad == (path, mt):
            return
        if now - mt < SETTLE_S:
            return                              # still being copied; look again next time
        try:
            print(f"[detector] new weights {path} (mtime {time.strftime('%H:%M:%S', time.localtime(mt))}), reloading")
            self._load(path)
        except Exception as e:                  # keep the old model
            self._bad = (path, mt)
            print(f"[detector] reload of {path} failed, keeping {self.weights}: {e}")

    def check_reload(self):
        """Force a weights check now (normally done inside detect())."""
        with self.lock:
            self._last_check = 0.0
            self._maybe_reload()

    def info(self):
        return {"weights": self.weights, "path": self.path, "device": self.device,
                "classes": list(self.names.values()), "loaded_at": self.loaded_at, "version": self.version}

    # ------------------------------------------------------------------ inference
    def detect(self, frame, imgsz=None, conf=None, filter=True):
        """conf: run threshold (default detector.conf_threshold). filter=False returns every class
        (no allow/ignore lists) - used for per-class thresholds and personal-item region proposals."""
        h, w = frame.shape[:2]
        with self.lock:
            self._maybe_reload()
            names = self.names
            res = self.model(frame, imgsz=imgsz or self.imgsz, conf=self.thr if conf is None else conf,
                             device=self.device, verbose=False)
        half_diag = math.hypot(w, h) / 2
        items = []
        boxes = res[0].boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                cls = names[int(k)]
                if filter and (cls in self.ignore or (self.allow and cls not in self.allow)):
                    continue
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                items.append({"cls": cls, "conf": round(float(c), 3), "box": [x1, y1, x2, y2],
                              "center_dist": round(math.hypot((x1 + x2) / 2 - w / 2, (y1 + y2) / 2 - h / 2) / half_diag, 3)})
        items.sort(key=lambda d: d["center_dist"])
        return {"frame_w": w, "frame_h": h, "items": items}
