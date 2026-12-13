"""Open-vocabulary "what's in this room" suggestions for the caregiver setup sweep.

Not real-time: run it on a handful of sweep frames and show the caregiver the list of
suggested objects.  Backends, tried in order (first that works wins):

  1. YOLOE text-prompt   (yoloe-26s-seg.pt + MobileCLIP2 text encoder mobileclip2_b.ts,
                          or yoloe-11s-seg.pt + mobileclip_blt.ts)
  2. YOLO-World v2       (yolov8s-worldv2.pt + CLIP ViT-B/32 text encoder)
  3. YOLOE prompt-free   (yoloe-26s-seg-pf.pt / yoloe-11s-seg-pf.pt, built-in ~4.6k-word vocabulary, filtered)

Weights live in ./models.  Text embeddings for a vocabulary are computed once and cached
in ./models/*.npz, so after the first run no text encoder (and no network) is needed.

    d = Discovery()
    for det in d.detect(frame_bgr):
        print(det["name"], det["conf"], det["box"])
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# Text-prompt YOLOE checkpoints, in preference order.  Each needs its own text encoder once
# (only to build the vocabulary embeddings, which are then cached):
#   yoloe-26s-seg.pt -> mobileclip2_b.ts  (254 MB)     yoloe-11s-seg.pt -> mobileclip_blt.ts (600 MB)
YOLOE_WEIGHTS = ("yoloe-26s-seg.pt", "yoloe-11s-seg.pt")   # a checkpoint whose cache/encoder is
                                                           # already on disk is always used first
YOLOE_PF_WEIGHTS = ("yoloe-11s-seg-pf.pt", "yoloe-26s-seg-pf.pt")   # prompt-free fallback
YOLOWORLD_WEIGHTS = "yolov8s-worldv2.pt"
# Last resort "coco": a closed-set COCO YOLO11 (no text encoder needed), names mapped to room words.
COCO_WEIGHTS = ("yolo11s.pt", "yolo11n.pt", "yolo11m.pt", "yolo11x.pt")
COCO_SEARCH_DIRS = (MODELS_DIR, ROOT / "training" / "weights")
BACKENDS = ("yoloe", "yoloworld", "yoloe-pf", "coco")
ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# Downloads are OFF by default (the robot video shares a phone hotspot): missing weights ->
# that backend is skipped.  Enable with EYEREACH_ALLOW_DOWNLOAD=1 or fetch explicitly:
#   .venv/bin/python discovery.py --download yoloe26
ALLOW_DOWNLOAD = os.environ.get("EYEREACH_ALLOW_DOWNLOAD", "") == "1"

ROOM_VOCAB = [
    "teddy bear", "stuffed animal", "toy",
    "window", "door", "curtain", "lamp", "ceiling light", "light switch", "television",
    "remote control", "wardrobe", "bed", "pillow", "blanket", "chair", "table",
    "bedside table", "tray", "cup", "mug", "water bottle", "glass", "phone", "tablet",
    "laptop", "book", "glasses", "tissue box", "plant", "clock", "picture frame", "mirror",
    "fan", "air conditioner", "sink", "trash can", "medicine bottle", "call button",
    "wheelchair", "walker", "towel", "bag", "person", "shoes", "radiator", "drawer",
]

# Extra words accepted from the prompt-free model's built-in vocabulary.
_PF_EXTRA = {
    "armchair", "sofa", "couch", "stool", "desk", "nightstand", "cabinet", "shelf",
    "bookshelf", "closet", "blind", "window blind", "duvet", "quilt", "bedding", "cushion",
    "lampshade", "floor lamp", "table lamp", "ceiling", "chandelier", "switch", "socket",
    "tv", "monitor", "screen", "computer", "keyboard", "mobile phone", "cellphone",
    "smartphone", "headphones", "bottle", "pill bottle", "pill", "medicine", "jar", "bowl",
    "plate", "spoon", "fork", "kettle", "thermos", "flower", "flower pot", "vase",
    "houseplant", "potted plant", "photo frame", "painting", "poster", "wall clock",
    "alarm clock", "electric fan", "heater", "basin", "faucet", "tap", "bin", "wastebasket",
    "trash", "garbage can", "crutch", "cane", "walking stick", "hospital bed", "backpack",
    "handbag", "suitcase", "eyeglasses", "sunglasses", "tissue", "paper towel", "newspaper",
    "magazine", "notebook", "pen", "slipper", "shoe", "sneaker", "hat", "coat", "jacket",
    "hanger", "box", "basket", "toy", "teddy bear", "stuffed animal", "calendar", "whiteboard",
    "person", "man", "woman", "glass", "wine glass", "drinking glass", "water glass",
}


# COCO class -> room-vocabulary word (only used by the "coco" fallback backend)
COCO_TO_ROOM = {
    "person": "person", "chair": "chair", "couch": "sofa", "bed": "bed", "dining table": "table",
    "tv": "television", "laptop": "laptop", "remote": "remote control", "cell phone": "phone",
    "book": "book", "clock": "clock", "vase": "vase", "potted plant": "plant", "cup": "cup",
    "bottle": "water bottle", "wine glass": "glass", "bowl": "bowl", "sink": "sink",
    "handbag": "bag", "backpack": "bag", "suitcase": "bag", "teddy bear": "teddy bear",
    "toilet": "toilet", "refrigerator": "refrigerator", "microwave": "microwave",
    "keyboard": "keyboard", "mouse": "mouse", "scissors": "scissors", "umbrella": "umbrella",
    "tie": "tie", "toothbrush": "toothbrush", "hair drier": "hair dryer",
}


class DiscoveryUnavailableError(RuntimeError):
    """No detector backend could be loaded (weights missing and downloads disabled)."""


def _pick_device(device: str | None) -> str:
    if device:
        return device
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _weights(name: str) -> str:
    """Local path in MODELS_DIR; downloads (rate-limited) from the Ultralytics GitHub release if missing."""
    p = MODELS_DIR / name
    if not p.is_file():
        if not ALLOW_DOWNLOAD:
            raise FileNotFoundError(f"{p.name} not in models/ and downloads are disabled")
        from personal import _download  # rate-limited (DOWNLOAD_RATE_LIMIT), resumable
        print(f"[discovery] downloading {name} (rate-limited)")
        _download(f"{ASSETS_URL}/{name}", p)
    return str(p)


def _vocab_key(names: list[str]) -> str:
    return hashlib.sha1("\n".join(names).encode()).hexdigest()[:10]


class Discovery:
    """Open-vocabulary detector for room-setup suggestions.  Lazy: nothing is loaded until
    the first detect() / load() call.  Thread-safe (calls are serialised by a lock)."""

    def __init__(self, vocab: list[str] | None = None, conf: float = 0.25,
                 device: str | None = None, backends: tuple[str, ...] = BACKENDS,
                 imgsz: int = 640):
        names = vocab if vocab is not None else ROOM_VOCAB
        self.vocab = list(dict.fromkeys(n.strip().lower() for n in names if n.strip()))
        self.conf = float(conf)
        self.device = _pick_device(device)
        self.backends = tuple(backends)
        self.imgsz = imgsz
        self.backend: str | None = None   # which backend actually loaded
        self.weights: str | None = None   # which checkpoint file it uses
        self.load_errors: dict[str, str] = {}
        self._model = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    def load(self):
        with self._lock:
            return self._ensure()

    def _ensure(self):
        if self._model is not None:
            return self._model
        for b in self.backends:
            try:
                self._model = getattr(self, "_load_" + b.replace("-", "_"))()
                self.backend = b
                return self._model
            except Exception as e:  # noqa: BLE001
                self.load_errors[b] = f"{type(e).__name__}: {e}"
                print(f"[discovery] backend {b} unavailable: {self.load_errors[b]}")
        raise DiscoveryUnavailableError(
            "No detector backend could be loaded (weights missing?). Fetch with "
            "'.venv/bin/python discovery.py --download yoloe26'. Details: " + str(self.load_errors))

    def _load_yoloe(self):
        from ultralytics import YOLOE

        def text_encoder_for(stem: str) -> str:
            return "mobileclip_blt.ts" if stem.startswith("yoloe-11") or stem.startswith("yoloe-v8") \
                else "mobileclip2_b.ts"

        def cache_for(w: str) -> Path:
            return MODELS_DIR / f"{Path(w).stem}_vocab_{_vocab_key(self.vocab)}.npz"

        # prefer a checkpoint that is fully usable offline, then try downloading in order
        ready = [w for w in YOLOE_WEIGHTS if (MODELS_DIR / w).is_file() and (
            cache_for(w).is_file() or (MODELS_DIR / text_encoder_for(Path(w).stem)).is_file())]
        errors = []
        for w in ready + [w for w in YOLOE_WEIGHTS if w not in ready]:
            try:
                return self._load_yoloe_one(YOLOE, w, cache_for(w), text_encoder_for(Path(w).stem))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{w}: {type(e).__name__}: {e}")
        raise RuntimeError("; ".join(errors))

    def _load_yoloe_one(self, YOLOE, weights: str, cache: Path, ts_name: str):
        import torch
        model = YOLOE(_weights(weights))
        if cache.is_file():
            model.load_prompt_embeddings(cache)
        else:
            from ultralytics.nn.text_model import MobileCLIPTS
            ts_path = _weights(ts_name)
            dev = next(model.model.parameters()).device
            model.model.clip_model = MobileCLIPTS(dev, weight=ts_path)
            pe = model.model.get_text_pe(self.vocab, cache_clip_model=True)
            model.model.clip_model = None  # free the text encoder (hundreds of MB)
            model.set_classes(self.vocab, pe)
            model.save_prompt_embeddings(cache)
            del pe
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        self.weights = weights
        return model

    def _load_yoloworld(self):
        import torch
        from ultralytics import YOLOWorld
        model = YOLOWorld(_weights(YOLOWORLD_WEIGHTS))
        self.weights = YOLOWORLD_WEIGHTS
        cache = MODELS_DIR / f"{Path(YOLOWORLD_WEIGHTS).stem}_vocab_{_vocab_key(self.vocab)}.npz"
        if cache.is_file():
            feats = torch.from_numpy(np.load(cache)["embeddings"])
        else:
            feats = self._clip_text_feats_openclip(self.vocab)  # reuse personal.py's CLIP weights
            if feats is None:
                if not ALLOW_DOWNLOAD:
                    raise FileNotFoundError("CLIP ViT-B/32 text weights not in models/ "
                                            "(run personal.py --download) and downloads are disabled")
                model.set_classes(self.vocab)  # ultralytics path (downloads CLIP ViT-B/32 to ~/.cache/clip)
                feats = model.model.txt_feats.detach().cpu()
            np.savez_compressed(cache, embeddings=feats.float().numpy(),
                                names=np.asarray(self.vocab, dtype=np.str_))
        model.model.txt_feats = feats.float()
        model.model.model[-1].nc = len(self.vocab)
        model.model.names = list(self.vocab)
        model.predictor = None
        return model

    @staticmethod
    def _clip_text_feats_openclip(names: list[str]):
        """YOLO-World uses OpenAI CLIP ViT-B/32 text features; the same weights may already be
        in models/ for personal.py, so try those before downloading another copy."""
        try:
            import open_clip
            import torch
            from personal import CLIP_CANDIDATES
            cand = next(c for c in CLIP_CANDIDATES if c["id"].endswith(":openai"))
            f = MODELS_DIR / cand["dir"] / cand["file"]
            if not f.is_file():
                return None
            m = open_clip.create_model(cand["arch"], pretrained=str(f)).eval()
            tok = open_clip.get_tokenizer(cand["arch"])
            with torch.inference_mode():
                t = m.encode_text(tok(names))
                t = torch.nn.functional.normalize(t.float(), dim=-1)
            return t.reshape(1, len(names), -1)
        except Exception:  # noqa: BLE001
            return None

    def _load_yoloe_pf(self):
        from ultralytics import YOLOE
        errors = []
        order = [w for w in YOLOE_PF_WEIGHTS if (MODELS_DIR / w).is_file()]
        for w in order + [w for w in YOLOE_PF_WEIGHTS if w not in order]:
            try:
                model = YOLOE(_weights(w))
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{w}: {e}")
        else:
            raise RuntimeError("; ".join(errors))
        allowed = set(self.vocab) | _PF_EXTRA
        names = model.names.values() if isinstance(model.names, dict) else model.names
        self._pf_keep = {n for n in names if n.lower() in allowed}
        self.weights = w
        return model

    def _load_coco(self):
        from ultralytics import YOLO
        for w in COCO_WEIGHTS:
            for d in COCO_SEARCH_DIRS:
                if (d / w).is_file():
                    model = YOLO(str(d / w))
                    self.weights = str(d / w)
                    return model
        raise FileNotFoundError(f"none of {COCO_WEIGHTS} in {[str(d) for d in COCO_SEARCH_DIRS]}")

    # ------------------------------------------------------------------ inference
    def detect(self, img_bgr: np.ndarray) -> list[dict]:
        """Detect vocabulary objects in one BGR image.
        Returns [{"name", "conf", "box": [x1, y1, x2, y2]}] sorted by confidence (pixels, ints)."""
        with self._lock:
            model = self._ensure()
            r = model.predict(img_bgr, conf=self.conf, device=self.device, imgsz=self.imgsz,
                              verbose=False, retina_masks=False)[0]
            out = []
            if r.boxes is None or not len(r.boxes):
                return out
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, confs, cls):
                name = r.names[int(k)]
                if self.backend == "yoloe-pf" and name not in self._pf_keep:
                    continue
                if self.backend == "coco":
                    if name not in COCO_TO_ROOM:
                        continue
                    name = COCO_TO_ROOM[name]
                out.append({"name": name, "conf": round(float(c), 3),
                            "box": [int(round(v)) for v in b]})
            out.sort(key=lambda d: -d["conf"])
            return out

    def summarize(self, images: list[np.ndarray]) -> list[dict]:
        """Run detect() over several sweep frames and merge into one suggestion list:
        [{"name", "count", "max_conf"}] sorted by max_conf.  (count = frames it was seen in)"""
        agg: dict[str, dict] = {}
        for img in images:
            seen = {}
            for d in self.detect(img):
                seen[d["name"]] = max(seen.get(d["name"], 0.0), d["conf"])
            for n, c in seen.items():
                a = agg.setdefault(n, {"name": n, "count": 0, "max_conf": 0.0})
                a["count"] += 1
                a["max_conf"] = max(a["max_conf"], c)
        return sorted(agg.values(), key=lambda a: -a["max_conf"])


DOWNLOAD_SETS = {   # name -> files from the Ultralytics v8.4.0 release (approx. sizes)
    "yoloe26": ["yoloe-26s-seg.pt", "mobileclip2_b.ts"],     # 31 MB + 254 MB
    "yoloe11": ["yoloe-11s-seg.pt", "mobileclip_blt.ts"],    # 28 MB + 600 MB
    "world": ["yolov8s-worldv2.pt"],                         # 26 MB (+ CLIP from personal.py)
    "pf": ["yoloe-11s-seg-pf.pt"],                           # ~30 MB, no text encoder
}

if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="EyeReach discovery model tools")
    ap.add_argument("--download", choices=sorted(DOWNLOAD_SETS), default=None,
                    help="fetch weights into models/ (rate-limited, resumable), then build the "
                         "vocabulary embedding cache so later runs are offline")
    ap.add_argument("--rate", type=float, default=None, help="download cap in KB/s (0 = unlimited)")
    a = ap.parse_args()
    if a.download:
        import personal
        if a.rate is not None:
            personal.DOWNLOAD_RATE_LIMIT = a.rate * 1024
        ALLOW_DOWNLOAD = True
        for f in DOWNLOAD_SETS[a.download]:
            print("ready:", _weights(f))
        ALLOW_DOWNLOAD = False  # build the cache only from what is now on disk
    d = Discovery()
    d.load()
    print(f"backend={d.backend} weights={d.weights} errors={d.load_errors}")
    sys.exit(0)
