"""Personal-item recognition for EyeReach via CLIP image embeddings.

A caregiver registers a specific object ("Grandpa's mug") by giving a few photos plus the
YOLO class it belongs to ("cup"). At runtime every YOLO crop of that class is embedded
with CLIP and compared (cosine) against the stored photo embeddings.

Storage layout (under the `folder` passed to PersonalItems):
    <folder>/personal/items.json                 metadata for all items
    <folder>/personal/<item_id>/photo_00.jpg     the registration photos (BGR -> jpg)
    <folder>/personal/<item_id>/embeddings.npy   (n_photos, D) float32, L2-normalised

The CLIP weights are looked for in ./models first (see CLIP_CANDIDATES) so the app runs
offline once they have been downloaded.  Usage:

    pi = PersonalItems("data")
    pi.add("Grandpa's mug", "cup", [img1, img2, img3])
    item, sim = pi.match(crop_bgr, "cup")
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# Default decision threshold on max-cosine similarity.  PROVISIONAL: not yet calibrated on
# real weights - run tests/test_recognition.py after downloading and use its calibration table.
DEFAULT_THRESHOLD = 0.80

# CLIP backends, tried in this order.  Local weights in MODELS_DIR are always preferred;
# downloads are only attempted when no candidate is available locally.
# "hf_repo" is fetched from each of HF_ENDPOINTS in turn, then from ModelScope.
CLIP_CANDIDATES = [
    {   # WORKS on the dev Mac (downloaded from huggingface.co, ~605 MB fp32 incl. text tower)
        "id": "open_clip:ViT-B-32-quickgelu:openai",
        "backend": "open_clip",
        "arch": "ViT-B-32-quickgelu",
        "dir": "clip-vit-b-32-openai",
        "file": "open_clip_model.safetensors",
        "hf_repo": "timm/vit_base_patch32_clip_224.openai",
        "modelscope_repo": "timm/vit_base_patch32_clip_224.openai",
    },
    {
        "id": "open_clip:ViT-B-32:laion2b_s34b_b79k",
        "backend": "open_clip",
        "arch": "ViT-B-32",
        "dir": "clip-vit-b-32-laion2b",
        "file": "open_clip_model.safetensors",
        "hf_repo": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "modelscope_repo": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    },
    {
        "id": "transformers:openai/clip-vit-base-patch32",
        "backend": "transformers",
        "dir": "clip-vit-base-patch32-hf",
        "files": ["config.json", "preprocessor_config.json", "model.safetensors"],
        "hf_repo": "openai/clip-vit-base-patch32",
        "modelscope_repo": "openai-mirror/clip-vit-base-patch32",
    },
]
HF_ENDPOINTS = ["https://huggingface.co", "https://hf-mirror.com"]
MODELSCOPE_ENDPOINT = "https://www.modelscope.cn/models/{repo}/resolve/master/{file}"

# Downloads are OFF by default (the robot video shares a phone hotspot).  Enable with
# EYEREACH_ALLOW_DOWNLOAD=1, or fetch explicitly:  .venv/bin/python personal.py --download
ALLOW_DOWNLOAD = os.environ.get("EYEREACH_ALLOW_DOWNLOAD", "") == "1"

# Bytes/s cap for any model download made by personal.py / discovery.py (0 = unlimited).
DOWNLOAD_RATE_LIMIT = float(os.environ.get("EYEREACH_DOWNLOAD_RATE", 400 * 1024))

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CLIP_SIZE = 224


class ModelUnavailableError(RuntimeError):
    """Raised when no CLIP weights are on disk and downloading is not allowed/failed."""


def _pick_device(device: str | None) -> str:
    if device:
        return device
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------- downloads
_DL_LOCK = threading.Lock()


def _copy_throttled(src, dst, rate: float) -> None:
    chunk = 64 * 1024
    t0, n = time.monotonic(), 0
    while True:
        buf = src.read(chunk)
        if not buf:
            return
        dst.write(buf)
        n += len(buf)
        if rate > 0:
            ahead = n / rate - (time.monotonic() - t0)
            if ahead > 0:
                time.sleep(ahead)


def _download(url: str, dest: Path, timeout: float = 30.0, rate: float | None = None) -> None:
    """Download url -> dest with resume (.dl.part file), capped at DOWNLOAD_RATE_LIMIT bytes/s
    (the robot camera shares the uplink).  Tries with env proxies, then without."""
    with _DL_LOCK:  # one download at a time, process-wide
        if dest.is_file():
            return
        _download_locked(url, dest, timeout, DOWNLOAD_RATE_LIMIT if rate is None else rate)


def _download_locked(url: str, dest: Path, timeout: float, rate: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".dl.part")
    last_err: Exception | None = None
    for use_proxy in (True, False):
        opener = urllib.request.build_opener() if use_proxy else \
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _attempt in range(3):
            try:
                have = part.stat().st_size if part.exists() else 0
                req = urllib.request.Request(url, headers={"User-Agent": "eyereach/1.0"})
                if have:
                    req.add_header("Range", f"bytes={have}-")
                with opener.open(req, timeout=timeout) as r:
                    mode = "ab" if (have and r.status == 206) else "wb"
                    with open(part, mode) as f:
                        _copy_throttled(r, f, rate)
                part.replace(dest)
                return
            except Exception as e:  # noqa: BLE001 - network errors of all kinds
                last_err = e
                time.sleep(1)
    raise RuntimeError(f"download failed: {url}: {last_err}")


def _fetch_repo_file(cand: dict, fname: str, dest: Path) -> None:
    urls = [f"{ep}/{cand['hf_repo']}/resolve/main/{fname}" for ep in HF_ENDPOINTS]
    if cand.get("modelscope_repo"):
        urls.append(MODELSCOPE_ENDPOINT.format(repo=cand["modelscope_repo"], file=fname))
    errs = []
    for u in urls:
        try:
            print(f"[personal] downloading {u}")
            _download(u, dest)
            return
        except Exception as e:  # noqa: BLE001
            errs.append(str(e))
    raise RuntimeError("; ".join(errs))


def _cand_files(cand: dict) -> list[str]:
    return cand.get("files") or [cand["file"]]


def _cand_local(cand: dict) -> bool:
    d = MODELS_DIR / cand["dir"]
    return all((d / f).is_file() for f in _cand_files(cand))


# --------------------------------------------------------------------------- encoder
class ClipImageEncoder:
    """Thin wrapper: BGR crops -> L2-normalised CLIP image embeddings (numpy float32)."""

    def __init__(self, device: str | None = None, allow_download: bool | None = None):
        if allow_download is None:
            allow_download = ALLOW_DOWNLOAD
        import torch
        self.torch = torch
        self.device = _pick_device(device)
        self.model_id = None
        self._model = None
        self._kind = None
        errors = []
        order = [c for c in CLIP_CANDIDATES if _cand_local(c)]
        if allow_download:
            order += [c for c in CLIP_CANDIDATES if c not in order]
        for cand in order:
            try:
                self._load(cand)
                self.model_id = cand["id"]
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{cand['id']}: {e}")
        if self._model is None:
            want = CLIP_CANDIDATES[0]
            msg = (f"No CLIP weights available. Expected e.g. "
                   f"{MODELS_DIR / want['dir'] / _cand_files(want)[0]} (~605 MB). "
                   f"Fetch with: .venv/bin/python personal.py --download")
            if errors:
                msg += "\n  " + "\n  ".join(errors)
            raise ModelUnavailableError(msg)
        # warm-up so the first real call is not slow (MPS kernel compilation)
        self.encode([np.zeros((64, 64, 3), np.uint8)])

    def _load(self, cand: dict) -> None:
        d = MODELS_DIR / cand["dir"]
        for f in _cand_files(cand):
            if not (d / f).is_file():
                _fetch_repo_file(cand, f, d / f)
        if cand["backend"] == "open_clip":
            import open_clip
            # Load the weights explicitly and strictly: some open_clip versions silently ignore a file path
            # passed as `pretrained` and return a randomly initialised model.
            from safetensors.torch import load_file
            model = open_clip.create_model(cand["arch"], pretrained=None)
            sd = load_file(str(d / cand["file"]))
            model.load_state_dict(sd, strict=True)
            model = model.to(self.device)
            model.eval()
            self._model, self._kind = model, "open_clip"
        elif cand["backend"] == "transformers":
            from transformers import CLIPModel
            model = CLIPModel.from_pretrained(str(d)).to(self.device).eval()
            self._model, self._kind = model, "transformers"
        else:
            raise ValueError(cand["backend"])

    @staticmethod
    def preprocess(img_bgr: np.ndarray) -> np.ndarray:
        """Pad to square (keeps the whole object, no centre-crop), resize to 224, normalise."""
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        h, w = img_bgr.shape[:2]
        s = max(h, w, 1)
        fill = tuple(int(v) for v in (CLIP_MEAN[::-1] * 255))  # BGR mean colour
        sq = cv2.copyMakeBorder(img_bgr, (s - h) // 2, s - h - (s - h) // 2,
                                (s - w) // 2, s - w - (s - w) // 2,
                                cv2.BORDER_CONSTANT, value=fill)
        interp = cv2.INTER_AREA if s > CLIP_SIZE else cv2.INTER_CUBIC
        sq = cv2.resize(sq, (CLIP_SIZE, CLIP_SIZE), interpolation=interp)
        rgb = sq[:, :, ::-1].astype(np.float32) / 255.0
        return ((rgb - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)

    def encode(self, imgs_bgr: list[np.ndarray], batch: int = 32) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(imgs_bgr), batch):
            x = np.stack([self.preprocess(im) for im in imgs_bgr[i:i + batch]])
            t = torch.from_numpy(x).to(self.device)
            with torch.inference_mode():
                if self._kind == "open_clip":
                    f = self._model.encode_image(t)
                else:
                    f = self._model.get_image_features(pixel_values=t)
                    if not isinstance(f, torch.Tensor):  # newer transformers return an output object
                        f = f.pooler_output
                f = torch.nn.functional.normalize(f.float(), dim=-1)
            out.append(f.cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32) if out else np.zeros((0, 512), np.float32)


_ENCODERS: dict[str, ClipImageEncoder] = {}
_ENCODER_FAIL: dict[str, tuple[float, Exception]] = {}
_ENCODER_LOCK = threading.Lock()
_RETRY_AFTER_S = 30.0  # after a failed load, re-check models/ at most this often


def get_encoder(device: str | None = None) -> ClipImageEncoder:
    """Process-wide cached encoder (one per device).  Raises ModelUnavailableError if the
    weights are missing (cached for 30 s so a per-frame caller does not hammer the disk)."""
    dev = _pick_device(device)
    with _ENCODER_LOCK:
        if dev in _ENCODERS:
            return _ENCODERS[dev]
        fail = _ENCODER_FAIL.get(dev)
        if fail and time.monotonic() - fail[0] < _RETRY_AFTER_S:
            raise fail[1]
        try:
            _ENCODERS[dev] = ClipImageEncoder(dev)
        except Exception as e:  # noqa: BLE001
            err = e if isinstance(e, ModelUnavailableError) else ModelUnavailableError(str(e))
            _ENCODER_FAIL[dev] = (time.monotonic(), err)
            raise err from e
        _ENCODER_FAIL.pop(dev, None)
        return _ENCODERS[dev]


def model_available() -> bool:
    """True if a CLIP checkpoint is present in models/ (no loading, no network)."""
    return any(_cand_local(c) for c in CLIP_CANDIDATES)


# --------------------------------------------------------------------------- store
class PersonalItems:
    """Registry of personal items, matched by CLIP similarity within a YOLO base class.

    Thread-safe: all public methods take an internal lock (model inference is serialised).
    """

    def __init__(self, folder: str | Path, threshold: float = DEFAULT_THRESHOLD,
                 device: str | None = None):
        self.dir = Path(folder) / "personal"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.dir / "items.json"
        self.threshold = float(threshold)
        self.device = device
        self._lock = threading.RLock()
        self._items: list[dict] = []
        self._emb: dict[str, np.ndarray] = {}  # item_id -> (n, D)
        self._model_id: str | None = None      # model that produced the stored embeddings
        self._load()

    # ---- persistence
    def _load(self) -> None:
        if not self.json_path.exists():
            return
        data = json.loads(self.json_path.read_text(encoding="utf-8"))
        self._model_id = data.get("model")
        self._items = data.get("items", [])
        for it in self._items:
            p = self.dir / it["id"] / "embeddings.npy"
            if p.exists():
                self._emb[it["id"]] = np.load(p).astype(np.float32)

    def _save(self) -> None:
        data = {"model": self._model_id, "items": self._items}
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.json_path)

    @property
    def encoder(self) -> ClipImageEncoder:
        enc = get_encoder(self.device)
        if self._model_id is not None and self._model_id != enc.model_id and self._items:
            self._reembed_all(enc)  # model changed since registration -> recompute from photos
        if self._model_id != enc.model_id:
            self._model_id = enc.model_id
            self._save()
        return enc

    def _reembed_all(self, enc: ClipImageEncoder) -> None:
        for it in self._items:
            d = self.dir / it["id"]
            imgs = [cv2.imread(str(d / f)) for f in it.get("photos", [])]
            imgs = [im for im in imgs if im is not None]
            if imgs:
                e = enc.encode(imgs)
                np.save(d / "embeddings.npy", e)
                self._emb[it["id"]] = e
        self._model_id = enc.model_id
        self._save()

    @staticmethod
    def _public(it: dict) -> dict:
        return {"id": it["id"], "name": it["name"], "base_class": it["base_class"],
                "n_photos": it["n_photos"], "created": it.get("created")}

    # ---- public API
    def available(self) -> bool:
        """True if the CLIP model is loaded or its weights are on disk."""
        return bool(_ENCODERS) or model_available()

    def warmup(self) -> None:
        """Load the CLIP model now (otherwise it is loaded on the first add/match).
        Raises ModelUnavailableError if the weights are missing."""
        with self._lock:
            _ = self.encoder

    def add(self, name: str, base_class: str, images: list[np.ndarray]) -> dict:
        images = [im for im in images if im is not None and im.size]
        if not images:
            raise ValueError("add() needs at least one non-empty image")
        with self._lock:
            enc = self.encoder
            emb = enc.encode(images)
            item_id = uuid.uuid4().hex[:10]
            d = self.dir / item_id
            d.mkdir(parents=True, exist_ok=True)
            photos = []
            for i, im in enumerate(images):
                fn = f"photo_{i:02d}.jpg"
                cv2.imwrite(str(d / fn), im)
                photos.append(fn)
            np.save(d / "embeddings.npy", emb)
            mean = emb.mean(0)
            mean /= (np.linalg.norm(mean) + 1e-8)
            it = {"id": item_id, "name": name, "base_class": base_class,
                  "n_photos": len(images), "photos": photos,
                  "mean_embedding": [round(float(v), 6) for v in mean],
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            self._items.append(it)
            self._emb[item_id] = emb
            self._save()
            return self._public(it)

    def remove(self, item_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [it for it in self._items if it["id"] != item_id]
            self._emb.pop(item_id, None)
            shutil.rmtree(self.dir / item_id, ignore_errors=True)
            self._save()
            return len(self._items) != before

    def list(self) -> list[dict]:
        with self._lock:
            return [self._public(it) for it in self._items]

    def classes(self) -> set[str]:
        """YOLO base classes that have at least one personal item (cheap pre-filter)."""
        with self._lock:
            return {it["base_class"] for it in self._items}

    def match(self, crop_bgr: np.ndarray, base_class: str) -> tuple[dict | None, float]:
        return self.match_many([crop_bgr], [base_class])[0]

    def match_many(self, crops: list[np.ndarray], classes: list[str]
                   ) -> list[tuple[dict | None, float]]:
        """Batch version of match().  One CLIP forward pass for all relevant crops.
        Crops whose class has no registered item are skipped (no model call at all)."""
        if len(crops) != len(classes):
            raise ValueError("crops and classes must have the same length")
        results: list[tuple[dict | None, float]] = [(None, 0.0)] * len(crops)
        with self._lock:
            by_cls: dict[str, list[dict]] = {}
            for it in self._items:
                by_cls.setdefault(it["base_class"], []).append(it)
            idx = [i for i, (c, k) in enumerate(zip(crops, classes))
                   if k in by_cls and c is not None and c.size and min(c.shape[:2]) >= 8]
            if not idx:
                return results
            try:
                enc = self.encoder
            except ModelUnavailableError as e:
                if not getattr(self, "_warned", False):
                    print(f"[personal] matching disabled: {e}")
                    self._warned = True
                return results  # degrade gracefully: nothing is recognised as personal
            feats = enc.encode([crops[i] for i in idx])
            for f, i in zip(feats, idx):
                best, best_sim = None, -1.0
                for it in by_cls[classes[i]]:
                    e = self._emb.get(it["id"])
                    if e is None or not len(e):
                        continue
                    s = float((e @ f).max())
                    if s > best_sim:
                        best, best_sim = it, s
                if best is not None and best_sim >= self.threshold:
                    results[i] = (self._public(best), best_sim)
                else:
                    results[i] = (None, max(best_sim, 0.0))
            return results


def _find_any(self, crops):
    """Class-agnostic: best personal item + similarity for each crop (no YOLO class needed)."""
    with self._lock:
        items = [it for it in self._items if self._emb.get(it["id"]) is not None]
        if not items or not crops:
            return [(None, 0.0)] * len(crops)
        feats = self.encoder.encode(crops)
        out = []
        for f in feats:
            best, best_sim = None, -1.0
            for it in items:
                sim = float((self._emb[it["id"]] @ f).max())
                if sim > best_sim:
                    best, best_sim = it, sim
            out.append((self._public(best) if best_sim >= self.threshold else None, max(best_sim, 0.0),
                        best["name"] if best else None))
        return out


def _reembed(self):
    """Recompute every item's embeddings from its saved photos with the current CLIP model."""
    with self._lock:
        self._reembed_all(get_encoder(self.device))
        self._model_id = get_encoder(self.device).model_id
        self._save()


PersonalItems.find_any = _find_any
PersonalItems.reembed = _reembed


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="EyeReach personal-item CLIP model tools")
    ap.add_argument("--download", action="store_true",
                    help="fetch the CLIP weights into models/ (rate-limited, resumable)")
    ap.add_argument("--rate", type=float, default=None, help="download cap in KB/s (0 = unlimited)")
    a = ap.parse_args()
    if a.rate is not None:
        DOWNLOAD_RATE_LIMIT = a.rate * 1024
    if a.download:
        enc = ClipImageEncoder(allow_download=True)
        print(f"OK: {enc.model_id} on {enc.device}")
    else:
        print("CLIP weights present:", model_available())
