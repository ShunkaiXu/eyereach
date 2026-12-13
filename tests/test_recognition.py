"""Smoke test + threshold calibration for personal.py and discovery.py.

Run from the project root:   .venv/bin/python tests/test_recognition.py
No webcam, no GUI.  Uses the two Ultralytics sample images (bus.jpg, zidane.jpg).
Exits non-zero on failure.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics.utils import ASSETS  # noqa: E402

import discovery  # noqa: E402
import personal  # noqa: E402

BUS = cv2.imread(str(ASSETS / "bus.jpg"))
ZIDANE = cv2.imread(str(ASSETS / "zidane.jpg"))
assert BUS is not None and ZIDANE is not None, "ultralytics sample images not found"

# person boxes (x1, y1, x2, y2) found with yolo11n on the sample images
IDENTITIES = {
    "zidane": (ZIDANE, (748, 41, 1148, 711)),
    "bus_p1": (BUS, (671, 394, 809, 878)),
    "bus_p2": (BUS, (47, 399, 239, 904)),
    "bus_p3": (BUS, (223, 408, 344, 860)),
}
OTHER_CLASS = {"bus": (BUS, (3, 229, 796, 728)), "tie": (ZIDANE, (361, 437, 524, 717))}


def crop(img, box):
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2].copy()


def augment(img, box, rng: np.random.Generator, strong=False):
    """Jittered box (simulates a different YOLO box), flip, brightness/contrast, blur, rescale."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    j = 0.12 if strong else 0.06
    H, W = img.shape[:2]
    nx1 = int(np.clip(x1 + rng.uniform(-j, j) * w, 0, W - 2))
    ny1 = int(np.clip(y1 + rng.uniform(-j, j) * h, 0, H - 2))
    nx2 = int(np.clip(x2 + rng.uniform(-j, j) * w, nx1 + 2, W))
    ny2 = int(np.clip(y2 + rng.uniform(-j, j) * h, ny1 + 2, H))
    c = img[ny1:ny2, nx1:nx2].astype(np.float32)
    if rng.random() < 0.5:
        c = c[:, ::-1]
    a = rng.uniform(0.7, 1.3) if strong else rng.uniform(0.85, 1.15)
    b = rng.uniform(-30, 30) if strong else rng.uniform(-15, 15)
    c = np.clip(c * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        c = cv2.GaussianBlur(c, (5, 5), 0)
    s = rng.uniform(0.25, 1.0) if strong else rng.uniform(0.5, 1.0)  # far-away = small crop
    c = cv2.resize(c, (max(16, int(c.shape[1] * s)), max(16, int(c.shape[0] * s))))
    return np.ascontiguousarray(c)


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        global FAILED
        FAILED = True


FAILED = False


def test_personal_unavailable():
    """CLIP weights missing: API must degrade gracefully, not crash the camera loop."""
    print("\n=== personal.py (CLIP weights NOT on disk -> graceful-degradation test) ===")
    tmp = Path(tempfile.mkdtemp(prefix="eyereach_personal_"))
    try:
        pi = personal.PersonalItems(tmp)
        check(pi.list() == [] and not pi.available(), "init/list work without model; available() False")
        try:
            pi.add("x", "person", [crop(*IDENTITIES["zidane"])])
            check(False, "add() should raise ModelUnavailableError")
        except personal.ModelUnavailableError as e:
            print(f"    error text: {str(e).splitlines()[0]}")
            check(True, "add() raises ModelUnavailableError with a clear message")
        check(pi.list() == [] and not any((tmp / "personal").glob("*/")), "failed add() leaves nothing behind")
        # simulate an item registered earlier (e.g. on another machine) -> match must not raise
        pi._items.append({"id": "fake", "name": "n", "base_class": "person", "n_photos": 1})
        pi._emb["fake"] = np.ones((1, 512), np.float32) / np.sqrt(512)
        t0 = time.perf_counter()
        r = pi.match_many([crop(*IDENTITIES["zidane"])] * 3, ["person"] * 3)
        check(r == [(None, 0.0)] * 3, f"match_many() returns no-match instead of raising "
                                      f"({(time.perf_counter() - t0) * 1000:.1f} ms)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_personal():
    print("\n=== personal.py ===")
    tmp = Path(tempfile.mkdtemp(prefix="eyereach_personal_"))
    rng = np.random.default_rng(0)
    try:
        t0 = time.perf_counter()
        pi = personal.PersonalItems(tmp)
        pi.warmup()
        enc = personal.get_encoder()
        print(f"CLIP model: {enc.model_id} on {enc.device}; load+warmup {time.perf_counter() - t0:.2f}s")

        img, box = IDENTITIES["zidane"]
        photos = [augment(img, box, rng) for _ in range(4)]
        t0 = time.perf_counter()
        rec = pi.add("Test person (zidane)", "person", photos)
        print(f"add() 4 photos: {(time.perf_counter() - t0) * 1000:.0f} ms -> {rec}")
        check(rec["n_photos"] == 4 and rec["base_class"] == "person", "add() record")
        check(any(r["id"] == rec["id"] for r in pi.list()), "list() contains item")
        check((tmp / "personal" / "items.json").exists(), "items.json written")

        same = augment(img, box, rng, strong=True)
        item, sim = pi.match(same, "person")
        print(f"  same object (new augmented crop {same.shape[1]}x{same.shape[0]}): sim={sim:.3f}")
        check(item is not None and item["id"] == rec["id"], "match() finds the registered item")

        diff = crop(*IDENTITIES["bus_p2"])
        item2, sim2 = pi.match(diff, "person")
        print(f"  different person: sim={sim2:.3f}")
        check(item2 is None, "match() rejects a different object of the same class")

        item3, sim3 = pi.match(crop(*OTHER_CLASS["tie"]), "tie")
        check(item3 is None and sim3 == 0.0, "match() ignores classes without items (no model call)")

        # reload from disk (no re-embedding needed)
        pi2 = personal.PersonalItems(tmp)
        item4, _ = pi2.match(same, "person")
        check(item4 is not None and item4["id"] == rec["id"], "items persist across instances")

        # timing: single + batched
        small = [augment(img, box, rng, strong=True) for _ in range(16)]
        for c in small[:3]:
            pi.match(c, "person")
        t0 = time.perf_counter()
        for c in small:
            pi.match(c, "person")
        dt1 = (time.perf_counter() - t0) / len(small)
        t0 = time.perf_counter()
        pi.match_many(small[:8], ["person"] * 8)
        dt8 = time.perf_counter() - t0
        print(f"timing: match() {dt1 * 1000:.1f} ms/crop;  match_many(8 crops) {dt8 * 1000:.1f} ms total")

        check(pi.remove(rec["id"]), "remove()")
        check(pi.list() == [] and not (tmp / "personal" / rec["id"]).exists(), "item and photos deleted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def calibrate():
    """Same-object vs different-object similarity distributions (max over 4 photos, as in match())."""
    print("\n=== threshold calibration ===")
    enc = personal.get_encoder()
    rng = np.random.default_rng(1)
    gallery, probes = {}, {}
    for name, (img, box) in IDENTITIES.items():
        gallery[name] = enc.encode([augment(img, box, rng) for _ in range(4)])
        probes[name] = enc.encode([augment(img, box, rng, strong=True) for _ in range(12)])
    other = enc.encode([crop(*v) for v in OTHER_CLASS.values()])
    same, diff = [], []
    for g, ge in gallery.items():
        for p, pe in probes.items():
            sims = (pe @ ge.T).max(1)
            (same if g == p else diff).extend(sims.tolist())
            if g != p:
                print(f"  gallery {g:7s} vs probe {p:7s}: {sims.min():.3f}-{sims.max():.3f}")
        cs = (other @ ge.T).max(1)
        print(f"  gallery {g:7s} vs other classes (bus/tie): {cs.round(3).tolist()}")
    same, diff = np.array(same), np.array(diff)
    print(f"SAME object  (n={len(same)}): min {same.min():.3f}  p5 {np.percentile(same, 5):.3f}  "
          f"median {np.median(same):.3f}")
    print(f"DIFF object  (n={len(diff)}): max {diff.max():.3f}  p95 {np.percentile(diff, 95):.3f}  "
          f"median {np.median(diff):.3f}")
    for t in (0.75, 0.80, 0.82, 0.85, 0.88, 0.90):
        print(f"  threshold {t:.2f}: true-accept {np.mean(same >= t) * 100:5.1f}%   "
              f"false-accept {np.mean(diff >= t) * 100:5.1f}%")
    return same, diff


def test_discovery():
    print("\n=== discovery.py ===")
    d = discovery.Discovery()
    t0 = time.perf_counter()
    d.load()
    print(f"backend: {d.backend} ({d.weights}) on {d.device}; load {time.perf_counter() - t0:.2f}s"
          f"{'; errors: ' + str(d.load_errors) if d.load_errors else ''}")
    d.detect(BUS)  # warm-up
    for name, img in (("bus.jpg", BUS), ("zidane.jpg", ZIDANE)):
        t0 = time.perf_counter()
        dets = d.detect(img)
        dt = time.perf_counter() - t0
        print(f"{name}: {len(dets)} detections in {dt * 1000:.0f} ms")
        for x in dets:
            print(f"    {x['name']:16s} {x['conf']:.2f} {x['box']}")
        check(all(set(x) == {"name", "conf", "box"} and len(x["box"]) == 4 for x in dets), f"{name} format")
        check(any(x["name"] == "person" for x in dets), f"{name}: person found")
    print("summary:", d.summarize([BUS, ZIDANE]))


if __name__ == "__main__":
    if personal.model_available():
        test_personal()
        calibrate()
    else:
        test_personal_unavailable()
        print("  SKIP  CLIP match/calibration tests: run '.venv/bin/python personal.py --download' first")
    test_discovery()
    print("\nRESULT:", "FAILED" if FAILED else "ALL PASSED")
    sys.exit(1 if FAILED else 0)
