"""Unit tests for recognition.Recognizer with fake models (no GPU, no weights).

Run:  .venv/bin/python -m pytest tests/test_recognition_pipeline.py -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recognition import Recognizer  # noqa: E402

IMG = np.zeros((480, 640, 3), np.uint8)
ACTIONS = {"by_name": {"water bottle": [], "cup": [], "phone": [], "glasses": [], "tissues": []}}
CFG = {
    "detector": {"conf_threshold": 0.45, "class_conf": {"cup": 0.6, "bottle": 0.3}},
    "friendly_names": {"bottle": "water bottle", "water_bottle": "water bottle", "cell phone": "phone"},
    "personal": {"threshold": 0.88, "live_min_sim": 0.80, "live_margin": 0.08},
    "recognition": {"smooth_hits": 4, "smooth_window": 6, "hold_s": 0.6},
}


def det(cls, conf, box):
    return {"cls": cls, "conf": conf, "box": list(box), "center_dist": 0.0}


class FakeDetector:
    """Returns a scripted list of boxes per call (cycling the last one forever)."""
    weights = "fake.pt"
    version = 1

    def __init__(self, script):
        self.script, self.i, self.confs = script, 0, []

    def detect(self, frame, imgsz=None, conf=None, filter=True):
        items = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        self.confs.append(conf)
        return {"frame_w": 640, "frame_h": 480, "items": [dict(d) for d in items if conf is None or d["conf"] >= conf]}


class FakeVerifier:
    def __init__(self, drop_names=()):
        self.drop = set(drop_names)

    def check(self, crops, claimed):
        return [(n not in self.drop, "screwdriver" if n in self.drop else n, 0.9) for n in claimed]


class FakePersonal:
    """'Doll' lives at DOLL_BOX: crops of that size score high, everything else low."""
    threshold = 0.88

    def __init__(self, box, sim=0.9):
        self.box, self.sim = box, sim
        self.calls = 0

    def list(self):
        return [{"id": "x", "name": "Doll"}]

    def find_any(self, crops):
        self.calls += 1
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        out = []
        for c in crops:
            ch, cw = c.shape[:2]
            close = abs(cw - w) < 0.35 * w and abs(ch - h) < 0.35 * h
            out.append((None, self.sim if close else 0.70, "Doll"))
        return out


def run(rec, frames, t0=0.0, dt=0.1):
    outs = []
    for k in range(frames):
        outs.append(rec.process(IMG, now=t0 + k * dt))
    return outs


def test_shown_only_after_4_of_6():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    # seen, miss, seen, seen, miss, seen  -> 4th hit at frame index 5
    script = [[cup], [], [cup], [cup], [], [cup]]
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    outs = run(rec, 6)
    shown = [len(o["items"]) for o in outs]
    assert shown == [0, 0, 0, 0, 0, 1], shown
    assert outs[-1]["items"][0]["hits"] == 4 and outs[-1]["items"][0]["stable"] is True


def test_three_of_six_never_shown():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    script = [[cup], [], [cup], [], [cup], [], [], [], [cup], [], []]
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    assert all(not o["items"] for o in run(rec, len(script)))


def test_hold_after_disappearance():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    script = [[cup]] * 5 + [[]] * 10
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    outs = run(rec, 15)      # 0.1 s apart; last seen at t=0.4
    vis = [bool(o["items"]) for o in outs]
    assert vis[3] and vis[4]
    # held through t=1.0 (0.6 s after t=0.4), gone after
    assert all(vis[5:11]), vis
    assert outs[6]["items"][0]["held"] is True
    assert not any(vis[11:]), vis


def test_stable_track_id_under_jitter():
    rng = np.random.default_rng(0)
    script = []
    for _ in range(30):
        j = rng.integers(-6, 7, 4)
        script.append([det("cup", 0.9, np.array([100, 100, 200, 220]) + j),
                       det("cell phone", 0.8, np.array([400, 300, 460, 400]) + j[::-1])])
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    outs = run(rec, 30)
    ids = {}
    for o in outs[4:]:
        assert len(o["items"]) == 2
        for it in o["items"]:
            ids.setdefault(it["name"], set()).add(it["track_id"])
    assert all(len(v) == 1 for v in ids.values()), ids
    assert ids["cup"] != ids["phone"]
    # smoothed box moves less than the raw jitter
    xs = [next(i for i in o["items"] if i["name"] == "cup")["box"][0] for o in outs[6:]]
    assert np.std(xs) < 4.0


def test_reset_restarts_tracks():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    rec = Recognizer(CFG, FakeDetector([[cup]]), actions=ACTIONS)
    outs = run(rec, 5)
    tid = outs[-1]["items"][0]["track_id"]
    rec.reset()
    outs = run(rec, 4, t0=1.0)
    assert [bool(o["items"]) for o in outs] == [False, False, False, True]
    assert outs[-1]["items"][0]["track_id"] != tid


def test_per_class_thresholds():
    script = [[det("cup", 0.55, (10, 10, 60, 60)),            # cup needs 0.6 -> dropped
               det("bottle", 0.35, (300, 10, 340, 120)),       # bottle needs 0.3 -> kept
               det("cell phone", 0.44, (500, 300, 560, 400)),  # default 0.45 -> dropped
               det("cell phone", 0.50, (100, 300, 160, 400))]]  # kept
    fd = FakeDetector(script)
    rec = Recognizer(CFG, fd, actions=ACTIONS)
    items = run(rec, 5)[-1]["items"]
    assert sorted((i["name"], i["box"][0]) for i in items) == [("phone", 100), ("water bottle", 300)]
    assert fd.confs[0] == 0.3          # YOLO ran at the lowest threshold needed
    assert all(i["source"] == "yolo" for i in items)


def test_action_class_filter():
    script = [[det("bottle", 0.9, (10, 10, 60, 160)), det("water_bottle", 0.9, (300, 10, 350, 160)),
               det("person", 0.95, (100, 100, 300, 470)), det("laptop", 0.9, (400, 200, 600, 400))]]
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    names = sorted(i["name"] for i in run(rec, 5)[-1]["items"])
    assert names == ["water bottle", "water bottle"]
    cfg = {**CFG, "recognition": {**CFG["recognition"], "only_action_classes": False},
           "ignore_classes": ["person"]}
    rec = Recognizer(cfg, FakeDetector(script), actions=ACTIONS)
    names = sorted(i["name"] for i in run(rec, 5)[-1]["items"])
    assert names == ["laptop", "water bottle", "water bottle"]


def test_verify_dropped_never_appear():
    script = [[det("cup", 0.9, (100, 100, 200, 220)), det("cell phone", 0.9, (400, 100, 450, 200))]]
    rec = Recognizer(CFG, FakeDetector(script), verifier=FakeVerifier({"phone"}), actions=ACTIONS)
    outs = run(rec, 10)
    for o in outs:
        assert all(i["name"] != "phone" for i in o["items"])
        assert o["pipe"]["kept"] == 1
    assert outs[-1]["pipe"]["dropped"] == [{"name": "phone", "clip": "screwdriver"}]
    assert outs[-1]["items"][0]["clip"] == "cup"


def test_personal_relabels_proposal_box():
    doll = (300, 200, 380, 330)
    # YOLO sees the doll as a low-confidence teddy bear (not an action class) - it's a proposal only
    script = [[det("teddy bear", 0.2, doll), det("cup", 0.9, (50, 50, 120, 150))]]
    pers = FakePersonal(doll)
    rec = Recognizer(CFG, FakeDetector(script), personal=pers, actions=ACTIONS)
    outs = run(rec, 12)
    last = outs[-1]
    dolls = [i for i in last["items"] if i["name"] == "Doll"]
    assert len(dolls) == 1 and dolls[0]["box"] == list(doll) and dolls[0]["source"] == "personal"
    assert dolls[0]["cls"] == "personal" and dolls[0]["personal"] is True
    assert outs[0]["pipe"]["personal_method"] == "proposals"
    # searched at most once per second (frames 0.1 s apart -> t=0.0 and t=1.0... )
    assert sum(o["pipe"]["personal_ran"] for o in outs) == 2
    # proposals helper
    props = rec.proposals(IMG)
    assert {p["label"] for p in props} == {"teddy bear", "cup"} and all(p["source"] == "yolo" for p in props)


def test_personal_replaces_generic_box():
    toy = (300, 200, 380, 330)
    script = [[det("cup", 0.9, toy)]]          # YOLO calls the personal item a cup
    rec = Recognizer(CFG, FakeDetector(script), personal=FakePersonal(toy), actions=ACTIONS)
    for o in run(rec, 12):
        assert len(o["items"]) <= 1
        assert all(i["name"] == "Doll" for i in o["items"])


def test_personal_patch_fallback_when_no_proposal():
    doll = (300, 200, 380, 330)
    rec = Recognizer(CFG, FakeDetector([[]]), personal=FakePersonal((0, 0, 216, 216)), actions=ACTIONS)
    out = rec.process(IMG, now=0.0)
    assert out["pipe"]["personal_method"] == "patches"
    assert out["pipe"]["personal"] and out["pipe"]["personal"][0]["name"] == "Doll"
    del doll


def test_detect_once_format():
    script = [[det("cup", 0.9, (100, 100, 200, 220)), det("person", 0.9, (0, 0, 640, 480))]]
    rec = Recognizer(CFG, FakeDetector(script), actions=ACTIONS)
    items = rec.detect_once(IMG)
    assert len(items) == 1
    it = items[0]
    assert it["track_id"] is None and it["name"] == "cup" and it["source"] == "yolo"
    for k in ("cls", "conf", "box", "center_dist", "clip", "clip_p", "sim", "stable", "hits", "age_s"):
        assert k in it


def test_model_hot_swap_clears_tracks():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    fd = FakeDetector([[cup]])
    rec = Recognizer(CFG, fd, actions=ACTIONS)
    assert run(rec, 5)[-1]["items"]
    fd.version = 2
    assert not rec.process(IMG, now=1.0)["items"]


class CountingVerifier(FakeVerifier):
    def __init__(self):
        super().__init__()
        self.n = 0

    def check(self, crops, claimed):
        self.n += len(crops)
        return super().check(crops, claimed)


def test_verify_cache_reuses_verdicts():
    cup = det("cup", 0.9, (100, 100, 200, 220))
    v = CountingVerifier()
    rec = Recognizer(CFG, FakeDetector([[cup]]), verifier=v, actions=ACTIONS)
    run(rec, 10)                 # 1 s at 10 fps, cache 0.5 s -> 2 CLIP calls, not 10
    assert v.n == 2, v.n
    assert rec.detect_once(IMG)[0]["clip"] == "cup" and v.n == 3   # scans never use the cache


def test_proposals_dedupe_and_order():
    script = [[det("teddy bear", 0.2, (300, 200, 380, 330)), det("teddy bear", 0.18, (302, 202, 380, 330)),
               det("cup", 0.9, (50, 50, 120, 150)), det("person", 0.12, (0, 0, 600, 470))]]

    class FakeDisc:
        def detect(self, img):
            return [{"name": "toy", "conf": 0.5, "box": [300, 200, 381, 331]},
                    {"name": "window", "conf": 0.6, "box": [400, 0, 640, 200]}]
    rec = Recognizer(CFG, FakeDetector(script), discovery=FakeDisc(), actions=ACTIONS)
    props = rec.proposals(IMG)
    labels = [p["label"] for p in props]
    assert "person" not in labels                       # below 0.15
    assert sum(lbl in ("teddy bear", "toy") for lbl in labels) == 1   # same object once
    assert labels[0] == "window"                        # biggest * most confident first
    assert {p["source"] for p in props} == {"yolo", "yoloe"}


def test_detector_hot_swap(tmp_path, monkeypatch):
    """Real ultralytics (CPU): fallback -> best.pt appears -> reload; broken file -> keep old model."""
    import os
    import time as _t
    import shutil
    import detector as D
    root = Path(__file__).resolve().parents[1]
    src = next((p for p in (root / "training" / "weights" / "yolo11n.pt", root / "yolo11n.pt") if p.exists()), None)
    if src is None:
        import pytest
        pytest.skip("yolo11n.pt not on disk")
    monkeypatch.setattr(D, "SEARCH", [str(tmp_path)])
    monkeypatch.setattr(D, "EXTRA_CANDIDATES", [])
    d = D.Detector({"detector": {"model_path": "best.pt", "fallback": str(src), "device": "cpu", "imgsz": 320}})
    assert d.info()["weights"] == "yolo11n.pt" and d.version == 1
    d.check_reload()
    assert d.version == 1                                     # nothing new
    dst = tmp_path / "best.pt"
    shutil.copy(src, dst)
    old = _t.time() - 10
    os.utime(dst, (old, old))
    d.check_reload()
    assert d.info()["weights"] == "best.pt" and d.version == 2 and d.info()["loaded_at"]
    dst.write_bytes(b"not a model")                           # broken update: keep the old model
    os.utime(dst, (old + 5, old + 5))
    d.check_reload()
    assert d.version == 2 and d.model is not None
    out = d.detect(IMG, conf=0.5, filter=False)
    assert out["frame_w"] == 640 and isinstance(out["items"], list)
