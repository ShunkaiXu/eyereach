"""Gesture state machines, picture-quality gate and auto-recalibration - no camera, synthetic time.

Run:  .venv/bin/python -m pytest tests/test_gestures.py -q
"""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import face_input as fi
from face_input import (Baseline, EyesClosed, HoldGesture, LipSwitches, QualityGate, Recalibrator, ShortLong,
                        MouthSwitches, Winks, classify_quality)

FPS = 30.0
DT = 1.0 / FPS


class Clock:
    """Feeds a machine frame by frame at 30 fps and collects its events."""

    def __init__(self, t=0.0):
        self.t = t

    def run(self, step, seconds):
        events = []
        for _ in range(int(round(seconds * FPS))):
            out = step(self.t)
            if out is True:
                out = ["fire"]
            events += list(out or [])
            self.t += DT
        return events


# ------------------------------------------------------------------------------------------- Baseline / Hold
def test_baseline_warmup_returns_zero():
    b = Baseline()
    vals = [b(0.9, i * DT) for i in range(int(1.9 * FPS))]
    assert all(v == 0.0 for v in vals)


def test_nothing_fires_during_warmup():
    g = HoldGesture({"gesture": "brow_raise", "threshold": 0.3, "hold_s": 0.2})
    c = Clock()
    # big raise right from the first frame: still learning, must not fire
    assert c.run(lambda t: g.update({"browInnerUp": 0.95}, t), 1.9) == []


def test_resting_pucker_085_never_fires():
    g = HoldGesture({"gesture": "mouth_pucker", "threshold": 0.5, "hold_s": 0.4})
    c = Clock()
    assert c.run(lambda t: g.update({"mouthPucker": 0.85}, t), 30) == []


def test_hold_gesture_fires_once_until_released():
    g = HoldGesture({"gesture": "mouth_pucker", "threshold": 0.5, "hold_s": 0.4})
    c = Clock()
    c.run(lambda t: g.update({"mouthPucker": 0.05}, t), 3)
    assert c.run(lambda t: g.update({"mouthPucker": 0.9}, t), 2) == ["fire"]
    c.run(lambda t: g.update({"mouthPucker": 0.05}, t), 0.5)
    assert c.run(lambda t: g.update({"mouthPucker": 0.9}, t), 1) == ["fire"]


# ------------------------------------------------------------------------------------------- LipSwitches
LIPS = {"move": 0.018, "center": 0.012, "move_hold_s": 0.2, "confirm": "brow_raise",
        "confirm_threshold": 0.4, "choose_hold_s": 0.6}
REST_BROW = 0.10
UP = 0.85          # (0.85-0.1)/0.9 = 0.83  > 0.4
HALF = 0.37        # (0.37-0.1)/0.9 = 0.30  between off (0.24) and on (0.4)


def lips_ready():
    ls, c = LipSwitches(LIPS), Clock()
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 4) == []
    return ls, c


def test_lips_left_right():
    ls, c = lips_ready()
    assert c.run(lambda t: ls.update(0.03, {"browInnerUp": REST_BROW}, t), 0.5) == ["prev"]
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 0.3) == []
    assert c.run(lambda t: ls.update(-0.03, {"browInnerUp": REST_BROW}, t), 0.5) == ["next"]
    # held to one side: only once
    assert c.run(lambda t: ls.update(-0.03, {"browInnerUp": REST_BROW}, t), 2) == []


def test_lips_too_short_push_ignored():
    ls, c = lips_ready()
    assert c.run(lambda t: ls.update(0.03, {"browInnerUp": REST_BROW}, t), 0.1) == []
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 0.3) == []


def test_lips_choose_with_eyebrows():
    ls, c = lips_ready()
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": UP}, t), 1.0) == ["ready", "choose"]


def test_quick_eyebrow_twitch_does_not_choose():
    ls, c = lips_ready()
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": UP}, t), 0.3) == []
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 1.0) == []


def test_choose_needs_relax_before_next_choose():
    ls, c = lips_ready()
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": UP}, t), 2.0) == ["ready", "choose"]
    # only half down, then up again: not a new choose
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": HALF}, t), 0.5) == []
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": UP}, t), 1.5) == []
    # fully relaxed, then up: chooses again
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 0.5) == []
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": UP}, t), 1.0) == ["ready", "choose"]


def test_lips_rearm_independently_of_half_raised_eyebrows():
    ls, c = lips_ready()
    bs = {"browInnerUp": HALF}
    out = c.run(lambda t: ls.update(0.0, bs, t), 0.3)
    out += c.run(lambda t: ls.update(0.03, bs, t), 0.4)
    out += c.run(lambda t: ls.update(0.0, bs, t), 0.3)
    out += c.run(lambda t: ls.update(0.03, bs, t), 0.4)
    out += c.run(lambda t: ls.update(0.0, bs, t), 0.3)
    out += c.run(lambda t: ls.update(-0.03, bs, t), 0.4)
    assert out == ["prev", "prev", "next"]


def test_lips_cancel_requires_center_and_relax():
    ls, c = lips_ready()
    c.run(lambda t: ls.update(0.03, {"browInnerUp": UP}, t), 0.1)      # both holds in progress
    ls.cancel()
    # still pushed and still raised after the cancel: nothing fires
    assert c.run(lambda t: ls.update(0.03, {"browInnerUp": UP}, t), 2) == []
    assert c.run(lambda t: ls.update(0.0, {"browInnerUp": REST_BROW}, t), 0.3) == []
    assert c.run(lambda t: ls.update(0.03, {"browInnerUp": REST_BROW}, t), 0.4) == ["prev"]


# ------------------------------------------------------------------------------------------- EyesClosed
def eyes(v):
    return {"eyeBlinkLeft": v, "eyeBlinkRight": v}


def eyes_ready():
    e, c = EyesClosed({"threshold": 0.5, "min_s": 0.7, "max_s": 2.0}, {"hold_s": 3.0}), Clock()
    assert c.run(lambda t: e.update(eyes(0.05), t), 4) == []
    return e, c


def test_normal_blink_ignored():
    e, c = eyes_ready()
    for _ in range(5):
        assert c.run(lambda t: e.update(eyes(0.9), t), 0.2) == []
        assert c.run(lambda t: e.update(eyes(0.05), t), 1.0) == []


def test_long_blink_chooses():
    e, c = eyes_ready()
    assert c.run(lambda t: e.update(eyes(0.9), t), 1.0) == ["ready"]
    assert c.run(lambda t: e.update(eyes(0.05), t), 0.3) == ["choose"]


def test_eyes_closed_3s_emergency_no_choose():
    e, c = eyes_ready()
    assert c.run(lambda t: e.update(eyes(0.9), t), 3.5) == ["ready", "emergency"]
    assert c.run(lambda t: e.update(eyes(0.9), t), 3.0) == []               # not repeated
    assert c.run(lambda t: e.update(eyes(0.05), t), 0.3) == []              # and no choose on opening


def test_eyes_cancel_keeps_emergency_possible_but_no_choose():
    e, c = eyes_ready()
    c.run(lambda t: e.update(eyes(0.9), t), 0.5)
    e.cancel()
    # closure continues unseen-start: a long blink may NOT choose ...
    assert c.run(lambda t: e.update(eyes(0.9), t), 1.0) == []
    assert c.run(lambda t: e.update(eyes(0.05), t), 0.3) == []
    # ... but a fully seen 3 s closure after a cancel still raises HELP
    c.run(lambda t: e.update(eyes(0.9), t), 0.2)
    e.cancel()
    assert "emergency" in c.run(lambda t: e.update(eyes(0.9), t), 3.2)


# ------------------------------------------------------------------------------------------- ShortLong
def test_shortlong():
    s, c = ShortLong({"gesture": "brow_raise", "threshold": 0.3, "min_s": 0.15, "choose_s": 1.0}), Clock()
    assert c.run(lambda t: s.update({"browInnerUp": 0.05}, t), 4) == []
    up, down = {"browInnerUp": 0.8}, {"browInnerUp": 0.05}
    assert c.run(lambda t: s.update(up, t), 0.05) == []              # too quick: nothing
    assert c.run(lambda t: s.update(down, t), 0.5) == []
    assert c.run(lambda t: s.update(up, t), 0.4) == []
    assert c.run(lambda t: s.update(down, t), 0.3) == ["next"]       # quick = next on release
    assert c.run(lambda t: s.update(up, t), 1.3) == ["ready", "choose"]
    assert c.run(lambda t: s.update(down, t), 0.3) == []             # no extra next after a choose
    c.run(lambda t: s.update(up, t), 0.5)
    s.cancel()
    assert c.run(lambda t: s.update(up, t), 2) == []                 # cancelled hold needs release
    assert c.run(lambda t: s.update(down, t), 0.3) == []


def test_other_modes_cancel():
    m, w, c = MouthSwitches({}), Winks({}), Clock()
    c.run(lambda t: (m.update({}, t), w.update({}, t))[1], 4)
    m.cancel()
    w.cancel()
    assert c.run(lambda t: m.update({"mouthPucker": 0.9}, t), 2) == []
    assert c.run(lambda t: w.update({"eyeBlinkLeft": 0.9}, t), 2) == []


# ------------------------------------------------------------------------------------------- quality
GOOD = {"face": True, "frame_brightness": 120, "brightness": 120, "face_frac": 0.3, "offscreen": 0.0,
        "yaw": 5.0, "pitch": -3.0, "sharpness": 150.0, "jitter": 0.003}


@pytest.mark.parametrize("change,state", [
    ({}, "ok"),
    ({"face": False}, "no_face"),
    ({"face": False, "frame_brightness": 10}, "too_dark"),
    ({"brightness": 20}, "too_dark"),
    ({"brightness": 240}, "too_bright"),
    ({"face_frac": 0.05}, "too_far"),
    ({"face_frac": 0.8}, "too_close"),
    ({"yaw": 50}, "turned_away"),
    ({"pitch": -50}, "turned_away"),
    ({"sharpness": 5.0}, "blurry"),
    ({"jitter": 0.2}, "low_confidence"),
    ({"offscreen": 0.5}, "low_confidence"),
])
def test_classify_quality(change, state):
    s, msg = classify_quality({**GOOD, **change})
    assert s == state
    assert (msg == "") == (state == "ok")


def test_classify_hysteresis():
    m = {**GOOD, "brightness": 47}                     # just above the 45 limit
    assert classify_quality(m, prev="ok")[0] == "ok"
    assert classify_quality(m, prev="too_dark")[0] == "too_dark"   # must get clearly brighter to leave


def test_classify_reads_patient_overrides():
    assert classify_quality({**GOOD, "pitch": 40}, {"max_pitch": 50})[0] == "ok"


def test_gate_starts_frozen_then_reacquire_delay():
    g = QualityGate()
    assert g.frozen
    feeds = [g.update("ok", i * DT)[0] for i in range(int(0.45 * FPS))]
    assert not any(feeds)
    assert g.update("ok", 0.55) == (True, False)
    assert g.quality == "ok" and not g.frozen


def test_gate_short_glitch_skips_frames_only():
    g = QualityGate()
    g.update("ok", 0.0)
    g.update("ok", 1.0)
    assert g.update("no_face", 1.1) == (False, False)
    assert g.update("no_face", 1.3) == (False, False)
    assert g.quality == "ok"                            # not shown to the patient: too short
    assert g.update("ok", 1.35) == (True, False)        # straight back, no re-acquire freeze


def test_gate_freeze_cancel_and_reacquire():
    g = QualityGate()
    g.update("ok", 0.0)
    g.update("ok", 1.0)
    g.update("too_dark", 2.0, "dark!")
    assert g.update("too_dark", 2.35, "dark!") == (False, True)     # cancel exactly once
    assert g.update("too_dark", 2.5) == (False, False)
    assert g.frozen and g.quality == "too_dark" and g.msg
    assert g.update("ok", 3.0) == (False, False)
    assert g.reacquiring
    assert g.update("ok", 3.4) == (False, False)
    assert g.update("ok", 3.55) == (True, False)


# ------------------------------------------------------------------------------------------- recalibration
def test_recalibrator_learns_then_detects_light_change():
    r = Recalibrator()
    m = {**GOOD, "center": (0.5, 0.5)}
    t = 0.0
    while t < 2.1:
        assert r.update(m, t) is None
        t += DT
    assert not r.calibrating and r.ref["brightness"] == pytest.approx(120)
    # +20%: ignored
    for _ in range(int(3 * FPS)):
        assert r.update({**m, "brightness": 144}, t) is None
        t += DT
    # -40% but only for 1 s: ignored
    for _ in range(int(1 * FPS)):
        assert r.update({**m, "brightness": 72}, t) is None
        t += DT
    r.update(m, t)
    out = [r.update({**m, "brightness": 72}, t + i * DT) for i in range(int(2.2 * FPS))]
    assert "lighting" in out and r.calibrating and r.reason == "lighting"


def test_recalibrator_moved_pending_and_fresh():
    r = Recalibrator()
    m = {**GOOD, "center": (0.5, 0.5)}
    for i in range(int(2.1 * FPS)):
        r.update(m, i * DT)
    t = 3.0
    assert r.update({**m, "center": (0.7, 0.5)}, t) is None
    assert r.pending
    assert r.update({**m, "center": (0.7, 0.5)}, t + 1.05) == "moved"
    # relearn at the new place, then a re-acquired face somewhere else -> immediate
    for i in range(int(2.1 * FPS)):
        r.update({**m, "center": (0.7, 0.5)}, 5 + i * DT)
    assert not r.calibrating
    assert r.update({**m, "face_frac": 0.45}, 10, live=False, fresh=True) == "moved"


# ------------------------------------------------------------------------------------------- FaceInput.process (fake MediaPipe results)
class P:
    def __init__(self, x, y):
        self.x, self.y = x, y


def fake_landmarks(shift=0.0, dx=0.0, scale=1.0):
    rng = np.random.default_rng(1)
    pts = [P(0.5 + dx + (a - 0.5) * scale, 0.5 + (b - 0.5) * scale)
           for a, b in rng.uniform([0.36, 0.3], [0.64, 0.7], size=(478, 2))]

    def put(i, x, y):
        pts[i] = P(0.5 + dx + (x - 0.5) * scale, 0.5 + (y - 0.5) * scale)

    put(234, 0.35, 0.5); put(454, 0.65, 0.5)                  # temples: face width 0.3
    put(1, 0.5, 0.52); put(168, 0.5, 0.42); put(4, 0.5, 0.5); put(6, 0.5, 0.44); put(197, 0.5, 0.47)
    put(33, 0.40, 0.42); put(133, 0.46, 0.42); put(362, 0.54, 0.42); put(263, 0.60, 0.42); put(152, 0.5, 0.7)
    for i, y in ((13, 0.6), (14, 0.61), (0, 0.58), (17, 0.63)):
        put(i, 0.5 + shift * 0.3, y)                          # MouthShift reads `shift` directly
    return pts


def fake_result(face=True, shift=0.0, brow=REST_BROW, blink=0.05, dx=0.0, scale=1.0):
    if not face:
        return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    bs = [SimpleNamespace(category_name=k, score=v) for k, v in
          {"browInnerUp": brow, "eyeBlinkLeft": blink, "eyeBlinkRight": blink, "mouthPucker": 0.1}.items()]
    return SimpleNamespace(face_landmarks=[fake_landmarks(shift, dx, scale)], face_blendshapes=[bs],
                           facial_transformation_matrixes=[np.eye(4)])


_RNG = np.random.default_rng(0)
_NOISE = _RNG.integers(-40, 40, size=(240, 320, 3))


def frame(brightness=120):
    return np.clip(_NOISE + brightness, 0, 255).astype(np.uint8)


class Sim:
    def __init__(self, mode="lips"):
        self.events = []
        self.fi = fi.FaceInput({}, {"input": mode, "scan_mode": "step", "lips": LIPS}, self.events.append)
        self.t = 0.0

    def run(self, seconds, light=120, **kw):
        start = len(self.events)
        for _ in range(int(round(seconds * FPS))):
            res = fake_result(**kw)
            self.fi.process(frame(light), res, self.t)
            self.t += DT
        return self.events[start:]


def ready_sim(mode="lips"):
    s = Sim(mode)
    assert s.run(4) == []
    assert s.fi.gate.quality == "ok" and not s.fi.frozen and not s.fi.recal.calibrating
    return s


def test_process_lips_end_to_end():
    s = ready_sim()
    assert s.run(0.5, shift=0.03) == ["prev"]
    s.run(0.3)
    assert s.run(0.5, shift=-0.03) == ["next"]
    s.run(0.3)
    assert s.run(1.0, brow=UP) == ["ready", "choose"]


def test_startup_calibration_is_frozen():
    s = Sim()
    assert s.fi.levels()["calibrating"] and s.fi.levels()["frozen"]
    assert s.run(2.0, shift=0.03, brow=UP) == []          # gestures during start-up never fire


def test_quality_gate_suppresses_and_cancels_holds():
    s = ready_sim()
    s.run(0.15, shift=0.03)                               # lip hold in progress (needs 0.2 s)
    assert s.fi.lips.mv_state == "prev"
    assert s.run(1.0, light=15, shift=0.03) == []         # too dark: frozen, hold cancelled
    lv = s.fi.levels()
    assert lv["quality"] == "too_dark" and lv["frozen"] and "dark" in lv["quality_msg"]
    assert s.fi.lips.mv_state is None and s.fi.lips.progress(s.t) == 0.0
    # picture back, lips still pushed: re-acquire freeze, then still nothing until lips return to centre
    assert s.run(1.5, shift=0.03) == []
    assert s.fi.levels()["quality"] == "ok" and not s.fi.levels()["frozen"]
    s.run(0.3)
    assert s.run(0.5, shift=0.03) == ["prev"]


def test_no_events_while_face_lost_and_reacquire_freeze():
    s = ready_sim()
    assert s.run(1.0, face=False) == []
    assert s.fi.levels()["quality"] == "no_face" and s.fi.levels()["quality_msg"]
    # face back with eyebrows already up: the reacquire freeze + relax rule => no choose
    assert s.run(0.4, brow=UP) == []
    assert s.fi.gate.frozen
    assert s.run(2.0, brow=UP) == []
    s.run(0.5)
    assert s.run(1.0, brow=UP) == ["ready", "choose"]


def test_bad_frames_do_not_update_baselines():
    s = ready_sim()
    n = len(s.fi.lips.pbase.hist)
    s.run(1.0, light=15, brow=0.95)
    assert len(s.fi.lips.pbase.hist) == n                  # dark frames never reached the baseline


def test_emergency_still_works_through_quality_gate():
    s = ready_sim()
    assert s.run(3.5, blink=0.9) == ["emergency"]


def test_auto_recalibrate_on_light_change():
    s = ready_sim()
    old_base, old_shift = s.fi.lips.pbase, s.fi.shift
    assert s.run(2.5, light=70, shift=0.03)[:1] == ["prev"]      # still ok quality; lips fire before recal
    lv = s.fi.levels()
    assert lv["calibrating"] and lv["calibrate_reason"] == "lighting" and lv["frozen"] and lv["calibrate_msg"]
    assert s.fi.lips.pbase is not old_base and s.fi.shift is not old_shift      # baselines reset
    assert s.run(2.0, light=70) == []
    assert not s.fi.levels()["calibrating"] and s.fi.levels()["recalibrations"] == 1


def test_auto_recalibrate_when_repositioned():
    s = ready_sim()
    assert s.run(0.8, dx=0.2, shift=0.03) == []           # moved: lips frozen while 'pending'
    s.run(0.4, dx=0.2)
    lv = s.fi.levels()
    assert lv["calibrating"] and lv["calibrate_reason"] == "moved"


def test_reacquired_elsewhere_recalibrates_immediately():
    s = ready_sim()
    s.run(1.0, face=False)
    s.run(0.2, scale=1.5)
    assert s.fi.levels()["calibrating"] and s.fi.levels()["calibrate_reason"] == "moved"


def test_levels_keeps_old_keys_and_adds_new():
    s = ready_sim()
    lv = s.fi.levels()
    old = {"present", "mode", "all", "mouth_shift", "lips_state", "lips_progress", "lips_left", "lips_right",
           "lips_pucker", "lips_confirm", "one_gesture", "one_thr", "step", "sl_value", "sl_progress", "mouth",
           "mouth_active", "mouth_progress", "wink_left", "wink_right", "wink_side", "wink_held_s",
           "wink_choose_s", "next", "next_hold", "eyes_closed_s", "choose_min", "choose_max", "help_s",
           "next_gesture"}
    new = {"quality", "quality_msg", "quality_raw", "frozen", "calibrating", "calibrate_reason",
           "calibrate_msg", "recalibrations", "quality_detail"}
    assert old | new <= set(lv)


@pytest.mark.parametrize("mode", ["one", "winks", "mouth", "pucker_blink"])
def test_other_modes_run(mode):
    s = ready_sim(mode)
    s.run(1.0, brow=UP, blink=0.9)
    s.run(1.0, face=False)
    s.run(1.0)
    assert set(s.events) <= {"prev", "next", "choose", "ready", "emergency"}


# ------------------------------------------------------------------------------------------- real MediaPipe, fake camera
def test_faceinput_runs_headless_with_fake_source():
    cv2 = pytest.importorskip("cv2")
    try:
        from ultralytics.utils import ASSETS
    except Exception:
        pytest.skip("ultralytics sample image not available")
    root = Path(fi.__file__).resolve().parent
    if not (root / "face_landmarker.task").exists():
        pytest.skip("face model missing")
    img = cv2.flip(cv2.imread(str(ASSETS / "zidane.jpg")), 1)[10:410, 0:577]
    img = cv2.resize(img, (1280, int(1280 * img.shape[0] / img.shape[1])))

    class Source:
        def read(self):
            time.sleep(1 / 30)
            return True, img.copy()

    events = []
    f = fi.FaceInput({}, {"input": "lips"}, events.append, source=Source())
    f.start()
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not (f.frames > 20 and f.jpeg):
            time.sleep(0.1)
    finally:
        f.running = False
        f.join(timeout=5)
    assert f.frames > 20 and f.jpeg
    lv = f.levels()
    assert lv["present"] and lv["quality_raw"] == "ok", lv
    assert events == []


def test_mouth_shift_never_stuck_after_rest_drift():
    """If the resting lip position drifts (head moved), a 'pushed' reading must not last forever."""
    from types import SimpleNamespace as P
    from face_input import MouthShift, LipSwitches
    ms = MouthShift()
    L = LipSwitches({"confirm": "brow_raise"})

    def lm(mouth_x):
        pts = [P(x=0.5, y=0.5) for _ in range(478)]
        pts[234], pts[454] = P(x=0.3, y=0.5), P(x=0.7, y=0.5)
        for i in (13, 14, 0, 17):
            pts[i] = P(x=mouth_x, y=0.6)
        return pts

    t, events = 0.0, []
    for _ in range(40):                       # learn rest at the midline
        ms.update(lm(0.5), t); t += 0.1
    for _ in range(80):                       # rest drifts: lips now read "right" for 8 s without a real push
        s = ms.update(lm(0.5 - 0.012), t)
        events += L.update(s, {"browInnerUp": 0.0}, t); t += 0.1
    assert abs(ms.value) < 0.012              # adopted the new rest
    assert L.mv_state is None                 # re-armed: not stuck on "next"
    for _ in range(5):                        # a real push to the right still works afterwards
        s = ms.update(lm(0.5 - 0.012 - 0.03), t)
        events += L.update(s, {"browInnerUp": 0.0}, t); t += 0.1
    assert events.count("next") >= 1


def test_lips_rearm_quickly_after_partial_return():
    """After a push, coming back about halfway must re-arm so the next push works straight away."""
    from face_input import LipSwitches
    L = LipSwitches({"confirm": "brow_raise"})
    t, ev = 0.0, []
    def run(shift, sec):
        nonlocal t
        for _ in range(int(sec * 30)):
            ev.extend(L.update(shift, {"browInnerUp": 0.0}, t)); t += 1 / 30
    run(0.0, 3.0)
    run(-0.04, 0.4); run(-0.013, 0.2)     # push right, lips only come back part of the way
    run(-0.04, 0.4); run(-0.013, 0.2)     # push right again
    run(0.04, 0.4); run(0.0, 0.3)         # then left
    assert [e for e in ev if e in ("prev", "next")] == ["next", "next", "prev"]
