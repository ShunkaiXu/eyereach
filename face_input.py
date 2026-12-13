"""Face gestures -> switch events for the patient screen. No gaze: only deliberate gestures.

    next       e.g. lip pucker held briefly            -> move the highlight
    choose     long blink: eyes closed 0.7-2.0 s       -> choose the highlighted tile
    emergency  eyes closed 3 s or more                 -> HELP from anywhere

Every gesture is measured against this person's own resting face (learned continuously),
so a face that looks a bit 'puckered' at rest doesn't trigger anything.

Robustness (for a real patient, not a demo):
    FaceQuality + classify_quality  per frame: ok | no_face | too_dark | too_bright | too_far | too_close |
                                    turned_away | low_confidence | blurry
    QualityGate                     bad quality (for bad_s) FREEZES every gesture: nothing fires, holds are
                                    cancelled, baselines only ever see good frames; after the face comes back
                                    everything stays frozen for reacquire_s more.
    Recalibrator                    lighting changed a lot (for ~2 s) or patient repositioned -> forget the
                                    resting face and learn it again (frozen while learning).
All gesture classes take synthetic time (`now`) so they are unit-tested without a camera (tests/test_gestures.py).
"""
import math
import os
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

BLENDSHAPE = {
    "mouth_pucker": lambda b: b.get("mouthPucker", 0.0),
    "brow_raise": lambda b: b.get("browInnerUp", 0.0),
    "mouth_open": lambda b: b.get("jawOpen", 0.0),
    "eye_squeeze": lambda b: (b.get("eyeSquintLeft", 0.0) + b.get("eyeSquintRight", 0.0)) / 2,
    "smile": lambda b: (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0)) / 2,
    "mouth_left": lambda b: b.get("mouthLeft", 0.0),     # patient's own left
    "mouth_right": lambda b: b.get("mouthRight", 0.0),
}


class Baseline:
    """Rolling 20th percentile of the last 15 s = this person's resting level."""

    def __init__(self):
        self.hist, self.base, self._t = deque(), 0.0, 0.0

    def __call__(self, v, now):
        self.hist.append((now, v))
        while self.hist and now - self.hist[0][0] > 15:
            self.hist.popleft()
        if now - self._t > 0.5 and len(self.hist) > 20:
            self._t = now
            self.base = min(0.85, float(np.percentile([x for _, x in self.hist], 20)))
        if now - self.hist[0][0] < 2.0:        # still learning this face: don't trigger anything yet
            return 0.0
        return max(0.0, (v - self.base) / (1.0 - self.base))


class HoldGesture:
    """Fires once when held above threshold for hold_s; must be released before it fires again."""

    def __init__(self, spec):
        self.name = spec.get("gesture", "mouth_pucker")
        self.thr = float(spec.get("threshold", 0.5))
        self.hold = float(spec.get("hold_s", 0.4))
        self.base = Baseline()
        self.value, self.since, self.fired = 0.0, None, False
        self.need_release = False

    def cancel(self):
        """Face lost / bad picture: drop the hold; the gesture must be released before it can fire again."""
        self.since, self.fired, self.need_release = None, False, True

    def update(self, bs, now):
        self.value = self.base(BLENDSHAPE[self.name](bs), now)
        if self.need_release:
            if self.value < self.thr * 0.7:
                self.need_release = False
            return False
        if self.value >= self.thr:
            if self.since is None:
                self.since = now
            if not self.fired and now - self.since >= self.hold:
                self.fired = True
                return True
        elif self.value < self.thr * 0.7:
            self.since, self.fired = None, False
        return False

    def progress(self, now):
        if self.fired:
            return 1.0
        return 0.0 if self.since is None else min(1.0, (now - self.since) / self.hold)


class EyesClosed:
    """Long blink (choose) on release if closed min_s..max_s; emergency if closed >= help_s."""

    def __init__(self, choose_spec, help_spec):
        self.thr = float(choose_spec.get("threshold", 0.5))
        self.min_s = float(choose_spec.get("min_s", 0.7))
        self.max_s = float(choose_spec.get("max_s", 2.0))
        self.help_s = float(help_spec.get("hold_s", 3.0))
        self.base = Baseline()
        self.since, self.help_fired, self.value, self.ready_sent = None, False, 0.0, False
        self.need_open = False      # set by cancel(): eyes must be seen open before a long blink can choose
        self.partial = False        # this closure began while we couldn't see -> never 'choose' on it

    def cancel(self):
        """Drop the closure in progress. The HELP alarm can still fire on a fresh, fully seen 3 s count;
        it is not repeated for a closure that already raised it."""
        self.since, self.ready_sent, self.need_open = None, False, True

    def update(self, bs, now):
        raw = min(bs.get("eyeBlinkLeft", 0.0), bs.get("eyeBlinkRight", 0.0))
        self.value = self.base(raw, now)
        events = []
        if self.value < self.thr * 0.7:
            self.need_open = False
            if self.since is None:
                self.help_fired = False
        if self.value >= self.thr:
            if self.since is None:
                self.since, self.ready_sent, self.partial = now, False, self.need_open
            if not self.ready_sent and not self.partial and now - self.since >= self.min_s:
                self.ready_sent = True
                events.append("ready")          # sound cue: "open your eyes now to choose"
            if not self.help_fired and now - self.since >= self.help_s:
                self.help_fired = True
                events.append("emergency")
        elif self.value < self.thr * 0.7 and self.since is not None:
            d = now - self.since
            if self.min_s <= d <= self.max_s and not self.help_fired and not self.partial:
                events.append("choose")
            self.since, self.help_fired, self.partial = None, False, False
        return events

    def closed_s(self, now):
        return 0.0 if self.since is None else now - self.since


class MouthShift:
    """Where the lips physically are, left/right of the face's midline (face-mesh points, not blendshapes).
    + = moved to the patient's LEFT. Measured against this person's own resting position."""

    def __init__(self, stuck_s=4.0):
        self.hist, self.rest, self._t, self.value = deque(), 0.0, 0.0, 0.0
        self.off_since, self.stuck_s, self.rest_resets = None, stuck_s, 0

    def update(self, lm, now):
        nose_top, nose_tip = lm[168], lm[1]
        lc, rc = lm[234], lm[454]
        mouth_x = (lm[13].x + lm[14].x + lm[0].x + lm[17].x) / 4
        width = abs(rc.x - lc.x) + 1e-6
        raw = (mouth_x - (nose_top.x + nose_tip.x) / 2) / width     # unmirrored image: patient's left = +x
        if not self.hist or now - self.hist[0][0] < 2.0:            # first 2 s: learn where "rest" is
            self.hist.append((now, raw))
            self.rest = float(np.median([x for _, x in self.hist]))
            self.value = 0.0
            return 0.0
        if abs(raw - self.rest) < 0.008:                            # near rest: follow slow drift (posture)
            self.rest += 0.02 * (raw - self.rest)
        v = raw - self.rest
        # Nobody holds their lips to one side for long: if it reads "pushed" for > stuck_s, the resting position
        # has moved (head turned a little, light changed) -> adopt it as the new rest, so we never get stuck.
        if abs(v) > 0.012:
            if self.off_since is None:
                self.off_since = now
            elif now - self.off_since > self.stuck_s:
                self.rest, v, self.off_since = raw, 0.0, None
                self.rest_resets += 1
        else:
            self.off_since = None
        self.value = v
        return self.value


class LipSwitches:
    """Lips pushed to the patient's left -> 'prev', to the right -> 'next', straight pucker held -> 'choose'.
    Uses the real lip position (face mesh) for direction and the pucker blendshape for choose."""

    def __init__(self, spec):
        self.move = float(spec.get("move", 0.018))           # lip shift (fraction of face width) to move
        self.center = float(spec.get("center", 0.012))       # pucker must be this centred to count as choose
        self.move_hold = float(spec.get("move_hold_s", 0.2))
        self.pucker_thr = float(spec.get("pucker", 0.5))
        # what confirms: "brow_raise" (eyebrows up and hold) or "mouth_pucker" (straight pucker and hold)
        self.confirm = spec.get("confirm", "brow_raise")
        self.confirm_thr = float(spec.get("confirm_threshold", 0.4))
        self.choose_hold = float(spec.get("choose_hold_s", 0.5))
        self.pbase = Baseline()
        self.state, self.since, self.fired = None, 0.0, False
        self.shift, self.pucker = 0.0, 0.0
        self.choose_armed = True       # confirm only counts if it starts from a relaxed face
        self.mv_state, self.mv_since, self.mv_fired = None, 0.0, False
        self.cf_since, self.cf_fired = None, False
        self.mv_armed = True           # cleared by cancel(): lips must be seen back in the middle first

    def cancel(self):
        """Face lost / bad picture: drop both holds. Lips must come back to the middle and the eyebrows
        must relax before either switch can fire again (a re-acquired face can't trigger anything)."""
        self.mv_state, self.mv_since, self.mv_fired, self.mv_armed = None, 0.0, False, False
        self.cf_since, self.cf_fired, self.choose_armed = None, False, False
        self.state, self.since, self.fired = None, 0.0, False

    def update(self, shift, bs, now):
        """Two independent switches: lips (left/right) and the confirm gesture (eyebrows or pucker)."""
        self.shift = shift
        events = []
        # --- lips: move left / right; re-arms as soon as the lips are back in the middle
        # release point is relative to how far the lips were pushed: coming back about halfway (or crossing
        # to the other side) re-arms at once, so the next push works without waiting for a perfect centre
        if self.mv_state in ("prev", "next"):
            self.mv_peak = max(getattr(self, "mv_peak", 0.0), abs(shift))
        release = min(self.move * 0.8, max(self.move * 0.6, getattr(self, "mv_peak", 0.0) * 0.5))
        crossed = (self.mv_state == "prev" and shift < 0) or (self.mv_state == "next" and shift > 0)
        if shift >= self.move:
            mv = "prev"
        elif shift <= -self.move:
            mv = "next"
        elif abs(shift) < release or crossed:
            mv = None
        else:
            mv = self.mv_state
        if abs(shift) < release or crossed:
            self.mv_armed = True
            if mv is None:
                self.mv_peak = 0.0
        if not self.mv_armed:
            mv = None
        if mv != self.mv_state:
            self.mv_state, self.mv_since, self.mv_fired = mv, now, False
        if mv and not self.mv_fired and now - self.mv_since >= self.move_hold:
            self.mv_fired = True
            events.append(mv)
            if self.confirm == "mouth_pucker":
                self.choose_armed = False      # returning from a side push passes through a pucker
        # --- confirm: eyebrows up (or straight pucker) held for choose_hold
        if self.confirm == "mouth_pucker":
            self.pucker = self.pbase(bs.get("mouthPucker", 0.0), now)
            on = self.pucker >= self.pucker_thr and abs(shift) <= self.center
            off = self.pucker < self.pucker_thr * 0.5 and abs(shift) < self.move * 0.45
        else:
            self.pucker = self.pbase(BLENDSHAPE[self.confirm](bs), now)
            on = self.pucker >= self.confirm_thr
            off = self.pucker < self.confirm_thr * 0.6
        if off:
            self.choose_armed, self.cf_since, self.cf_fired = True, None, False
        elif on and self.choose_armed:
            if self.cf_since is None:
                self.cf_since = now
            if not self.cf_fired and now - self.cf_since >= self.choose_hold:
                self.cf_fired = True
                events += ["ready", "choose"]
        # for the screen
        self.state = "choose" if (self.cf_since is not None and not off) else self.mv_state
        self.since = self.cf_since if self.state == "choose" else self.mv_since
        self.fired = self.cf_fired if self.state == "choose" else self.mv_fired
        return events

    def progress(self, now):
        if not self.state:
            return 0.0
        hold = self.choose_hold if self.state == "choose" else self.move_hold
        return 1.0 if self.fired else min(1.0, (now - self.since) / hold)


class ShortLong:
    """One gesture, two meanings: a quick one = 'next' (on release), held for choose_s = 'choose'."""

    def __init__(self, spec):
        self.name = spec.get("gesture", "brow_raise")
        self.thr = float(spec.get("threshold", 0.3))
        self.min_s = float(spec.get("min_s", 0.15))
        self.choose_s = float(spec.get("choose_s", 1.0))
        self.base = Baseline()
        self.value, self.since, self.chosen = 0.0, None, False
        self.need_release = False

    def cancel(self):
        self.since, self.chosen, self.need_release = None, False, True

    def update(self, bs, now):
        self.value = self.base(BLENDSHAPE[self.name](bs), now)
        if self.need_release:
            if self.value < self.thr * 0.7:
                self.need_release = False
            return []
        if self.value >= self.thr:
            if self.since is None:
                self.since, self.chosen = now, False
            if not self.chosen and now - self.since >= self.choose_s:
                self.chosen = True
                return ["ready", "choose"]
        elif self.value < self.thr * 0.7 and self.since is not None:
            d, chosen = now - self.since, self.chosen
            self.since, self.chosen = None, False
            if not chosen and d >= self.min_s:
                return ["next"]
        return []

    def progress(self, now):
        return 0.0 if self.since is None else min(1.0, (now - self.since) / self.choose_s)


class MouthSwitches:
    """Three mouth switches; only the strongest one counts (so a pucker that drifts sideways doesn't move).
    mouth to the left  -> 'prev'      mouth to the right -> 'next'      pucker held -> 'choose'"""

    def __init__(self, spec):
        # sideways mouth gives much smaller readings than a pucker, so each switch has its own bar
        self.thr_side = float(spec.get("side_threshold", 0.15))
        self.thr = float(spec.get("threshold", 0.4))          # pucker
        self.margin = float(spec.get("margin", 0.05))
        self.hold = {"prev": float(spec.get("move_hold_s", 0.3)), "next": float(spec.get("move_hold_s", 0.3)),
                     "choose": float(spec.get("choose_hold_s", 0.5))}
        self.src = {"prev": "mouth_left", "next": "mouth_right", "choose": "mouth_pucker"}
        self.base = {k: Baseline() for k in self.src}
        self.vals = {k: 0.0 for k in self.src}
        self.active, self.since, self.fired = None, None, False
        self.need_release = False

    def cancel(self):
        self.active, self.since, self.fired, self.need_release = None, None, False, True

    def update(self, bs, now):
        self.vals = {k: self.base[k](BLENDSHAPE[g](bs), now) for k, g in self.src.items()}
        # compare each switch against its own bar, then take the one that's furthest over it
        score = {k: v / (self.thr if k == "choose" else self.thr_side) for k, v in self.vals.items()}
        if self.need_release:
            if max(score.values()) < 0.6:
                self.need_release = False
            return []
        order = sorted(score, key=score.get, reverse=True)
        top, second = order[0], order[1]
        if score[top] >= 1.0 and score[top] - score[second] >= self.margin * 3:
            active = top
        elif max(score.values()) < 0.6:
            active = None
        else:
            active = self.active                      # in between: keep what we had (no flicker)
        if active != self.active:
            self.active, self.since, self.fired = active, now, False
        if self.active and not self.fired and now - self.since >= self.hold[self.active]:
            self.fired = True
            return [self.active] if self.active != "choose" else ["ready", "choose"]
        return []

    def progress(self, now):
        if not self.active:
            return 0.0
        return 1.0 if self.fired else min(1.0, (now - self.since) / self.hold[self.active])


class Winks:
    """One eye closed, the other open (so the patient can still see).
    short wink (min_s..move_max_s) -> 'prev' (left eye) / 'next' (right eye), on release
    held wink >= choose_s           -> 'choose' (fires while held, with a 'ready' cue)"""

    def __init__(self, spec):
        self.thr = float(spec.get("threshold", 0.5))      # the winking eye: this closed (relative to rest)
        self.open_max = float(spec.get("other_open_max", 0.35))   # the other eye must stay this open
        self.min_s = float(spec.get("min_s", 0.2))
        self.move_max_s = float(spec.get("move_max_s", 1.0))
        self.choose_s = float(spec.get("choose_s", 1.2))
        self.bl, self.br = Baseline(), Baseline()
        self.left = self.right = 0.0
        self.side, self.since, self.chosen = None, None, False
        self.need_release = False

    def cancel(self):
        self.side, self.since, self.chosen, self.need_release = None, None, False, True

    def update(self, bs, now):
        self.left = self.bl(bs.get("eyeBlinkLeft", 0.0), now)      # patient's own left eye
        self.right = self.br(bs.get("eyeBlinkRight", 0.0), now)
        if self.left >= self.thr and self.right <= self.open_max:
            side = "left"
        elif self.right >= self.thr and self.left <= self.open_max:
            side = "right"
        else:
            side = None
        if self.need_release:
            if side is None:
                self.need_release = False
            return []
        events = []
        if side != self.side:
            # wink ended (or switched): short wink = move
            if self.side and self.since is not None and not self.chosen:
                d = now - self.since
                if self.min_s <= d <= self.move_max_s:
                    events.append("prev" if self.side == "left" else "next")
            self.side, self.since, self.chosen = side, (now if side else None), False
        elif side and not self.chosen and now - self.since >= self.choose_s:
            self.chosen = True
            events += ["ready", "choose"]
        return events

    def held_s(self, now):
        return 0.0 if self.since is None else now - self.since


# ---------------------------------------------------------------------------------------------------------
# Picture quality: is the face good enough to trust any gesture reading?

QUALITY_MSG = {
    "ok": "",
    "no_face": "Can't see your face",
    "too_dark": "Can't see your face - it's too dark",
    "too_bright": "Too much light on your face",
    "too_far": "Move a little closer",
    "too_close": "Move a little further back",
    "turned_away": "Turn your face towards the screen",
    "low_confidence": "Your face is hard to see - hold still",
    "blurry": "The picture is blurry - hold still",
}
MSG_OFFSCREEN = "Move your face to the middle of the picture"

QUALITY_DEFAULTS = {
    "bad_s": 0.3,            # bad picture this long -> freeze gestures (shorter glitches: frame just skipped)
    "reacquire_s": 0.5,      # after the face is good again, stay frozen this long
    "min_brightness": 45.0,    # face-region mean luma (0..255)
    "max_brightness": 215.0,
    "min_face_frac": 0.10,   # face width (temple to temple) as a fraction of the frame width
    "max_face_frac": 0.65,
    "max_offscreen": 0.15,   # fraction of the key face points outside the picture
    "max_yaw": 35.0,         # degrees, head turned left/right
    "max_pitch": 35.0,       # degrees, head tilted up/down (camera above/below a bed: raise this)
    "min_sharpness": 15.0,   # brightness-normalised Laplacian variance of the face (sharp webcam face ~100-300)
    "max_jitter": 0.05,      # landmark shake between frames, fraction of face width (normal ~0.003)
}

RECAL_DEFAULTS = {
    "enabled": True,
    "light_change": 0.30,    # face brightness changed by this fraction ...
    "light_s": 2.0,          # ... for this long -> relearn the resting face
    "size_change": 0.25,     # face size changed by this fraction (closer / further) ...
    "move": 0.12,            # ... or face centre moved this fraction of the frame ...
    "yaw_change": 15.0,      # ... or head turned this many degrees from where it was ...
    "move_s": 1.0,           # ... for this long -> patient was repositioned: relearn
    "learn_s": 2.0,          # learn the resting face this long (all gestures frozen meanwhile)
}

RIGID = (33, 133, 362, 263, 1, 4, 6, 168, 197, 152, 234, 454)   # eye corners, nose, chin, temples: not moved by gestures


def _spec(defaults, spec):
    out = dict(defaults)
    for k, v in (spec or {}).items():
        if k in out:
            out[k] = type(defaults[k])(v) if not isinstance(defaults[k], bool) else bool(v)
    return out


def head_angles(matrix):
    """(yaw, pitch) in degrees from MediaPipe's 4x4 facial transformation matrix (0, 0 = facing the camera)."""
    r = np.asarray(matrix, dtype=float)[:3, :3]
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return yaw, pitch


class FaceQuality:
    """Cheap per-frame measurements of the picture and the face in it (a few 0.1 ms)."""

    def __init__(self):
        self.prev, self.jitter = None, 0.0

    def measure(self, frame, lm, matrix=None):
        h, w = frame.shape[:2]
        st = max(1, w // 160)                     # strided subsample: brightness only, no need to resize
        m = {"face": lm is not None, "frame_brightness": float(frame[::st, ::st].mean())}
        if lm is None:
            self.prev, self.jitter = None, 0.0
            return m
        pts = np.array([(lm[i].x, lm[i].y) for i in RIGID], dtype=float)
        xs = np.array([p.x for p in lm]) * w
        ys = np.array([p.y for p in lm]) * h
        face_px = math.hypot((lm[454].x - lm[234].x) * w, (lm[454].y - lm[234].y) * h) + 1e-6
        m["face_frac"] = face_px / w
        m["center"] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        m["offscreen"] = float(np.mean(np.any((pts < 0.0) | (pts > 1.0), axis=1)))
        if matrix is not None:
            m["yaw"], m["pitch"] = head_angles(matrix)
        else:     # rough fallback: nose tip vs the middle of the temples
            s = (lm[1].x - (lm[234].x + lm[454].x) / 2) * w / (face_px / 2)
            m["yaw"], m["pitch"] = math.degrees(math.asin(max(-1.0, min(1.0, s)))), 0.0
        x0, x1 = int(max(0, xs.min())), int(min(w, xs.max()))
        y0, y1 = int(max(0, ys.min())), int(min(h, ys.max()))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            st = max(1, min(x1 - x0, y1 - y0) // 256)       # cheap pre-shrink, then a proper area resize
            g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(frame[y0:y1:st, x0:x1:st]), cv2.COLOR_BGR2GRAY),
                           (128, 128), interpolation=cv2.INTER_AREA)
            lum = float(g.mean())
            m["brightness"] = lum
            m["sharpness"] = float(cv2.Laplacian(g, cv2.CV_64F).var()) * (100.0 / max(lum, 10.0)) ** 2
        else:
            m["brightness"], m["sharpness"] = m["frame_brightness"], None
        p = pts * (w, h)
        p = (p - p.mean(axis=0)) / face_px            # shape only: ignores the whole head moving
        if self.prev is not None:
            d = float(np.linalg.norm(p - self.prev, axis=1).mean())
            self.jitter = 0.5 * self.jitter + 0.5 * d
        self.prev = p
        m["jitter"] = self.jitter
        return m


def classify_quality(m, spec=None, prev="ok"):
    """(state, message) for one frame's measurements. `prev` adds a 10% hysteresis so a reading sitting on
    a limit doesn't flicker in and out. Pure function: unit-tested without a camera."""
    q = _spec(QUALITY_DEFAULTS, spec)

    def k(state):                     # stricter limit to LEAVE a state than to enter it
        return 1.1 if prev == state else 1.0

    if not m.get("face"):
        if m.get("frame_brightness", 255) < q["min_brightness"] * k("too_dark"):
            return "too_dark", QUALITY_MSG["too_dark"]
        return "no_face", QUALITY_MSG["no_face"]
    b = m.get("brightness", 128)
    if b < q["min_brightness"] * k("too_dark"):
        return "too_dark", QUALITY_MSG["too_dark"]
    if b > q["max_brightness"] / k("too_bright"):
        return "too_bright", QUALITY_MSG["too_bright"]
    ff = m.get("face_frac", 0.3)
    if ff < q["min_face_frac"] * k("too_far"):
        return "too_far", QUALITY_MSG["too_far"]
    if ff > q["max_face_frac"] / k("too_close"):
        return "too_close", QUALITY_MSG["too_close"]
    if m.get("offscreen", 0.0) > q["max_offscreen"] / k("low_confidence"):
        return "low_confidence", MSG_OFFSCREEN
    if abs(m.get("yaw", 0.0)) > q["max_yaw"] / k("turned_away") or \
            abs(m.get("pitch", 0.0)) > q["max_pitch"] / k("turned_away"):
        return "turned_away", QUALITY_MSG["turned_away"]
    sh = m.get("sharpness")
    if sh is not None and sh < q["min_sharpness"] * k("blurry"):
        return "blurry", QUALITY_MSG["blurry"]
    if m.get("jitter", 0.0) > q["max_jitter"] / k("low_confidence"):
        return "low_confidence", QUALITY_MSG["low_confidence"]
    return "ok", ""


class QualityGate:
    """Decides, per frame, whether gestures may see this frame.

    update(raw_state, now) -> (feed, cancel)
      feed    True = give this frame to the gesture machines (and their baselines)
      cancel  True = quality just went bad: cancel every hold in progress now
    A bad frame is never fed. Bad for < bad_s: just skipped (holds keep going). Bad for >= bad_s: frozen,
    holds cancelled. Frozen until quality has been ok for reacquire_s (so a re-acquired face can't trigger).
    Starts frozen (nothing seen yet)."""

    def __init__(self, spec=None):
        q = _spec(QUALITY_DEFAULTS, spec)
        self.bad_s, self.reacquire_s = q["bad_s"], q["reacquire_s"]
        self.frozen, self.quality, self.msg, self.raw = True, "no_face", QUALITY_MSG["no_face"], "no_face"
        self.bad_since, self.ok_since = None, None

    @property
    def reacquiring(self):
        """Frozen, but the picture is good again: waiting out reacquire_s."""
        return self.frozen and self.ok_since is not None

    def update(self, raw, now, msg=None):
        self.raw = raw
        cancel = False
        if raw != "ok":
            self.ok_since = None
            if self.bad_since is None:
                self.bad_since = now
            if not self.frozen and now - self.bad_since >= self.bad_s:
                self.frozen, cancel = True, True
            if self.frozen:
                self.quality, self.msg = raw, msg if msg is not None else QUALITY_MSG.get(raw, "")
            return False, cancel
        self.bad_since = None
        if self.frozen:
            if self.ok_since is None:
                self.ok_since = now
            if now - self.ok_since >= self.reacquire_s:
                self.frozen, self.ok_since = False, None
                self.quality, self.msg = "ok", ""
        return not self.frozen, cancel


class Recalibrator:
    """Notices when the resting face learned so far no longer applies, and runs the (re)learning window.

    update(m, now, live, fresh) -> reason ('lighting' | 'moved') when the baselines must be reset, else None.
      m      FaceQuality measurements of a GOOD frame
      live   the frame is also fed to the gestures (learning time only counts on those frames)
      fresh  the face was just re-acquired: compare at once, no need to wait for move_s / light_s
    calibrating = learning the resting face (gestures frozen); starts True (reason 'start')."""

    def __init__(self, spec=None):
        r = _spec(RECAL_DEFAULTS, spec)
        self.enabled = r["enabled"]
        self.light_change, self.light_s = r["light_change"], r["light_s"]
        self.size_change, self.move, self.yaw_change, self.move_s = \
            r["size_change"], r["move"], r["yaw_change"], r["move_s"]
        self.learn_s = r["learn_s"]
        self.ref, self.count = None, 0
        self.calibrating, self.reason = True, "start"
        self._start, self._acc = None, []
        self.light_since = self.move_since = None

    @property
    def pending(self):
        """The face has moved a lot but not yet for move_s: don't trust lip positions meanwhile."""
        return self.move_since is not None

    def _changes(self, m):
        b0 = max(self.ref["brightness"], 1.0)
        light = abs(m.get("brightness", b0) - b0) / b0 > self.light_change
        size = abs(m.get("face_frac", self.ref["face_frac"]) / max(self.ref["face_frac"], 1e-6) - 1.0)
        c, c0 = m.get("center", self.ref["center"]), self.ref["center"]
        moved = (size > self.size_change or math.hypot(c[0] - c0[0], c[1] - c0[1]) > self.move
                 or abs(m.get("yaw", 0.0) - self.ref["yaw"]) > self.yaw_change)
        return light, moved

    def start(self, reason, now=None):
        self.calibrating, self.reason, self.count = True, reason, self.count + 1
        self._start, self._acc = None, []
        self.light_since = self.move_since = None

    def update(self, m, now, live=True, fresh=False):
        if self.calibrating:
            if not live:
                return None
            if self._start is None:
                self._start = now
            self._acc.append(m)
            if now - self._start >= self.learn_s:
                acc = self._acc
                self.ref = {"brightness": float(np.mean([a.get("brightness", 128) for a in acc])),
                            "face_frac": float(np.mean([a.get("face_frac", 0.3) for a in acc])),
                            "center": tuple(np.mean([a.get("center", (0.5, 0.5)) for a in acc], axis=0)),
                            "yaw": float(np.mean([a.get("yaw", 0.0) for a in acc]))}
                self.calibrating, self._acc = False, []
            return None
        if not self.enabled or self.ref is None:
            return None
        light, moved = self._changes(m)
        if fresh:
            reason = "moved" if moved else "lighting" if light else None
            if reason:
                self.start(reason)
            return reason
        if not live:
            return None
        self.light_since = (self.light_since or now) if light else None
        self.move_since = (self.move_since or now) if moved else None
        if self.move_since is not None and now - self.move_since >= self.move_s:
            self.start("moved")
            return "moved"
        if self.light_since is not None and now - self.light_since >= self.light_s:
            self.start("lighting")
            return "lighting"
        return None


CALIBRATE_MSG = {
    "start": "Learning your resting face - please relax",
    "lighting": "The light changed - learning your face again, please relax",
    "moved": "You moved - learning your face again, please relax",
}


class FaceInput(threading.Thread):
    def __init__(self, cfg, patient, emit, source=None):
        """source: optional object with read() -> (ok, bgr_frame) used instead of the webcam (tests)."""
        super().__init__(daemon=True)
        here = os.path.dirname(os.path.abspath(__file__))
        self.cam_index = cfg.get("mac", {}).get("camera_index", 0)
        self.model = os.path.join(here, cfg.get("mac", {}).get("face_model", "face_landmarker.task"))
        self.emit = emit                          # emit(event_name) - called from this thread
        self.source = source
        self.patient = patient
        self.mode = patient.get("input", "one")             # one | mouth | winks | pucker_blink
        if self.mode == "pucker":
            self.mode = "one"                                # old name: one gesture chooses, highlight auto-moves
        self.step = patient.get("scan_mode", "auto") == "step"
        self._build_gestures()
        self.qspec = _spec(QUALITY_DEFAULTS, patient.get("quality", {}))
        self.meter = FaceQuality()
        self.gate = QualityGate(self.qspec)
        self.recal = Recalibrator(patient.get("recalibrate", {}))
        self.metrics = {}
        self.present = False
        self.jpeg = None
        self.paused = False
        self.running = True
        self.frames = 0

    def _build_gestures(self):
        """(Re)create every gesture machine = forget the learned resting face (baselines, lip rest position)."""
        p = self.patient
        self.shortlong = ShortLong(p.get("next", {}))
        self.probe = {g: Baseline() for g in BLENDSHAPE}     # every gesture, for the gesture test page
        self.shift = MouthShift()
        self.lips = LipSwitches(p.get("lips", {}))
        self.all_vals = {g: 0.0 for g in BLENDSHAPE}
        self.mouth = MouthSwitches(p.get("mouth", {}))
        self.winks = Winks(p.get("winks", {}))
        self.next = HoldGesture(p.get("next", {"gesture": "mouth_pucker", "threshold": 0.5, "hold_s": 0.4}))
        self.eyes = EyesClosed(p.get("choose", {}), p.get("help", {}))

    def _cancel_all(self):
        for g in (self.shortlong, self.lips, self.mouth, self.winks, self.next, self.eyes):
            g.cancel()

    @property
    def frozen(self):
        return self.gate.frozen or self.recal.calibrating or self.recal.pending

    def levels(self):
        now = time.monotonic()
        m = self.metrics
        return {"present": self.present, "mode": self.mode,
                "all": {k: round(v, 2) for k, v in self.all_vals.items()},
                "mouth_shift": round(self.shift.value, 3),
                "lips_state": self.lips.state, "lips_progress": round(self.lips.progress(now), 2),
                "lips_left": round(min(1.0, max(0.0, self.shift.value) / self.lips.move), 2),
                "lips_right": round(min(1.0, max(0.0, -self.shift.value) / self.lips.move), 2),
                "lips_pucker": round(min(1.0, self.lips.pucker / (self.lips.pucker_thr if self.lips.confirm == "mouth_pucker" else self.lips.confirm_thr)), 2),
                "lips_confirm": self.lips.confirm,
                "one_gesture": self.next.name, "one_thr": self.next.thr, "step": self.step,
                "sl_value": round(min(1.0, self.shortlong.value / max(1e-3, self.shortlong.thr)), 2),
                "sl_progress": round(self.shortlong.progress(now), 2),
                "mouth": {k: round(min(1.0, v / max(1e-3, self.mouth.thr if k == "choose" else self.mouth.thr_side)), 2)
                          for k, v in self.mouth.vals.items()},
                "mouth_active": self.mouth.active, "mouth_progress": round(self.mouth.progress(now), 2),
                "wink_left": round(min(1.0, self.winks.left / max(1e-3, self.winks.thr)), 2),
                "wink_right": round(min(1.0, self.winks.right / max(1e-3, self.winks.thr)), 2),
                "wink_side": self.winks.side, "wink_held_s": round(self.winks.held_s(now), 2),
                "wink_choose_s": self.winks.choose_s,
                "next": round(min(1.0, self.next.value / max(1e-3, self.next.thr)), 2),
                "next_hold": round(self.next.progress(now), 2),
                "eyes_closed_s": round(self.eyes.closed_s(now), 2),
                "choose_min": self.eyes.min_s, "choose_max": self.eyes.max_s, "help_s": self.eyes.help_s,
                "next_gesture": self.next.name,
                # --- picture quality / freezing (new)
                "quality": self.gate.quality, "quality_msg": self.gate.msg, "quality_raw": self.gate.raw,
                "frozen": self.frozen,
                "calibrating": self.recal.calibrating, "calibrate_reason": self.recal.reason,
                "calibrate_msg": CALIBRATE_MSG.get(self.recal.reason, "") if self.recal.calibrating else "",
                "recalibrations": self.recal.count,
                "quality_detail": {"brightness": round(m.get("brightness", m.get("frame_brightness", 0.0)), 1),
                                   "face_frac": round(m.get("face_frac", 0.0), 3),
                                   "yaw": round(m.get("yaw", 0.0), 1), "pitch": round(m.get("pitch", 0.0), 1),
                                   "sharpness": round(m["sharpness"], 1) if m.get("sharpness") is not None else None,
                                   "jitter": round(m.get("jitter", 0.0), 4)}}

    def process(self, frame, res, now):
        """One camera frame + its FaceLandmarker result -> events (also emitted unless paused)."""
        lms = res.face_landmarks[0] if res.face_landmarks else None
        self.present = lms is not None
        mats = getattr(res, "facial_transformation_matrixes", None)
        m = self.metrics = self.meter.measure(frame, lms, mats[0] if mats else None)
        raw, msg = classify_quality(m, self.qspec, self.gate.raw)
        if raw == "ok" and not res.face_blendshapes:
            raw, msg = "low_confidence", QUALITY_MSG["low_confidence"]
        feed, cancel = self.gate.update(raw, now, msg)
        if cancel:
            self._cancel_all()
        if raw == "ok" and self.recal.update(m, now, live=feed, fresh=self.gate.reacquiring):
            self._build_gestures()            # new resting face: forget the old baselines
        if not feed:
            return []                         # bad / re-acquired face: nothing is learned, nothing fires
        bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
        shift = self.shift.update(lms, now)
        eyes = self.eyes.update(bs, now)
        for g, b in self.probe.items():
            self.all_vals[g] = b(BLENDSHAPE[g](bs), now)
        if self.mode == "lips":
            events = [e for e in eyes if e == "emergency"] + self.lips.update(shift, bs, now)
        elif self.mode == "one" and self.step:
            # one gesture: quick = next, held = choose; both eyes closed 3 s = emergency
            events = [e for e in eyes if e == "emergency"] + self.shortlong.update(bs, now)
        elif self.mode == "one":
            # auto-scan: ONE gesture chooses; both eyes closed 3 s = emergency
            events = [e for e in eyes if e == "emergency"]
            if self.next.update(bs, now):
                events += ["ready", "choose"]
        elif self.mode == "mouth":
            events = [e for e in eyes if e == "emergency"] + self.mouth.update(bs, now)
        elif self.mode == "winks":
            # both eyes closed is only used for the emergency in wink mode
            events = [e for e in eyes if e == "emergency"] + self.winks.update(bs, now)
        else:
            events = eyes
            if self.next.update(bs, now):
                events.append("next")
        if self.recal.calibrating or self.recal.pending:
            events = []                       # still learning the face / patient being moved
        if not self.paused:
            for e in events:
                self.emit(e)
        return events

    def run(self):
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self.model),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True)
        lm = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        cap = self.source if self.source is not None else cv2.VideoCapture(self.cam_index)
        if self.source is None and not cap.isOpened():
            print("[face] cannot open the Mac webcam (camera permission for this terminal?)")
            return
        t0, last_ts, n = time.monotonic(), -1, 0
        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            ts = max(last_ts + 1, int((now - t0) * 1000))
            last_ts = ts
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
            try:
                self.process(frame, res, now)
            except Exception as e:            # one odd frame must never kill the patient's input
                print("[face] frame error:", e)
            self.frames += 1
            n += 1
            if n % 2 == 0:   # small mirrored self-view for the screen
                small = cv2.flip(cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1]))), 1)
                ok, jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok:
                    self.jpeg = jpg.tobytes()
