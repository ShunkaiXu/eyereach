"""Health of the EyeReach links, for the status lights on the screens, plus a Pi watchdog.

    from health import Health
    health = Health(er.pi, er.live, detector=lambda: er.det, face=lambda: er.face, cfg=CFG)
    health.start_watchdog()          # optional: restarts pi_server.py over SSH when it hangs
    health.status()                  # -> dict below (cheap, no I/O; call it as often as you like)

status() returns
    {"pi":    {"state": "ok"|"reconnecting"|"down", "msg": "...", "reconnects": n, "reachable": bool|None},
     "video": {"state": "ok"|"slow"|"stalled"|"down", "msg": "...", "fps": 12.3},
     "model": {"state": "ok"|"loading"|"missing", "msg": "...", "weights": "best.pt"},
     "face":  {"state": "ok"|"lost"|"poor", "msg": "..."},
     "overall": "ok"|"warn"|"bad",
     "watchdog": {"enabled": bool, "last_action": "...", "last_action_t": epoch|None}}

detector / face may be the object itself or a zero-argument callable returning it (or None), so the
status follows objects that are created or hot-swapped later.

Watchdog (background thread, every 2 s): if the Pi WebSocket or the video has been dead for more than
`dead_s` (10 s) while the Pi still answers ping, it runs
    ssh -o BatchMode=yes <pi_user>@<pi_host> '~/gimbal/run_server.sh'
at most once per `min_gap_s` (60 s), and logs what it did to stdout and health.log.
If the Pi does not answer ping, it only reports "Pi not reachable" (a restart can't help then).
"""
import os
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _get(x):
    return x() if callable(x) else x


class Health:
    VIDEO_OK_FPS = 8.0        # below this the video counts as "slow"
    LOADING_GRACE_S = 120.0   # no detector yet for this long after start = "missing"

    def __init__(self, pi, live, detector=None, face=None, cfg=None, dead_s=10.0, min_gap_s=60.0,
                 log_path=None):
        cfg = cfg or {}
        self.pi, self.live, self.detector, self.face = pi, live, detector, face
        self.host = cfg.get("pi_host", "172.20.10.3")
        self.user = cfg.get("pi_user", "engg1101")
        self.restart_cmd = cfg.get("pi_restart_cmd", "~/gimbal/run_server.sh")
        self.dead_s, self.min_gap_s = dead_s, min_gap_s
        self.log_path = log_path or os.path.join(HERE, "health.log")
        self.started_t = time.time()
        self.reachable = None          # last ping result (None = not checked yet)
        self.last_action, self.last_action_t = "", None
        self.last_restart_t = 0.0
        self.restarts = 0
        self.watchdog_on = False
        self._video_dead_since = None

    # ------------------------------------------------------------------ status
    def pi_status(self):
        pi = self.pi
        now = time.time()
        recon = getattr(pi, "reconnects", 0)
        if pi is None:
            return {"state": "down", "msg": "Gimbal link not started", "reconnects": 0, "reachable": self.reachable}
        if pi.connected:
            age = now - (getattr(pi, "last_msg_t", 0) or now)
            if age > 4:
                return {"state": "reconnecting", "msg": f"Gimbal not answering ({age:.0f} s)",
                        "reconnects": recon, "reachable": self.reachable}
            return {"state": "ok", "msg": "Gimbal connected", "reconnects": recon, "reachable": self.reachable}
        down_for = now - (getattr(pi, "down_since", 0) or self.started_t)
        if self.reachable is False:
            msg = "Pi not reachable - check the hotspot and the Pi's power"
        elif self.last_action and self.last_action_t and now - self.last_action_t < 30:
            msg = "Restarting the gimbal server..."
        else:
            msg = f"Reconnecting to the gimbal ({down_for:.0f} s)"
        state = "reconnecting" if down_for < self.dead_s else "down"
        if state == "down" and self.reachable is not False:
            msg = f"Gimbal server not answering for {down_for:.0f} s"
        return {"state": state, "msg": msg, "reconnects": recon, "reachable": self.reachable}

    def video_status(self):
        live = self.live
        now = time.time()
        if live is None:
            return {"state": "down", "msg": "No room camera", "fps": 0.0}
        fps = float(getattr(live, "fps", 0.0) or 0.0)
        last = getattr(live, "last_frame_t", getattr(live, "stamp", 0.0)) or 0.0
        age = now - last if last else None
        if age is None or age > self.dead_s:
            msg = "Room camera off" if age is None else f"Room camera stopped {age:.0f} s ago"
            if self.reachable is False:
                msg += " - Pi not reachable"
            return {"state": "down", "msg": msg, "fps": fps}
        if age > 2.0:
            return {"state": "stalled", "msg": f"Room camera frozen ({age:.0f} s), reconnecting", "fps": fps}
        if fps < self.VIDEO_OK_FPS:
            return {"state": "slow", "msg": f"Room camera slow ({fps:.0f} fps) - Wi-Fi weak? Use the 5 GHz hotspot",
                    "fps": fps}
        return {"state": "ok", "msg": f"Room camera {fps:.0f} fps", "fps": fps}

    def model_status(self):
        det = _get(self.detector)
        if det is None or getattr(det, "loading", False) or getattr(det, "model", True) is None:
            if time.time() - self.started_t < self.LOADING_GRACE_S or getattr(det, "loading", False):
                return {"state": "loading", "msg": "Loading the object model...",
                        "weights": getattr(det, "weights", None)}
            return {"state": "missing", "msg": "Object model failed to load - objects can't be recognised",
                    "weights": None}
        w = getattr(det, "weights", None) or "?"
        if w.startswith("best") or w.startswith("eyereach"):
            msg = f"Our trained model ({w})"
        else:
            msg = f"Pretrained model ({w}); best.pt not found"
        return {"state": "ok", "msg": msg, "weights": w}

    def face_status(self):
        face = _get(self.face)
        if face is None:
            return {"state": "lost", "msg": "Face camera not running"}
        try:
            lv = face.levels()
        except Exception as e:
            return {"state": "lost", "msg": f"Face camera error: {e}"}
        q = lv.get("quality")
        qmsg = lv.get("quality_msg")
        if not lv.get("present", False) or q == "no_face":
            return {"state": "lost", "msg": qmsg or "Can't see the face - check light and camera", "quality": q}
        if lv.get("frozen"):
            return {"state": "lost", "msg": qmsg or "Face camera frozen", "quality": q}
        if lv.get("calibrating"):
            return {"state": "poor", "msg": lv.get("calibrate_msg") or "Learning the resting face - keep still",
                    "quality": q}
        # quality: "ok" or a problem code (too_dark, too_bright, too_far, too_close, turned_away,
        # low_confidence, blurry, ...); a number 0-1 is also accepted (< 0.5 = poor)
        if isinstance(q, (int, float)) and not isinstance(q, bool):
            poor = q < 0.5
        else:
            poor = q is not None and str(q).lower() != "ok"
        if poor:
            return {"state": "poor", "msg": qmsg or "Face hard to read - more light, face the camera", "quality": q}
        return {"state": "ok", "msg": qmsg or "Face tracked", "quality": q}

    def status(self):
        s = {"pi": self.pi_status(), "video": self.video_status(),
             "model": self.model_status(), "face": self.face_status()}
        states = [s[k]["state"] for k in ("pi", "video", "model", "face")]
        bad = {"down", "missing", "lost"}
        s["overall"] = "bad" if any(x in bad for x in states) else ("ok" if all(x == "ok" for x in states) else "warn")
        s["watchdog"] = {"enabled": self.watchdog_on, "last_action": self.last_action,
                         "last_action_t": self.last_action_t, "restarts": self.restarts}
        return s

    # ------------------------------------------------------------------ watchdog
    def start_watchdog(self):
        if not self.watchdog_on:
            self.watchdog_on = True
            threading.Thread(target=self._watch, daemon=True, name="health-watchdog").start()
            self._log(f"watchdog on (host {self.user}@{self.host}, restart after {self.dead_s:.0f} s dead, "
                      f"at most every {self.min_gap_s:.0f} s)")

    def stop_watchdog(self):
        self.watchdog_on = False

    def _log(self, text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [health] {text}"
        print(line, flush=True)
        try:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _ping(self):
        try:   # macOS ping: -c count, -t overall timeout (s)
            r = subprocess.run(["ping", "-c", "1", "-t", "2", self.host], capture_output=True, timeout=4)
            return r.returncode == 0
        except Exception:
            return False

    def _dead_for(self):
        """Seconds the WebSocket or the video has been dead (0 if both alive)."""
        now = time.time()
        ws_dead = 0.0
        if self.pi is not None and not self.pi.connected:
            ws_dead = now - (getattr(self.pi, "down_since", 0) or self.started_t)
        last = getattr(self.live, "last_frame_t", 0.0) if self.live is not None else 0.0
        vid_dead = now - (last or self.started_t)
        return max(ws_dead, vid_dead if vid_dead > 2.0 else 0.0)

    def _watch(self):
        last_ping = 0.0
        while self.watchdog_on:
            try:
                dead = self._dead_for()
                now = time.time()
                if dead > 2.0 and now - last_ping > 5.0:      # something's wrong: is the Pi on the network?
                    last_ping = now
                    was = self.reachable
                    self.reachable = self._ping()
                    if was is not False and self.reachable is False:
                        self._log(f"Pi {self.host} does not answer ping (link dead {dead:.0f} s)")
                elif dead == 0.0:
                    self.reachable = True
                if dead > self.dead_s and self.reachable and now - self.last_restart_t > self.min_gap_s:
                    self.last_restart_t = now
                    self._restart(dead)
            except Exception as e:
                self._log(f"watchdog error: {e}")
            time.sleep(2.0)

    def _restart(self, dead):
        what = []
        if self.pi is not None and not self.pi.connected:
            what.append("WebSocket")
        if self.live is not None and time.time() - (getattr(self.live, "last_frame_t", 0) or 0) > 2:
            what.append("video")
        self._log(f"{' + '.join(what) or 'link'} dead for {dead:.0f} s but the Pi answers ping -> "
                  f"restarting pi_server.py over SSH")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{self.user}@{self.host}", self.restart_cmd]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            out = (r.stdout + r.stderr).strip().replace("\n", " | ")
            ok = r.returncode == 0
            self.last_action = ("Restarted the gimbal server" if ok else f"Restart failed (ssh exit {r.returncode})")
            self._log(f"ssh exit {r.returncode}: {out[:300]}")
        except Exception as e:
            ok = False
            self.last_action = f"Restart failed: {e}"
            self._log(self.last_action)
        self.last_action_t = time.time()
        if ok:
            self.restarts += 1
