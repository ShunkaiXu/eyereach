#!/usr/bin/env python3
"""EyeReach Pi watchdog: keeps pi_server.py alive. Runs ON THE PI as the systemd --user service
eyereach-watchdog (see pi/install.sh). Standard library only.

Every 2 s it checks
  1. is a pi_server.py process running?
  2. does http://localhost:8080/stream deliver a JPEG frame within 3 s?
  3. does the WebSocket port 8765 accept a TCP connection?
If the process is missing, or (2)/(3) keep failing for more than DEAD_S (10 s), it runs
~/gimbal/run_server.sh (which restarts the eyereach-pi service). It never restarts within GRACE_S of the
server starting, nor more than once per MIN_GAP_S. Everything it does is logged to ~/gimbal/watchdog.log
(and the journal: journalctl --user -u eyereach-watchdog).
"""
import os
import socket
import subprocess
import time

HOME = os.path.expanduser("~")
GIMBAL = os.path.join(HOME, "gimbal")
LOG = os.path.join(GIMBAL, "watchdog.log")
STREAM_PORT = int(os.environ.get("EYEREACH_STREAM_PORT", 8080))
WS_PORT = int(os.environ.get("EYEREACH_WS_PORT", 8765))
DEAD_S = 10.0
GRACE_S = 25.0          # a freshly (re)started server gets this long to come up
MIN_GAP_S = 30.0
EVERY_S = 2.0


def log(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:
        if os.path.exists(LOG) and os.path.getsize(LOG) > 1_000_000:
            os.replace(LOG, LOG + ".1")
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def server_pids():
    try:
        out = subprocess.run(["pgrep", "-f", "python -u pi_server.py"], capture_output=True, text=True).stdout
        return [int(p) for p in out.split() if p.strip() and int(p) != os.getpid()]
    except Exception:
        return []


def process_age(pid):
    try:
        out = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True).stdout
        return float(out.strip())
    except Exception:
        return 1e9


def stream_ok(timeout=3.0):
    """True if /stream sends at least one complete JPEG within `timeout` seconds."""
    try:
        with socket.create_connection(("127.0.0.1", STREAM_PORT), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(b"GET /stream HTTP/1.0\r\nHost: localhost\r\n\r\n")
            buf, t_end = b"", time.monotonic() + timeout
            while time.monotonic() < t_end and len(buf) < 3_000_000:
                chunk = s.recv(65536)
                if not chunk:
                    return False
                buf += chunk
                a = buf.find(b"\xff\xd8")
                if a != -1 and buf.find(b"\xff\xd9", a + 2) != -1:
                    return True
    except Exception:
        return False
    return False


def ws_port_ok(timeout=2.0):
    try:
        with socket.create_connection(("127.0.0.1", WS_PORT), timeout=timeout):
            return True
    except Exception:
        return False


def restart(reason):
    log(f"RESTART pi_server.py: {reason}")
    try:
        r = subprocess.run([os.path.join(GIMBAL, "run_server.sh")], capture_output=True, text=True, timeout=40)
        log(f"  run_server.sh exit {r.returncode}: {(r.stdout + r.stderr).strip()[:300]}")
    except Exception as e:
        log(f"  run_server.sh failed: {e}")


def main():
    log(f"watchdog started (stream :{STREAM_PORT}, ws :{WS_PORT}, restart after {DEAD_S:.0f} s)")
    bad_since = None
    last_restart = 0.0
    last_reason = ""
    while True:
        now = time.monotonic()
        pids = server_pids()
        if not pids:
            reason = "process not running"
        else:
            age = min(process_age(p) for p in pids)
            if age < GRACE_S:
                bad_since, reason = None, ""
            else:
                problems = []
                if not stream_ok():
                    problems.append("/stream sends no frames")
                if not ws_port_ok():
                    problems.append(f"WebSocket port {WS_PORT} closed")
                reason = " + ".join(problems)
        if reason:
            if bad_since is None:
                bad_since = now
                log(f"problem: {reason}")
            elif reason != last_reason:
                log(f"problem: {reason}")
            if now - bad_since > DEAD_S and now - last_restart > MIN_GAP_S:
                restart(f"{reason} for {now - bad_since:.0f} s")
                last_restart, bad_since = time.monotonic(), None
        elif bad_since is not None:
            log("recovered")
            bad_since = None
        last_reason = reason
        time.sleep(EVERY_S)


if __name__ == "__main__":
    main()
