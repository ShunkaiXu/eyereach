#!/usr/bin/env python3
"""Grab training photos from the gimbal camera (default), the Mac webcam, or the room-scan photos.

Default source: the EyeReach backend's relayed gimbal stream  http://localhost:8420/live.mjpg
(falls back to the Pi directly: http://172.20.10.3:8080/stream). So the photos are taken from exactly
where the gimbal sees the room. Point the gimbal with the setup page first.

Preview window keys:
    SPACE    save the current frame
    a        auto (burst) on/off: save one frame every --every seconds while you move objects around
    1..5     file prefix = water_bottle / cup / phone / glasses / tissues      0 = "empty" (no objects)
    q / ESC  quit

Examples:
    .venv/bin/python training/capture.py --prefix cup                       # SPACE to save
    .venv/bin/python training/capture.py --prefix cup --every 1.0           # auto: 1 photo / s (a = pause)
    .venv/bin/python training/capture.py --prefix empty --every 1 --count 20 --no-window   # headless burst
    .venv/bin/python training/capture.py --webcam                           # Mac webcam instead
    .venv/bin/python training/capture.py --url http://172.20.10.3:8080/stream
    .venv/bin/python training/capture.py --import-scans                     # copy scans/*/*.jpg into data/raw

The prefix is only the file name (it helps you see what each photo was for); the labels decide what
the model learns. Next step: .venv/bin/python training/autolabel.py training/data/raw
"""
import argparse
import glob
import shutil
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, HERE, ROOT  # noqa: E402

DEFAULT_URLS = ["http://localhost:8420/live.mjpg", "http://172.20.10.3:8080/stream"]
KEY_PREFIX = {ord(str(i + 1)): c for i, c in enumerate(CLASSES)}
KEY_PREFIX[ord("0")] = "empty"


class MjpegReader:
    """Reads an MJPEG HTTP stream in a background thread (reconnects); .read() returns the latest frame."""

    def __init__(self, urls, timeout=5):
        self.urls = list(urls)
        self.timeout = timeout
        self.url = None
        self.frame, self.stamp = None, 0.0
        self.ok = True
        self.lock = threading.Lock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignore proxy env vars
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        k = 0
        while self.ok:
            url = self.urls[k % len(self.urls)]
            try:
                with self.opener.open(url, timeout=self.timeout) as stream:
                    if url != self.url:
                        print(f"[stream] connected to {url}")
                    self.url = url
                    buf = b""
                    while self.ok:
                        chunk = stream.read1(65536)
                        if not chunk:
                            break
                        buf += chunk
                        while True:
                            a = buf.find(b"\xff\xd8")
                            b = buf.find(b"\xff\xd9", a + 2) if a != -1 else -1
                            if a == -1 or b == -1:
                                break
                            img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                            buf = buf[b + 2:]
                            if img is not None:
                                with self.lock:
                                    self.frame, self.stamp = img, time.time()
                        if len(buf) > 5_000_000:
                            buf = b""
            except Exception as e:
                print(f"[stream] {url}: {e}")
                k += 1                      # try the next URL (fallback)
                time.sleep(1.0)

    def read(self):
        with self.lock:
            if self.frame is None or time.time() - self.stamp > 3:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.ok = False


def import_scans(pattern, out):
    files = sorted(glob.glob(pattern))
    n = 0
    for f in files:
        p = Path(f)
        dst = out / f"scan_{p.parent.name}_{p.stem}.jpg"
        if not dst.exists():
            shutil.copy2(p, dst)
            n += 1
    print(f"Imported {n} new scan photos ({len(files)} found for {pattern}) into {out}")
    print("Tip: scan photos show the whole room - many have none of our objects (good background photos).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="MJPEG stream URL (default: backend relay, then the Pi directly)")
    ap.add_argument("--webcam", action="store_true", help="use the Mac webcam instead of the gimbal camera")
    ap.add_argument("--cam", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--out", default=str(HERE / "data" / "raw"), help="output folder (default training/data/raw)")
    ap.add_argument("--prefix", default="img", help="file name prefix, e.g. the class (keys 0-5 change it live)")
    ap.add_argument("--every", type=float, default=0.0, metavar="S",
                    help="auto mode: save a frame every S seconds (0 = only on SPACE). Key a pauses/resumes")
    ap.add_argument("--count", type=int, default=0, help="stop after this many photos (0 = no limit)")
    ap.add_argument("--no-window", action="store_true", help="no preview window (needs --every)")
    ap.add_argument("--import-scans", nargs="?", const=str(ROOT / "scans" / "*" / "*.jpg"), metavar="GLOB",
                    help="copy room-scan photos (default scans/*/*.jpg) into --out and exit")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.import_scans:
        import_scans(args.import_scans, out)
        return
    if args.no_window and args.every <= 0:
        ap.error("--no-window needs --every")

    if args.webcam:
        cap = cv2.VideoCapture(args.cam)
        if not cap.isOpened():
            raise SystemExit("Could not open webcam (check macOS camera permission for your terminal).")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        urls = [args.url] if args.url else DEFAULT_URLS
        print("Connecting to " + " / ".join(urls) + " ...")
        cap = MjpegReader(urls)

    prefix, auto = args.prefix, args.every > 0
    saved, last_save, flash_until, t_start = 0, 0.0, 0.0, time.time()
    win = "EyeReach capture - SPACE save, a auto, 0-5 prefix, q quit"
    print(f"Saving to {out}" + (f", auto every {args.every:.1f} s" if auto else ""))

    def save(frame):
        nonlocal saved, last_save, flash_until
        name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3] + ".jpg"
        cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])  # raw frame, no overlay
        saved += 1
        last_save = time.time()
        flash_until = last_save + 0.15
        print(f"[{saved}] {name}")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            if args.no_window and time.time() - t_start > 20 and saved == 0:
                raise SystemExit("No frames for 20 s - is the backend (port 8420) or the Pi stream running?")
            if not args.no_window:
                blank = np.full((360, 640, 3), 40, np.uint8)
                cv2.putText(blank, "waiting for the camera...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2)
                cv2.imshow(win, blank)
                if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                    break
            else:
                time.sleep(0.05)
            continue
        if auto and time.time() - last_save >= args.every:
            save(frame)
        if args.count and saved >= args.count:
            break
        if args.no_window:
            time.sleep(0.02)
            continue
        view = frame.copy()
        label = f"{prefix}  saved: {saved}  " + (f"AUTO {args.every or 1.0:.1f}s" if auto else "[SPACE] save") \
                + "  [a] auto  [0-5] prefix  [q] quit"
        cv2.rectangle(view, (0, 0), (view.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if not auto else (0, 200, 255), 2)
        if time.time() < flash_until:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 12)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            save(frame)
        elif key == ord("a"):
            auto = not auto
            if auto and args.every <= 0:
                args.every = 1.0
            print("auto " + ("ON" if auto else "off"))
        elif key in KEY_PREFIX:
            prefix = KEY_PREFIX[key]
            print(f"prefix: {prefix}")

    cap.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    print(f"Done: {saved} photos in {out}")


if __name__ == "__main__":
    main()
