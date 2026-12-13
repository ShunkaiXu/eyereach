"""Pointing test: does the gimbal really act as the patient's finger?

For every object on the room map, the camera is sent to point at it (like a patient choosing it), and we
measure from the live recognition stream:
  - found:      the object is recognised in view within the time limit
  - time_s:     seconds from the command until it is recognised near the centre
  - error_deg:  how far the object's centre is from the image centre (degrees)
Control trials point at empty places (no object there) and count false "found" results.

The camera MOVES, so it only runs with --go.  Needs the backend running (server.py on :8420).
    .venv/bin/python training/pointing_test.py --go [--rounds 3] [--hfov 42.8]
Writes training/eval/pointing.csv and prints a summary for the slides.
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import time

from websockets.sync.client import connect

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="really move the camera")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=4.0)
    ap.add_argument("--hfov", type=float, default=42.8, help="measured horizontal field of view (deg)")
    ap.add_argument("--controls", type=int, default=4, help="empty-place trials per round")
    ap.add_argument("--url", default="ws://localhost:8420/ws")
    args = ap.parse_args()
    if not args.go:
        raise SystemExit("This moves the camera. Run again with --go when the room is ready.")

    room = json.load(open(os.path.join(ROOT, "room.json")))
    objects = [o for o in room["moving"] + room["fixed"] if o.get("name")]
    if not objects:
        raise SystemExit("room.json has no objects - scan the room first")
    names = {o["name"] for o in objects}

    def far_from_objects(pan, tilt):
        return all(abs(((pan - o["pan"] + 180) % 360) - 180) > args.hfov * 0.8 or abs(tilt - o["tilt"]) > 25
                   for o in objects)

    rows = []
    with connect(args.url, proxy=None, max_size=None) as ws:
        def trial(target_name, pan, tilt, control):
            ws.send(json.dumps({"cmd": "look", "pan": pan, "tilt": tilt}))
            t0 = time.time()
            seen, best = None, None
            while time.time() - t0 < args.timeout:
                try:
                    m = json.loads(ws.recv(timeout=0.5))
                except TimeoutError:
                    continue
                if m.get("t") != "live" or time.time() - t0 < 0.3:
                    continue
                fw = m.get("frame_w") or 640
                for it in m["items"]:
                    if control and it["name"] in names or (not control and it["name"] == target_name):
                        x1, y1, x2, y2 = it["box"]
                        fh = m.get("frame_h") or 480
                        dx = ((x1 + x2) / 2 - fw / 2) * args.hfov / fw
                        dy = ((y1 + y2) / 2 - fh / 2) * args.hfov / fw
                        err = math.hypot(dx, dy)
                        if best is None or err < best[1]:
                            best = (it["name"], err)
                        if seen is None:
                            seen = time.time() - t0
                if seen is not None and time.time() - t0 > seen + 1.0:
                    break                                   # give it 1 s to settle, keep the best centring
            row = {"target": target_name, "control": control, "pan": round(pan, 1), "tilt": round(tilt, 1),
                   "found": seen is not None, "time_s": round(seen, 2) if seen else "",
                   "error_deg": round(best[1], 2) if best else "", "seen_as": best[0] if best else ""}
            rows.append(row)
            print(("CONTROL " if control else "") + f"{target_name:14s} found={row['found']!s:5s} "
                  f"t={row['time_s']!s:5s}s err={row['error_deg']!s:5s}deg {row['seen_as']}")
            time.sleep(0.5)

        for r in range(args.rounds):
            order = objects[:]
            random.shuffle(order)
            for o in order:
                trial(o["name"], o["pan"], o["tilt"], False)
            n = 0
            for _ in range(200):
                if n >= args.controls:
                    break
                pan, tilt = random.uniform(-170, 170), random.uniform(-20, 20)
                if far_from_objects(pan, tilt):
                    trial("(empty)", pan, tilt, True)
                    n += 1
        ws.send(json.dumps({"cmd": "center"}))

    out = os.path.join(ROOT, "training", "eval")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "pointing.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    real = [r for r in rows if not r["control"]]
    ctrl = [r for r in rows if r["control"]]
    hit = [r for r in real if r["found"]]
    print("\n=== Pointing test ===")
    print(f"objects found when pointed at: {len(hit)}/{len(real)} ({100 * len(hit) / max(1, len(real)):.0f}%)")
    if hit:
        print(f"time to recognise: median {statistics.median(r['time_s'] for r in hit):.2f} s")
        print(f"centring error:    median {statistics.median(r['error_deg'] for r in hit):.1f} deg, "
              f"max {max(r['error_deg'] for r in hit):.1f} deg (half the view is {args.hfov / 2:.1f} deg)")
    for n in sorted({r['target'] for r in real}):
        rr = [r for r in real if r["target"] == n]
        print(f"  {n:14s} {sum(r['found'] for r in rr)}/{len(rr)}")
    print(f"empty places wrongly 'seeing' a known object: {sum(r['found'] for r in ctrl)}/{len(ctrl)}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
