#!/usr/bin/env python3
"""Fresh-photo test: run the model on NEW photos it has never seen (for the slide).

Writes to training/fresh_test/ (cleared each run):
    annotated/<name>.jpg   every photo with predicted boxes
    summary.jpg            one grid image of all annotated photos (put this on the slide)
    results.txt            the same per-image list that is printed

If YOLO label files exist for the photos (looked up in <folder>/labels/, ../labels/ when the
folder is called "images", or next to the image), it also prints precision / recall per class
at IoU 0.5.  Do NOT use photos that are in training/data/labeled - that would not be "fresh".

Examples:
    .venv/bin/python training/fresh_test.py training/data/fresh
    .venv/bin/python training/fresh_test.py scans/20261213_150000 --conf 0.4
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from autolabel import IMG_EXT, make_grid, read_labels  # noqa: E402  (shared helpers)


def iou(a, b):
    """a, b: (cx, cy, w, h) normalized."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def find_label(img, folder):
    for cand in (folder / "labels" / f"{img.stem}.txt",
                 folder.parent / "labels" / f"{img.stem}.txt" if folder.name == "images" else None,
                 img.with_suffix(".txt")):
        if cand is not None and cand.exists():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of NEW photos")
    ap.add_argument("--model", default=str(HERE / "eyereach.pt"), help="default training/eyereach.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU for counting a detection as correct")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(HERE / "fresh_test"))
    args = ap.parse_args()

    folder, out = Path(args.folder), Path(args.out)
    imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not imgs:
        raise SystemExit(f"No images in {folder}")
    if not Path(args.model).exists():
        raise SystemExit(f"{args.model} not found - run train.py first (or pass --model).")

    from ultralytics import YOLO
    model = YOLO(args.model)
    names = model.names

    if out.exists():
        shutil.rmtree(out)
    (out / "annotated").mkdir(parents=True)

    stats = {c: [0, 0, 0] for c in names}  # tp, fp, fn
    n_gt_imgs = 0
    lines, tiles, caps = [], [], []
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  ! cannot read {p}")
            continue
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        preds = [(int(c), float(s), tuple(b)) for c, s, b in
                 zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist())]
        desc = ", ".join(f"{names[c]} {s:.2f}" for c, s, _ in sorted(preds, key=lambda x: -x[1])) or "(nothing)"
        line = f"{p.name}: {desc}"

        lbl = find_label(p, folder)
        if lbl is not None:
            n_gt_imgs += 1
            gts = read_labels(lbl)
            used = set()
            for c, s, b in sorted(preds, key=lambda x: -x[1]):  # greedy match, highest conf first
                best, bi = 0.0, -1
                for j, (gc, *gb) in enumerate(gts):
                    if gc == c and j not in used and iou(b, gb) > best:
                        best, bi = iou(b, gb), j
                if best >= args.iou:
                    used.add(bi)
                    stats[c][0] += 1
                else:
                    stats[c][1] += 1
            for j, (gc, *_) in enumerate(gts):
                if j not in used and gc in stats:
                    stats[gc][2] += 1
            line += f"   [truth: {', '.join(names.get(g[0], str(g[0])) for g in gts) or 'none'}]"

        print(line)
        lines.append(line)
        annotated = r.plot(line_width=max(2, round(max(img.shape[:2]) / 400)))
        cv2.imwrite(str(out / "annotated" / f"{p.stem}.jpg"), annotated)
        tiles.append(annotated)
        caps.append(f"{p.stem}: {len(preds)} det")

    cols = 4 if len(tiles) <= 16 else 6
    cv2.imwrite(str(out / "summary.jpg"), make_grid(tiles, caps, cols=cols, tile=400), [cv2.IMWRITE_JPEG_QUALITY, 90])

    if n_gt_imgs:
        lines.append(f"\nPrecision / recall at IoU {args.iou} on {n_gt_imgs} labeled fresh photos (conf {args.conf}):")
        lines.append(f"{'class':<14}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>7}{'R':>7}")
        T = [0, 0, 0]
        for c, (tp, fp, fn) in stats.items():
            T = [T[0] + tp, T[1] + fp, T[2] + fn]
            pr = f"{tp / (tp + fp):.2f}" if tp + fp else "-"
            rc = f"{tp / (tp + fn):.2f}" if tp + fn else "-"
            lines.append(f"{names[c]:<14}{tp:>5}{fp:>5}{fn:>5}{pr:>7}{rc:>7}")
        pr = f"{T[0] / (T[0] + T[1]):.2f}" if T[0] + T[1] else "-"
        rc = f"{T[0] / (T[0] + T[2]):.2f}" if T[0] + T[2] else "-"
        lines.append(f"{'ALL':<14}{T[0]:>5}{T[1]:>5}{T[2]:>5}{pr:>7}{rc:>7}")
        print("\n".join(lines[-(len(stats) + 3):]))
    else:
        print("\n(No label files found for these photos -> no precision/recall, just detections.)")

    (out / "results.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {len(tiles)} annotated photos to {out / 'annotated'}\nSummary grid: {out / 'summary.jpg'}")


if __name__ == "__main__":
    main()
