#!/usr/bin/env python3
"""Compare the stock COCO model (yolo11n.pt) with our trained model on labelled test photos.

For every class it counts how many labelled objects each model found correctly
(same class, IoU >= 0.5, one detection per object, highest confidence first),
how many it missed, and how many false alarms it raised.  Results:

    terminal                      table for the slide
    training/eval/results.csv     per-model, per-class numbers
    training/eval/chart.png       bar chart: % of objects found, per class
    training/eval/examples/       side-by-side pictures (only with --save-images)

Test folder layout (YOLO labels: "cls cx cy w h", normalised, class ids 0..4 =
water_bottle, cup, phone, glasses, tissues):
    <folder>/images/*.jpg + <folder>/labels/*.txt      or
    <folder>/*.jpg with a .txt of the same name next to each photo
If <folder>/review.json exists (the folder was checked in training/review.py), only accepted photos count.

The COCO model knows different classes, so its predictions are mapped onto ours:
bottle -> water_bottle; cup, wine glass -> cup; cell phone -> phone.
COCO has no glasses or tissues class, so it cannot find those (shown as "no class").

Examples:
    .venv/bin/python training/evaluate.py training/data/fresh
    .venv/bin/python training/evaluate.py training/data/test --model training/eyereach.pt
    .venv/bin/python training/evaluate.py training/data/test --conf 0.4 --save-images 8
    .venv/bin/python training/evaluate.py training/data/test --data training/data/dataset/data.yaml
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, COCO_TO_OURS, HERE, IMG_EXT, ROOT  # noqa: E402

OUT_DEFAULT = HERE / "eval"

WEIGHT_DIRS = [Path.cwd(), HERE / "weights", ROOT, ROOT / "models", HERE]


# ---------------------------------------------------------------- setup helpers
def find_weights(name):
    """Return the path for a weights file given as a path or bare filename, else None."""
    p = Path(name)
    if p.exists():
        return p
    if not p.is_absolute():
        for d in WEIGHT_DIRS:
            if (d / p).exists():
                return d / p
    return None


def pick_device(requested):
    if requested:
        return requested
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_class_names(data_yaml):
    if not data_yaml:
        return CLASSES
    import yaml
    names = yaml.safe_load(Path(data_yaml).read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def find_images(folder):
    img_dir = folder / "images" if (folder / "images").is_dir() else folder
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)


def find_label(img, folder):
    for cand in (folder / "labels" / f"{img.stem}.txt",
                 img.parent.parent / "labels" / f"{img.stem}.txt",
                 img.with_suffix(".txt")):
        if cand.exists():
            return cand
    return None


def read_labels(path, w, h, n_classes):
    """YOLO txt -> list of (class_id, [x1, y1, x2, y2] in pixels)."""
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        if 0 <= c < n_classes:
            boxes.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return boxes


def class_mapping(model_names, ours):
    """Model class id -> our class id, matched by name (or via the COCO table)."""
    mapping = {}
    for mid, name in model_names.items():
        target = name if name in ours else COCO_TO_OURS.get(name)
        if target in ours:
            mapping[mid] = ours.index(target)
    return mapping


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, preds, iou_thr):
    """Greedy one-to-one matching, highest confidence first.

    gt: [(cls, box)], preds: [(cls, conf, box)].
    Returns (tp_pred_idx set, matched_gt_idx set)."""
    used_gt, tp = set(), set()
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        pc, _, pb = preds[pi]
        best, best_iou = None, iou_thr
        for gi, (gc, gb) in enumerate(gt):
            if gi in used_gt or gc != pc:
                continue
            v = iou(pb, gb)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            used_gt.add(best)
            tp.add(pi)
    return tp, used_gt


# ---------------------------------------------------------------- evaluation
def evaluate(label, weights, samples, ours, args):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    mapping = class_mapping(model.names, ours)
    detectable = set(mapping.values())
    if not detectable:
        print(f"  ! {label}: none of its classes match ours - every object will count as missed")

    n = len(ours)
    tp, fp, gt_count = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    per_image, times = [], []
    # warm-up so the first images' timing is not dominated by model setup
    for _ in range(3):
        model.predict(str(samples[0][0]), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
    for img_path, gt in samples:
        t0 = time.perf_counter()
        r = model.predict(str(img_path), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        preds = []
        for b in r.boxes:
            mid = int(b.cls)
            if mid in mapping:                  # ignore classes we don't care about (person, car, ...)
                preds.append((mapping[mid], float(b.conf), b.xyxy[0].tolist()))
        hit_preds, hit_gt = match(gt, preds, args.iou)
        for c, _ in gt:
            gt_count[c] += 1
        for pi, (c, _, _) in enumerate(preds):
            (tp if pi in hit_preds else fp)[c] += 1
        per_image.append((preds, hit_preds, hit_gt))
    return {"label": label, "tp": tp, "fp": fp, "gt": gt_count, "detectable": detectable,
            "ms": 1000 * float(np.mean(times)), "per_image": per_image}


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def print_table(res, ours):
    w0 = max(12, max(len(c) for c in ours)) + 2
    cols = [f"{r['label']} found" for r in res]
    cw = max(16, max(len(c) for c in cols) + 2)
    print("\n" + "Class".ljust(w0) + "Objects".rjust(8) + "".join(c.rjust(cw) for c in cols))
    print("-" * (w0 + 8 + cw * len(res)))
    gt = res[0]["gt"]
    for i, name in enumerate(ours):
        cells = []
        for r in res:
            if i not in r["detectable"]:
                cells.append("no class")
            else:
                cells.append(f"{r['tp'][i]} ({pct(r['tp'][i], gt[i]):.0f}%)" if gt[i] else f"{r['tp'][i]}  (-)")
        print(name.ljust(w0) + str(gt[i]).rjust(8) + "".join(c.rjust(cw) for c in cells))
    print("-" * (w0 + 8 + cw * len(res)))
    total = int(gt.sum())
    print("TOTAL".ljust(w0) + str(total).rjust(8)
          + "".join(f"{r['tp'].sum()} ({pct(r['tp'].sum(), total):.0f}%)".rjust(cw) for r in res))
    print("Missed".ljust(w0 + 8) + "".join(str(total - r["tp"].sum()).rjust(cw) for r in res))
    print("False alarms".ljust(w0 + 8) + "".join(str(r["fp"].sum()).rjust(cw) for r in res))
    prec = [f"{pct(r['tp'].sum(), r['tp'].sum() + r['fp'].sum()):.0f}%" if r["tp"].sum() + r["fp"].sum() else "-"
            for r in res]
    print("Precision".ljust(w0 + 8) + "".join(p.rjust(cw) for p in prec))
    print("Time / image".ljust(w0 + 8) + "".join(f"{r['ms']:.0f} ms".rjust(cw) for r in res))
    print("\nfound = correct detections (right class, IoU >= threshold). "
          "'no class' = the model has no such class.")


def write_csv(res, ours, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "class", "objects", "found", "missed", "false_alarms",
                    "recall_pct", "precision_pct", "model_has_class", "ms_per_image"])
        for r in res:
            rows = [(name, i) for i, name in enumerate(ours)] + [("TOTAL", None)]
            for name, i in rows:
                g = r["gt"].sum() if i is None else r["gt"][i]
                t = r["tp"].sum() if i is None else r["tp"][i]
                fp = r["fp"].sum() if i is None else r["fp"][i]
                has = "yes" if i is None or i in r["detectable"] else "no"
                w.writerow([r["label"], name, g, t, g - t, fp, f"{pct(t, g):.1f}",
                            f"{pct(t, t + fp):.1f}", has, f"{r['ms']:.1f}"])


def make_chart(res, ours, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = res[0]["gt"]
    keep = [i for i in range(len(ours)) if gt[i] > 0]        # skip classes with no test objects
    labels = [ours[i].replace("_", " ") for i in keep] + ["all objects"]
    colors = ["#9aa5b1", "#2b6cb0", "#dd6b20", "#38a169"]
    x = np.arange(len(labels))
    width = 0.8 / len(res)

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    for k, r in enumerate(res):
        vals = [pct(r["tp"][i], gt[i]) for i in keep] + [pct(r["tp"].sum(), gt.sum())]
        bars = ax.bar(x + (k - (len(res) - 1) / 2) * width, vals, width,
                      label=r["label"], color=colors[k % len(colors)])
        for b, v, i in zip(bars, vals, keep + [None]):
            txt = "n/a" if i is not None and i not in r["detectable"] else f"{v:.0f}%"
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, txt, ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x, labels, fontsize=12)
    ax.set_ylabel("Objects found (%)", fontsize=12)
    ax.set_xlabel("Object class", fontsize=12)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 25))
    ax.set_title(f"Objects found correctly ({int(gt.sum())} labelled test objects)", fontsize=14, pad=34)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(res))
    ax.axvline(len(labels) - 1.5, color="#cbd2d9", lw=1)       # separate the "all objects" group
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_examples(res, samples, ours, out_dir, n):
    """Side-by-side pictures: green = found, red = false alarm, orange dashed = missed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # pick the images where the models disagree most, so the examples are interesting
    def diff(k):
        return abs(len(res[0]["per_image"][k][2]) - len(res[-1]["per_image"][k][2]))
    order = sorted(range(len(samples)), key=lambda k: -diff(k))[:n]
    for k in order:
        img_path, gt = samples[k]
        base = cv2.imread(str(img_path))
        scale = 640 / max(base.shape[:2])
        base = cv2.resize(base, None, fx=scale, fy=scale)
        panels = []
        for r in res:
            im = base.copy()
            preds, hit_preds, hit_gt = r["per_image"][k]
            for gi, (c, b) in enumerate(gt):
                if gi not in hit_gt:
                    x1, y1, x2, y2 = (int(v * scale) for v in b)
                    for t in range(x1, x2, 12):   # dashed box = missed
                        cv2.line(im, (t, y1), (min(t + 6, x2), y1), (0, 140, 255), 2)
                        cv2.line(im, (t, y2), (min(t + 6, x2), y2), (0, 140, 255), 2)
                    for t in range(y1, y2, 12):
                        cv2.line(im, (x1, t), (x1, min(t + 6, y2)), (0, 140, 255), 2)
                        cv2.line(im, (x2, t), (x2, min(t + 6, y2)), (0, 140, 255), 2)
            for pi, (c, conf, b) in enumerate(preds):
                col = (60, 180, 60) if pi in hit_preds else (40, 40, 220)
                x1, y1, x2, y2 = (int(v * scale) for v in b)
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                cv2.putText(im, f"{ours[c]} {conf:.2f}", (x1 + 2, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            head = np.full((36, im.shape[1], 3), 255, np.uint8)
            cv2.putText(head, f"{r['label']}: found {len(hit_gt)}/{len(gt)}", (8, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
            panels.append(np.vstack([head, im]))
        gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.hstack([row, gap, p])
        cv2.imwrite(str(out_dir / f"{img_path.stem}.jpg"), row)
    print(f"Examples:   {out_dir}  ({len(order)} images; green = found, red = false alarm, "
          f"orange dashed = missed)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of labelled test photos")
    ap.add_argument("--baseline", default="yolo11n.pt", help="stock COCO model (default yolo11n.pt, "
                    "looked up in training/weights/, project root, models/)")
    ap.add_argument("--model", default="best.pt", help="our trained model (default best.pt, "
                    "falls back to training/eyereach.pt)")
    ap.add_argument("--data", help="optional data.yaml to read our class names from")
    ap.add_argument("--conf", type=float, default=0.4, help="confidence threshold (default 0.4, as in the app)")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count as correct (default 0.5)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", help="mps / cpu (default: mps if available)")
    ap.add_argument("--out", default=str(OUT_DEFAULT), help="output folder (default training/eval)")
    ap.add_argument("--save-images", type=int, nargs="?", const=6, default=0, metavar="N",
                    help="also save N side-by-side example pictures (default 6 when given)")
    args = ap.parse_args()

    # --- weights
    baseline = find_weights(args.baseline)
    if baseline is None:
        raise SystemExit(f"Baseline weights '{args.baseline}' not found (looked in "
                         f"{', '.join(str(d) for d in WEIGHT_DIRS)}).")
    ours_w = find_weights(args.model)
    if ours_w is None and args.model == "best.pt":
        ours_w = find_weights("eyereach.pt")
        if ours_w is not None:
            print(f"best.pt not found - using {ours_w}")
    if ours_w is None:
        raise SystemExit(f"Our model '{args.model}' not found, and no training/eyereach.pt either.\n"
                         "Train first (training/train.py) or pass --model path/to/best.pt")

    # --- test set
    ours = load_class_names(args.data)
    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"Test folder {folder} does not exist.")
    review = {}
    if (folder / "review.json").exists():
        review = json.loads((folder / "review.json").read_text() or "{}")
    samples, no_label, not_accepted = [], 0, 0
    for img in find_images(folder):
        if review and review.get(img.stem, {}).get("status") != "accepted":
            not_accepted += 1
            continue
        lab = find_label(img, folder)
        im = cv2.imread(str(img))
        if lab is None or im is None:
            no_label += 1
            continue
        samples.append((img, read_labels(lab, im.shape[1], im.shape[0], len(ours))))
    if not samples:
        raise SystemExit(f"No labelled images found in {folder} (need images + YOLO .txt labels).")
    if no_label:
        print(f"Skipped {no_label} image(s) without a label file (or unreadable).")
    if not_accepted:
        print(f"Skipped {not_accepted} image(s) not accepted in review.json (review them in training/review.py).")

    args.device = pick_device(args.device)
    labels = [baseline.name, ours_w.name]
    if labels[0] == labels[1]:
        labels = [f"{labels[0]} (baseline)", f"{labels[1]} (ours)"]
    print(f"Test images: {len(samples)}   objects: {sum(len(g) for _, g in samples)}   "
          f"conf >= {args.conf}   IoU >= {args.iou}   device: {args.device}")
    print(f"Baseline:   {baseline}\nOurs:       {ours_w}")

    res = [evaluate(labels[0], baseline, samples, ours, args),
           evaluate(labels[1], ours_w, samples, ours, args)]

    print_table(res, ours)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(res, ours, out / "results.csv")
    make_chart(res, ours, out / "chart.png")
    print(f"\nCSV:        {out / 'results.csv'}\nChart:      {out / 'chart.png'}")
    if args.save_images:
        save_examples(res, samples, ours, out / "examples", args.save_images)


if __name__ == "__main__":
    main()
