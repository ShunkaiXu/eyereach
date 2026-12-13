#!/usr/bin/env python3
"""Pre-label photos with a big pretrained COCO model, so humans only fix mistakes.

For every image in the input folder(s) it writes
    training/data/labeled/images/<name>.jpg   (copy, EXIF rotation applied, long side <= --max-side)
    training/data/labeled/labels/<name>.txt   (YOLO format: "class cx cy w h", normalized 0-1)
and contact sheets  training/data/labeled/contact_sheets/sheet_XX.jpg  to eyeball the boxes.
Then review every image in the browser: .venv/bin/python training/review.py

COCO -> EyeReach class mapping (classes: water_bottle, cup, phone, glasses, tissues):
    bottle -> water_bottle          cup, wine glass -> cup          cell phone -> phone
    glasses, tissues: NOT in COCO -> you add these boxes in the review UI (training/review.py).

Existing label files are NEVER overwritten (so hand-fixed labels are safe) unless --overwrite.

Examples:
    .venv/bin/python training/autolabel.py training/data/raw
    .venv/bin/python training/autolabel.py scans training/data/raw      # several folders (recursive)
    .venv/bin/python training/autolabel.py training/data/fresh_raw --out training/data/fresh   # test photos
    .venv/bin/python training/autolabel.py --sheet-only                 # just redraw contact sheets from current labels
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, COCO_TO_OURS, COLORS, HERE, IMG_EXT  # noqa: E402


def load_model(candidates):
    """Try each weights name in order (downloads into training/weights/), return the first that loads."""
    from ultralytics import YOLO
    wdir = HERE / "weights"
    wdir.mkdir(exist_ok=True)
    for name in candidates:
        path = Path(name) if Path(name).exists() else wdir / name
        try:
            t = time.time()
            m = YOLO(str(path))
            print(f"Using {path.name} (loaded in {time.time() - t:.1f}s)")
            return m
        except Exception as e:
            print(f"Could not load {name}: {e} -> trying next")
    raise SystemExit("No model could be loaded (offline?). Put a .pt file in training/weights/.")


def list_images(folder):
    folder = Path(folder)
    if folder.is_file():
        return [(folder, folder.stem)]
    out = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMG_EXT and "contact_sheet" not in str(p):
            rel = p.relative_to(folder).with_suffix("")
            out.append((p, "_".join(rel.parts)))  # scans/<ts>/f.jpg -> <ts>_f
    return out


def read_labels(txt):
    rows = []
    if txt.exists():
        for line in txt.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                try:
                    rows.append((int(parts[0]), *map(float, parts[1:])))
                except ValueError:
                    pass
    return rows


def draw_boxes(img, rows, names):
    h, w = img.shape[:2]
    t = max(2, round(max(h, w) / 300))
    for c, cx, cy, bw, bh in rows:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = COLORS[c % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
        name = names[c] if 0 <= c < len(names) else f"cls{c}"
        cv2.putText(img, name, (x1 + 2, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, col, t)
    return img


def make_grid(tiles, captions, cols=6, tile=320):
    """tiles: list of BGR images. Returns one big image (cells tile x 3/4 tile) with captions."""
    cells = []
    th = tile * 3 // 4
    for img, cap in zip(tiles, captions):
        h, w = img.shape[:2]
        s = min(tile / w, th / h)
        im = cv2.resize(img, (int(w * s), int(h * s)))
        cell = np.full((th + 28, tile, 3), 40, np.uint8)
        y0, x0 = (th - im.shape[0]) // 2, (tile - im.shape[1]) // 2
        cell[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(cell, cap[:40], (4, th + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cells.append(cell)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 40))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def write_contact_sheets(labeled, sheet_dir, per_sheet=36):
    imgs = sorted(p for p in (labeled / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    if sheet_dir.exists():
        shutil.rmtree(sheet_dir)
    sheet_dir.mkdir(parents=True)
    if not imgs:
        print("No labeled images -> no contact sheets.")
        return
    for i in range(0, len(imgs), per_sheet):
        tiles, caps = [], []
        for p in imgs[i:i + per_sheet]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            rows = read_labels(labeled / "labels" / (p.stem + ".txt"))
            tiles.append(draw_boxes(img, rows, CLASSES))
            caps.append(f"{p.stem} ({len(rows)})")
        out = sheet_dir / f"sheet_{i // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(out), make_grid(tiles, caps), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Contact sheet: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="image folders/files (searched recursively)")
    ap.add_argument("--out", default=str(HERE / "data" / "labeled"), help="default training/data/labeled")
    ap.add_argument("--model", nargs="+", default=["yolo11x.pt", "yolo11m.pt", "yolo11n.pt"],
                    help="weights to try in order (default yolo11x -> yolo11m -> yolo11n)")
    ap.add_argument("--conf", type=float, default=0.35, help="confidence threshold (default 0.35)")
    ap.add_argument("--imgsz", type=int, default=960, help="inference size (default 960, helps small objects)")
    ap.add_argument("--device", default="mps", help="mps / cpu (default mps)")
    ap.add_argument("--max-side", type=int, default=1280, help="shrink big phone photos to this long side")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing label files")
    ap.add_argument("--no-yoloe", action="store_true",
                    help="don't auto-label glasses/tissues with the open-vocabulary YOLOE model")
    ap.add_argument("--yoloe-conf", type=float, default=0.30, help="YOLOE confidence for glasses/tissues")
    ap.add_argument("--sheet-only", action="store_true", help="only redraw contact sheets from existing labels")
    args = ap.parse_args()

    labeled = Path(args.out)
    (labeled / "images").mkdir(parents=True, exist_ok=True)
    (labeled / "labels").mkdir(parents=True, exist_ok=True)
    # classes.txt is what most labeling tools (labelImg, etc.) read for class names
    (labeled / "labels" / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    sheet_dir = labeled / "contact_sheets"

    if args.sheet_only:
        write_contact_sheets(labeled, sheet_dir)
        return
    if not args.inputs:
        ap.error("give at least one input folder (or --sheet-only)")

    items = [it for f in args.inputs for it in list_images(f)]
    if not items:
        raise SystemExit("No images found in " + ", ".join(args.inputs))
    print(f"{len(items)} images")

    model = load_model(args.model)
    # glasses and tissues aren't in COCO: an open-vocabulary model (YOLOE, already in models/) labels them
    yoloe, yoloe_map = None, {"glasses": "glasses", "eyeglasses": "glasses", "sunglasses": "glasses",
                              "tissue box": "tissues", "tissues": "tissues", "pack of tissues": "tissues"}
    for extra in CLASSES[5:]:
        yoloe_map[extra.replace("_", " ")] = extra
    if not args.no_yoloe:
        try:
            sys.path.insert(0, str(HERE.parent))
            from discovery import Discovery
            yoloe = Discovery(vocab=list(yoloe_map), conf=args.yoloe_conf)
            yoloe.load()
            print(f"YOLOE ({yoloe.backend}) will label glasses and tissues")
        except Exception as e:
            print(f"  ! YOLOE not available ({e}); glasses/tissues must be labelled in the review UI")
            yoloe = None
    coco_map = {i: CLASSES.index(COCO_TO_OURS[n]) for i, n in model.names.items() if n in COCO_TO_OURS}

    counts = [0] * len(CLASSES)
    skipped = n_new = 0
    rejected = 0
    for src, name in items:
        if (labeled / "rejected" / f"{name}.jpg").exists():   # thrown out in the review UI: keep it out
            rejected += 1
            continue
        dst_img = labeled / "images" / f"{name}.jpg"
        dst_txt = labeled / "labels" / f"{name}.txt"
        if dst_txt.exists() and dst_img.exists() and not args.overwrite:   # already labelled/reviewed
            skipped += 1
            continue
        img = cv2.imread(str(src))  # cv2 applies EXIF orientation for JPEGs
        if img is None:
            print(f"  ! cannot read {src} (HEIC? export as JPEG)")
            continue
        h, w = img.shape[:2]
        if max(h, w) > args.max_side:
            s = args.max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if dst_txt.exists() and not args.overwrite:
            skipped += 1
            continue
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        lines = []
        for (cx, cy, bw, bh), c in zip(r.boxes.xywhn.tolist(), r.boxes.cls.int().tolist()):
            if c in coco_map:
                k = coco_map[c]
                counts[k] += 1
                lines.append(f"{k} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if yoloe is not None:
            h, w = img.shape[:2]                  # size after any shrinking
            for d in yoloe.detect(img):
                ours = yoloe_map.get(d["name"])
                if not ours:
                    continue
                x1, y1, x2, y2 = d["box"]
                k = CLASSES.index(ours)
                counts[k] += 1
                lines.append(f"{k} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        dst_txt.write_text("\n".join(lines) + ("\n" if lines else ""))
        n_new += 1
        print(f"  {name}: {len(lines)} boxes")

    print(f"\nAuto-labeled {n_new} images, kept {skipped} existing label files"
          + (f", skipped {rejected} rejected in review." if rejected else "."))
    print("New boxes per class: " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))
    print("Check every box in the review UI (fix or add the ones it missed):")
    print(f"    .venv/bin/python training/review.py --dir {labeled}")
    write_contact_sheets(labeled, sheet_dir)


if __name__ == "__main__":
    main()
