#!/usr/bin/env python3
"""Fine-tune yolo11n (small enough for the Pi 5 CPU) on training/dataset/.

Defaults: imgsz 640, 60 epochs, batch 16, device mps, early-stop patience 15, standard
Ultralytics augmentations (mosaic, HSV colour jitter, flips, scale/translate) + light rotation.

At the end it copies the best weights to training/eyereach.pt AND to the project root best.pt
(the running app hot-swaps best.pt; the old one is kept in training/backups/), then prints
precision / recall / mAP50 per class on the validation set.

Examples:
    .venv/bin/python training/train.py
    .venv/bin/python training/train.py --epochs 100 --batch 8
    .venv/bin/python training/train.py --device cpu          # if MPS misbehaves
    .venv/bin/python training/train.py --no-deploy           # don't touch the app's best.pt
"""
import argparse
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def atomic_copy(src, dst):
    """Copy via a temp file + rename, so the app never loads a half-written best.pt."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "dataset" / "data.yaml"))
    ap.add_argument("--model", default=str(HERE / "weights" / "yolo11n.pt"), help="start weights (default yolo11n)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps", help="mps / cpu")
    ap.add_argument("--patience", type=int, default=15, help="stop early after N epochs w/o improvement")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="eyereach", help="run name under training/runs/")
    ap.add_argument("--out", default=str(HERE / "eyereach.pt"), help="where to copy the best weights")
    ap.add_argument("--deploy", default=str(ROOT / "best.pt"),
                    help="also copy the best weights here for the running app (default: project-root best.pt)")
    ap.add_argument("--no-deploy", action="store_true", help="do not copy to best.pt")
    ap.add_argument("--project", default=str(HERE / "runs"), help="runs folder (default training/runs)")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} missing - run prepare.py first.")

    from ultralytics import YOLO
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)  # downloads yolo11n.pt into training/weights/ if needed
    model.train(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
        patience=args.patience, workers=args.workers,
        project=args.project, name=args.name, exist_ok=False,
        pretrained=True, plots=True, seed=0,
        # augmentations (Ultralytics defaults are on; a few made explicit / tuned for a room camera)
        augment=True, mosaic=1.0, close_mosaic=10, fliplr=0.5, flipud=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=5.0, translate=0.1, scale=0.5,
    )

    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.last)
    atomic_copy(best, args.out)
    print(f"\nBest weights: {best}\nCopied to:    {args.out}")
    if not args.no_deploy and args.deploy:
        dep = Path(args.deploy)
        if dep.exists():
            bdir = HERE / "backups"
            bdir.mkdir(exist_ok=True)
            keep = bdir / f"best_{time.strftime('%Y%m%d_%H%M%S')}.pt"
            shutil.copy2(dep, keep)
            print(f"Old {dep.name} kept as {keep}")
        atomic_copy(best, dep)
        print(f"Deployed to:  {dep}   (the running app picks it up automatically)")

    # Validate the copied weights and print per-class numbers
    final = YOLO(args.out)
    m = final.val(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
                  plots=False, verbose=False, project=args.project, name=args.name + "_val", exist_ok=True)
    box = m.box
    print(f"\n{'class':<14}{'P':>7}{'R':>7}{'mAP50':>8}")
    evaluated = {int(c): i for i, c in enumerate(box.ap_class_index)}
    for c, name in final.names.items():
        if c in evaluated:
            p, r, ap50, _ = box.class_result(evaluated[c])
            print(f"{name:<14}{p:>7.2f}{r:>7.2f}{ap50:>8.3f}")
        else:
            print(f"{name:<14}{'-':>7}{'-':>7}{'n/a':>8}   (no boxes in val set)")
    print(f"{'ALL':<14}{box.mp:>7.2f}{box.mr:>7.2f}{box.map50:>8.3f}")
    print(f"\nNext: .venv/bin/python training/evaluate.py training/data/fresh")


if __name__ == "__main__":
    main()
