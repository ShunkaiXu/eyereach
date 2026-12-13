"""Shared settings for the EyeReach training scripts (one place for the class list)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent          # training/
ROOT = HERE.parent                              # project root

# Our classes, in this exact order (ids 0-4). Changing the order invalidates existing labels!
CLASSES = ["water_bottle", "cup", "phone", "glasses", "tissues"]

# Extra objects (typed on the /train page, e.g. "headphones") are appended after the 5, in a fixed order kept in
# extra_classes.txt, so existing label ids never change. Found automatically from photo names in data/raw.
EXTRA_FILE = Path(__file__).resolve().parent / "extra_classes.txt"


def _load_extras():
    names = []
    if EXTRA_FILE.exists():
        names = [l.strip() for l in EXTRA_FILE.read_text().splitlines() if l.strip()]
    raw = Path(__file__).resolve().parent / "data" / "raw"
    if raw.is_dir():
        for f in sorted(raw.iterdir()):
            stem = f.stem
            name = stem.split("_20")[0] if "_20" in stem else stem.rsplit("_", 1)[0]
            if name and name not in ("empty", "none", "nothing") and name not in CLASSES and name not in names:
                names.append(name)
    if names:
        EXTRA_FILE.write_text("\n".join(names) + "\n")
    return names


CLASSES.extend(n for n in _load_extras() if n not in CLASSES)

# COCO class name -> our class name, for auto-labelling and for comparing with the stock COCO model.
# glasses and tissues do not exist in COCO: humans label those.
COCO_TO_OURS = {
    "bottle": "water_bottle",
    "cup": "cup",
    "wine glass": "cup",
    "cell phone": "phone",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Box colours (BGR) per class id, used in contact sheets
COLORS = [(255, 128, 0), (0, 200, 255), (255, 0, 200), (0, 0, 255), (0, 170, 0),
          (200, 80, 160), (0, 140, 140), (90, 90, 230), (40, 160, 230), (150, 150, 0)]
