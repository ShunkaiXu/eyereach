# Training the EyeReach detector

We fine-tune `yolo11n` on photos taken from the gimbal camera. The result is copied to the project root as
`best.pt`, and the running app loads it by itself, without a restart.

Base classes, in this order (IDs 0 to 4): `water_bottle, cup, phone, glasses, tissues`, defined once in
`training/common.py`. Extra classes (for example `headphones`, typed on the `/train` page) are appended after
these in `training/extra_classes.txt`, so existing label IDs never change.

Run every command from the project root.

```
training/
  capture.py    photos from the gimbal camera (burst mode), webcam, or room scans  -> data/raw/
  autolabel.py  draft labels: YOLO11x for COCO classes, YOLOE for the rest         -> data/labeled/{images,labels}
  review.py     browser UI on http://localhost:8431 to fix, accept or reject       -> labels + data/labeled/review.json
  prepare.py    80/20 split of the accepted photos + data.yaml                     -> dataset/
  train.py      fine-tune yolo11n on the Mac GPU (mps)                             -> eyereach.pt + ../best.pt
  evaluate.py   stock yolo11n.pt against our model on labelled held-out photos     -> eval/chart.png, results.csv
  run_all.sh    prepare, train and evaluate in one command
```

The same steps (capture, auto-label, review, train) are also available in the browser at
`http://localhost:8420/train` while `server.py` is running.

## How many photos

- 40 to 60 photos per class (a photo with a cup and a phone counts for both), plus about 20 photos with none
  of the classes (empty table, bed, floor). That is about 150 to 250 photos in all.
- Take them from the gimbal at the real distance (1 to 3 m). Vary the place, angle, lighting (lamp on or off,
  window), the background and the object itself (different bottles, cups, phones, glasses, tissue boxes).
- Keep 15 to 30 extra photos for testing that are never trained on (`training/data/fresh`, see below).

## 1. Capture

The backend must be running (`server.py`). Point the gimbal at the table on the setup page, then:

```
.venv/bin/python training/capture.py --prefix cup --every 1.0
```

This saves one photo every second while you move objects around, change their position, and add or remove
things. Keys in the preview window: `a` pauses or resumes, `SPACE` saves one photo, `1` to `5` change the
prefix (`water_bottle`, `cup`, `phone`, `glasses`, `tissues`), `0` sets it to `empty`, and `q` quits.

- Source: the backend's relayed stream `http://localhost:8420/live.mjpg`. If that is not available it tries
  the Pi's stream directly, at the address set in `capture.py`. Use `--url http://<pi_host>:8080/stream` for
  another address, or `--webcam` for the Mac camera.
- Photos without a preview window: `--every 1 --count 20 --no-window`.
- Room-scan photos (whole-room views, useful as `empty` photos):
  `.venv/bin/python training/capture.py --import-scans 'scans/<one scan folder>/*.jpg'`.
  With no argument it imports every saved scan, which is mostly background.
- Phone photos: copy the JPEGs into `training/data/raw/`. On iPhone, set Camera > Formats > "Most Compatible".

## 2. Auto-label

```
.venv/bin/python training/autolabel.py training/data/raw
```

YOLO11x (downloaded into `training/weights/`) drafts boxes for the classes COCO knows:
`bottle -> water_bottle`, `cup` and `wine glass -> cup`, `cell phone -> phone`. The open-vocabulary YOLOE model
(from `models/`, see `discovery.py`) drafts boxes for glasses, tissues and any extra classes. If YOLOE is not
available, or with `--no-yoloe`, those boxes must be drawn in step 3.

Running it again on new photos never overwrites existing label files (unless `--overwrite`), and photos
rejected in review stay out.

## 3. Review

```
.venv/bin/python training/review.py            # opens http://localhost:8431
```

Each photo is shown large with its boxes. Every change is saved at once (YOLO `.txt` and `review.json`).

| Key | Action |
|---|---|
| `Enter` / `A` | accept the photo (boxes are right) and go to the next one to review |
| `E` | accept as empty (removes all boxes; use it for the no-object photos) |
| `X` | reject the photo (blurry or useless). It is moved to `labeled/rejected/`; `Z` on the next photo undoes this |
| drag | draw a new box, then press `1` to `5` for its class |
| `1` to `5` | class of the selected box: 1 water_bottle, 2 cup, 3 phone, 4 glasses, 5 tissues |
| `Tab` / `Shift+Tab` | select the next or previous box (or click a box) |
| `Backspace` / `D` | delete the selected box |
| `Z` | undo |
| `←` / `→` | previous or next photo; `N` goes to the next photo not reviewed yet |

The header shows progress and the number of boxes per class in accepted photos (red means under 40, or under
20 empty photos). Only accepted photos are used for training. Make the boxes tight around the object, and
draw every visible glasses and tissues object, since the drafts can miss them.

## 4. Train and evaluate

```
bash training/run_all.sh
```

1. `prepare.py` splits the accepted photos 80/20 into `training/dataset/` and warns about classes with fewer
   than 20 boxes.
2. `train.py` runs 60 epochs at imgsz 640, batch 16, on `mps`, and stops early after 15 epochs without
   improvement. The best weights are copied to `training/eyereach.pt` and to `best.pt` (the previous `best.pt`
   is kept in `training/backups/`). The running app picks up the new `best.pt` automatically.
3. `evaluate.py` runs on `training/data/fresh` if that folder has labels.

Options: `EPOCHS=30 bash training/run_all.sh`, `bash training/run_all.sh --device cpu` (if MPS fails),
`NO_DEPLOY=1 bash training/run_all.sh` (leave `best.pt` alone). The `/train` page runs the same script with
40 epochs. The individual steps are `.venv/bin/python training/prepare.py` and
`.venv/bin/python training/train.py`.

### Held-out test photos

Use 15 to 30 photos the model has never seen:

```
.venv/bin/python training/capture.py --prefix fresh --every 1.5 --out training/data/fresh_raw
.venv/bin/python training/autolabel.py training/data/fresh_raw --out training/data/fresh
.venv/bin/python training/review.py --dir training/data/fresh      # review every photo; only accepted ones count
.venv/bin/python training/evaluate.py training/data/fresh --save-images 6
```

`evaluate.py` compares the stock COCO `yolo11n.pt` with ours (`best.pt`, else `training/eyereach.pt`). For each
class it prints objects found (same class, IoU of at least 0.5, confidence of at least 0.4), objects missed,
false alarms, precision and milliseconds per image. It writes `training/eval/chart.png`, `results.csv` and,
with `--save-images`, side-by-side pictures in `training/eval/examples/`. COCO has no glasses or tissues
class, so those show as "n/a" for the baseline.

## Label format

`training/data/labeled/labels/<image>.txt`, one line per box, `class cx cy w h` (all normalised to 0 to 1):

```
0 0.512 0.430 0.080 0.210     # water_bottle
```

`labels/classes.txt` lists the class names in order. An empty `.txt` file marks a photo with no objects.

## Improving the model

Check what the held-out test gets wrong. Take 10 to 20 more photos of exactly that situation, review them,
and run `bash training/run_all.sh` again. More varied photos help more than more epochs.

False alarms on empty areas (walls, faces, an empty table) are best fixed with hard negatives: photos of
those areas, captured with the `empty` prefix and accepted with `E`. They train as background images.

`deploy.sh` and `fresh_test.py` date from when YOLO ran on the Pi. They are no longer needed, because
recognition runs on the Mac with `best.pt`.
