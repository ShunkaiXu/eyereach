# EyeReach: training our own YOLO model

We fine-tune `yolo11n` on photos taken **from the gimbal camera** for our 5 classes. The result is copied to
the project root as `best.pt`, and the running app swaps it in by itself (you don't need to restart anything).

Classes (in this order, ids 0–4): `water_bottle, cup, phone, glasses, tissues`
(defined once in `training/common.py`).

Run every command from the project root (`eyereach/`).

```
training/
  capture.py    photos from the gimbal camera (burst mode), webcam, or the room scans -> data/raw/
  autolabel.py  pre-label with the big COCO model (yolo11x)                  -> data/labeled/{images,labels}
  review.py     browser UI on http://localhost:8431 to fix / accept / reject  -> labels + data/labeled/review.json
  prepare.py    80/20 split of the ACCEPTED photos + data.yaml               -> dataset/
  train.py      fine-tune yolo11n on the Mac GPU (mps)                       -> eyereach.pt + ../best.pt
  evaluate.py   yolo11n.pt vs our model on labelled fresh photos             -> eval/chart.png, results.csv
  run_all.sh    prepare -> train -> evaluate, in one command
```

## How many photos

- **40–60 photos per class** (a photo with a cup and a phone counts for both), plus **~20 photos with none of
  our objects** (empty table, bed, floor). That is about 150–250 photos in all.
- Take them **from the gimbal** at the real distance (1–3 m). Vary the place, angle, lighting (lamp on/off,
  window), the background and the object itself (different bottles, cups, phones, glasses, tissue boxes/packs).
- Keep **15–30 extra photos for testing** that are never trained on (`training/data/fresh`, step 6).

## 1. Capture

The backend must be running (`server.py`). Point the gimbal at the table on the setup page, then:

```
.venv/bin/python training/capture.py --prefix cup --every 1.0
```
This saves one photo every second while you move objects around, change their position, and add or remove
things. Keys in the preview window: `a` pauses or resumes, `SPACE` saves one photo, `1`–`5` changes the
prefix (`water_bottle`, `cup`, `phone`, `glasses`, `tissues`), `0` sets it to `empty`, and `q` quits.
- Source: the backend's relayed stream `http://localhost:8420/live.mjpg`. If that isn't available it uses the
  Pi directly (`http://172.20.10.3:8080/stream`). Use `--url ...` for another stream, or `--webcam` for the
  Mac camera.
- Photos without a preview window: `--every 1 --count 20 --no-window`.
- Room-scan photos (whole-room views, good for "empty" photos):
  `.venv/bin/python training/capture.py --import-scans 'scans/<one scan folder>/*.jpg'`
  (with no argument it imports every scan, which is 480+ photos and mostly background).
- Phone photos: copy the JPEGs into `training/data/raw/`. On iPhone, set Camera > Formats > "Most Compatible".

## 2. Auto-label

```
.venv/bin/python training/autolabel.py training/data/raw
```
yolo11x (in `training/weights/`) pre-labels every new photo. The COCO classes map onto ours like this:
`bottle → water_bottle`, `cup`/`wine glass → cup`, `cell phone → phone`.
**glasses and tissues are never auto-labelled**, so you add those in step 3.
Running it again on new photos never overwrites labels you have already fixed. Photos you rejected in
review stay out.

## 3. Review (fast, keyboard)

```
.venv/bin/python training/review.py            # opens http://localhost:8431
```
Each photo is shown large with its boxes. Every change is saved straight away (YOLO `.txt` + `review.json`).

| Key | Action |
|---|---|
| `Enter` / `A` | accept the photo (boxes are right) and go to the next one to review |
| `E` | accept as **empty** (removes all boxes; use it for the ~20 no-object photos) |
| `X` | reject the photo (blurry or useless). It is moved to `labeled/rejected/`; `Z` on the next photo undoes this |
| drag | draw a new box, then press `1`–`5` for its class |
| `1`–`5` | class of the selected box: 1 water_bottle, 2 cup, 3 phone, 4 glasses, 5 tissues |
| `Tab` / `Shift+Tab` | select the next / previous box (or click a box) |
| `Backspace` / `D` | delete the selected box |
| `Z` | undo |
| `←` / `→` | previous / next photo; `N` = next photo not reviewed yet |

The header shows progress and the **boxes per class in accepted photos** (red = under 40, or under 20 empty
photos). **Only accepted photos are used for training.** Make the boxes tight around the object, and draw
every glasses and tissues object you can see.

## 4–6. Train and evaluate: one command

```
bash training/run_all.sh
```
1. `prepare.py` splits the accepted photos 80/20 into `training/dataset/` and warns about classes with under 20 boxes.
2. `train.py` runs 60 epochs, imgsz 640, batch 16, on `mps`, stopping early after 15 epochs without progress.
   That takes roughly 5–15 min for 200 photos. The best weights go to `training/eyereach.pt` **and** `best.pt`
   (the old `best.pt` is kept in `training/backups/`). The app picks up the new `best.pt` automatically.
3. `evaluate.py` runs on `training/data/fresh` if it has labels.

Options: `EPOCHS=30 bash training/run_all.sh`, `bash training/run_all.sh --device cpu` (if MPS fails),
`NO_DEPLOY=1 bash training/run_all.sh` (don't touch `best.pt`).
The individual steps: `.venv/bin/python training/prepare.py`, `.venv/bin/python training/train.py`.

### Fresh test photos (for the slide)

Use 15–30 photos the model has **never** seen:
```
.venv/bin/python training/capture.py --prefix fresh --every 1.5 --out training/data/fresh_raw
.venv/bin/python training/autolabel.py training/data/fresh_raw --out training/data/fresh
.venv/bin/python training/review.py --dir training/data/fresh      # review EVERY photo (only accepted ones count)
.venv/bin/python training/evaluate.py training/data/fresh --save-images 6
```
`evaluate.py` compares the stock COCO `yolo11n.pt` with ours (`best.pt`, else `training/eyereach.pt`). For each
class it prints objects found (same class, IoU ≥ 0.5, conf ≥ 0.4), objects missed, false alarms, precision
and ms per image. It writes `training/eval/chart.png` (bar chart for the slide), `results.csv` and, with
`--save-images`, side-by-side pictures in `training/eval/examples/`. COCO has no glasses or tissues class, so
those show as "n/a" for the baseline.

## Label format (for other tools)

`training/data/labeled/labels/<image>.txt`, one line per box, `class cx cy w h` (all 0–1):
```
0 0.512 0.430 0.080 0.210     # water_bottle
```
`labels/classes.txt` lists the class names in order. An empty `.txt` file means a photo with no objects.

## Improving the model

Look at what the fresh test gets wrong. Take 10–20 more photos of exactly that situation, review them, and
run `bash training/run_all.sh` again. More varied photos help more than more epochs.

(`deploy.sh` and `fresh_test.py` are from when YOLO ran on the Pi and are no longer needed: recognition now
runs on the Mac with `best.pt`.)
