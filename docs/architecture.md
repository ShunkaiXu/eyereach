# EyeReach architecture

This document describes how the system is built, as implemented in the code. For the motivation and results, see the [README](../README.md).

## Overview

EyeReach has two machines. The Raspberry Pi 5 drives the gimbal (two Feetech bus servos) and streams its USB camera. It runs no recognition. The Mac does everything else: object recognition, the room map, face-gesture input, speech, logging and the web screens.

```
             Mac (server.py, aiohttp on 127.0.0.1:8420)
  +-------------------------------------------------------------------+
  | face_input.py   webcam -> MediaPipe -> gesture events             |
  | recognition.py  detector.py (YOLO) -> verify.py (CLIP)            |
  |                 -> personal.py (CLIP) -> tracking                 |
  | discovery.py    YOLOE suggestions (setup scan, proposals)         |
  | room.py         panorama stitching + object map (room.jpg/.json)  |
  | health.py       status lights + SSH restart of the Pi server      |
  | pilink.py       PiClient (WebSocket) + MjpegRelay (video)         |
  | web/            patient, setup, gestures and training pages       |
  +-----------------^----------------------------+--------------------+
                    | MJPEG over HTTP :8080      | JSON over WebSocket :8765
                    | (/stream, /health)         | (point, scan, center, ...)
  +-----------------+----------------------------v--------------------+
  | Raspberry Pi 5 (pi_server.py, systemd user service + watchdog)    |
  |   Camera thread -> StreamEncoder (one JPEG per frame, shared)     |
  |   Gimbal: 50 Hz motion controller -> scservo_sdk -> servos        |
  +-------------------------------------------------------------------+

  Browser (Chrome) <-> Mac: HTTP pages, /live.mjpg, /face.mjpg, /room.jpg, JSON over /ws
```

Data flow in normal use:

1. The Pi streams MJPEG. `MjpegRelay` keeps only the newest complete JPEG, without re-encoding.
2. `EyeReach.live_loop` decodes the newest frame about 10 times per second (`detector.live_fps`) and runs the recognition pipeline. Detections are converted to pan/tilt with the current gimbal pose and update the room map.
3. `FaceInput` turns webcam frames into gesture events (`prev`, `next`, `choose`, `emergency`, `ready`), which the server broadcasts to the screens.
4. The patient screen moves its highlight, asks the server to point the gimbal at the highlighted object (`look`), and sends a `request` when an action is chosen.
5. The server speaks the request with macOS `say`, writes `alerts.log` and `requests.csv`, and keeps the gimbal centred on the chosen object.

| Link | Endpoint | Protocol | Notes |
|---|---|---|---|
| Pi video | `http://<pi_host>:8080/stream` | `multipart/x-mixed-replace` MJPEG | `stream_port` in config |
| Pi health | `http://<pi_host>:8080/health` | JSON | same HTTP server as the stream |
| Pi commands | `ws://<pi_host>:8765` | JSON messages | `ws_port` in config |
| Mac server | `http://127.0.0.1:8420` | aiohttp: pages, MJPEG relays, JSON | port set by `--port` |
| Mac live state | `ws://127.0.0.1:8420/ws` | JSON messages | heartbeat 20 s |

## Gimbal and Pi

### Servo control

`pi_server.Gimbal` uses the workshop servo protocol (`scservo_sdk.PortHandler` and `sms_sts.WritePosEx`) on `pi.serial_port` (`/dev/ttyUSB0`, 115200 baud). Pan is servo ID 1 and tilt is ID 2. Angles are relative to the calibrated centre:

```
steps = 2048 + sign * deg / 0.08789      (clamped to 0..4095)
pan_sign = -1, tilt_sign = +1             (+pan = camera turns right, +tilt = looks up)
```

Each servo gets `WritePosEx(id, steps, track_speed=3400, track_acc=0)`, and only when its step value changes. The servo's own ramp is off because the Pi's controller does the easing. If the port cannot be opened, the server keeps streaming video and retries every 2 s. About 2 s of consecutive failed writes closes and reopens the port.

### Motion controller

`point()` only sets a target, clamped to `pan_limits_deg` [-175, 175] and `tilt_limits_deg` [-30, 30]. A control thread at `control_hz` (50 Hz) moves a setpoint towards the target and writes it to the servos.

| Parameter | Value | Effect |
|---|---|---|
| `max_speed_deg_s` | 120 | pan speed limit |
| `max_speed_tilt_deg_s` | 80 | tilt speed limit |
| `max_accel_deg_s2` | 300 | acceleration limit (soft starts and stops) |
| `follow_gain` | 8.0 /s | desired speed = gain x remaining error |
| `settle_s` | 0.3 | wait after stopping before a scan photo is taken |

The desired speed is also capped at `sqrt(2 * a_max * |error|)` so the setpoint can always brake in time. The setpoint snaps to the target when the error is below 0.05 degrees and the speed is below 1 degree/s. A second mode, `velocity`, turns at a commanded rate and stops by itself if no command arrives for 0.3 s.

### Camera and stream

The camera thread captures 640 x 480 with a one-frame buffer, so the newest frame is always fresh. After 20 failed reads it reopens the camera. A separate thread releases the device if `read()` hangs for more than 3 s.

`StreamEncoder` encodes each new frame once (`stream_fps` 20, `stream_width` 640, `jpeg_quality` 70) and every viewer receives the same JPEG. Each viewer socket has a small send buffer (`stream_sndbuf` 32768 bytes) and `TCP_NODELAY`, so a slow link drops frames instead of building up delay. Scan photos are sent at full size inside the WebSocket messages (JPEG quality 85, base64).

### WebSocket commands

| Message (Mac to Pi) | Reply | Purpose |
|---|---|---|
| `point {pan_deg, tilt_deg, ack, keep_lock}` | `pose` (unless `ack: false`) | set a target |
| `velocity {pan_dps, tilt_dps}` | `pose` at about 10 Hz | joystick-style motion |
| `center` | `pose` | go to 0, 0 |
| `scan {frames, tilts, step_deg}` | `scan_progress` per stop, then `scan_result` | room sweep |
| `get_frame` | `frame {jpeg_b64}` | one settled frame |
| `ping {t}` | `pong {t}` | keep-alive |
| `detect`, `live`, `lock`, `unlock` | | Pi-side YOLO, disabled while `pi.detect` is false |

Errors are answered with `error {message, request}` and the connection stays open.

### Health and restarts

`GET /health` returns uptime, camera frame age, camera reopen count, stream sequence number, servo port state, servo error count and the current pose.

Three layers keep the Pi server running:

1. **systemd.** `pi/eyereach-pi.service` runs `pi_server.py` as a user service with `Restart=always`, `RestartSec=2` and no start limit. `pi/install.sh` installs both units and enables lingering so they start at boot without a login.
2. **Pi watchdog.** `pi/watchdog.py` (standard library only, `eyereach-watchdog.service`) checks every 2 s that the process exists, that `/stream` delivers a complete JPEG within 3 s, and that port 8765 accepts a connection. After 10 s of failure it runs `run_server.sh`. It gives a new process 25 s to start and restarts at most once every 30 s.
3. **Mac watchdog.** `health.Health` checks every 2 s. If the WebSocket or the video has been dead for more than 10 s and the Pi still answers ping, it runs `run_server.sh` on the Pi over SSH (`BatchMode`), at most once every 60 s. If the Pi does not answer ping, it only reports "Pi not reachable".

On the Mac side, `PiClient` pings every 2 s, treats the socket as dead after 5 s of silence, and reconnects with a backoff from 0.5 s to 4 s. `MjpegRelay` reconnects when no complete frame has arrived for 2 s.

## Room map

### Scan pattern

A scan visits `scan_tilts` [-20, 0, 20] rows. In each row, pan stops are spread evenly over the pan limits with a step of at most `hfov * 0.7` (30% overlap). With `hfov_deg` 49 and limits of ±175 degrees that gives 12 stops per row (about 31.8 degrees apart), 36 photos in total. Rows alternate direction and the sweep starts at the nearer end. Before each photo the Pi waits until the gimbal has stopped plus `settle_s`, then takes the first frame captured after that time. Every raw photo is saved with its direction in `scans/<timestamp>/` (with `frames.json`). The server cancels the scan if no progress arrives for 25 s.

### Panorama geometry

The room picture is an equirectangular image in commanded gimbal coordinates. Pixel and direction convert directly:

```
x = ((pan + 180) mod 360) * px_per_deg
y = (tilt_max - tilt) * px_per_deg
```

With `room.px_per_deg` 10 and `room.tilt_range` [-32, 32] the picture is 3600 x 640 pixels. Clicking a pixel and sending its pan/tilt to the gimbal centres that point.

Camera pixels are mapped with a rotation-only pinhole model: `f = (w / 2) / tan(hfov / 2)`, the ray is rotated by the tilt and offset by the pan (`Room.pixel_to_angle`). The high-quality stitch also estimates a `Rig`: focal scale, tilt servo scale and offset, and mount roll. It is stored in `room.json` as `camera_rig` and used as a prior for the next scan.

### Stitching

During a scan each photo is projected straight into the picture so it fills in live. Pixels are weighted towards the photo centre and brightness is matched gently to what is already there. When the scan finishes, `stitch_hq` rebuilds the picture from all photos:

1. **Pose refinement.** SIFT features, ratio-test matching between overlapping pairs, and RANSAC on the displacement in panorama angles (1 degree threshold, at least 12 inliers). One least-squares problem with a Huber loss solves small pan, tilt and roll corrections per photo plus the rig. The level photo nearest pan 0 is the anchor, and priors keep errors from accumulating round the 360 degrees. Several starting focal scales are tried (plus the previous rig), and the solution whose overlaps agree best photometrically wins.
2. **Exposure.** Block gain and offset per photo (3 x 5 grid), solved with Huber IRLS.
3. **Seams.** Graph-cut seams on colour and gradient at half scale, made periodic so both ends of the 360 degree picture meet.
4. **Blending.** Multi-band blending (7 bands), then push-pull filling of uncovered gaps.

If anything fails, a simpler stitch is used: the level row first, then each photo nudged by phase correlation (up to 8 degrees), keeping a nudge only if the overlap correlation improves. Objects found in scan photos are re-projected with the refined photo poses. `python room.py restitch scans/<folder>` rebuilds the picture offline from saved photos.

### Object map

`room.json` holds four lists:

| Layer | Source | Behaviour |
|---|---|---|
| `fixed` | caregiver names a point on the picture, or accepts a discovery suggestion | never changed by scans |
| `moving` | recognition results from scans and live frames | updated live, aged out when missing |
| `spots` | caregiver marks usual places (bedside table, tray, shelf) | checked first by "Look around again" |
| `phrases` | caregiver's own phrases | added to the defaults from `actions.yaml` |

At the end of a scan, detections of the same name within 12 degrees are merged (the most central view wins) and replace the moving layer.

While the gimbal is still (no command for 0.8 s), live detections with confidence of at least 0.55 update the moving layer. A detection within 15 degrees of an existing entry of the same name updates its position if it moved by more than 1.5 degrees. Otherwise a new entry is added. An object whose position is inside the central 80% of the view but has not been seen for 4 s is removed and logged as "no longer where it was". The map is saved 2 s after a change. It is pushed to the screens only when the set of names changes, or at most every 30 s, so the patient's choices do not shift while browsing.

Moved objects are searched for only on request:

- **Find** (`find_object`) looks at the last known direction, then ±35 and ±70 degrees of pan, then at tilt -20, spending 2.2 s at each.
- **Re-check** (`recheck`, the patient's "Look around again") visits every spot and every moving object for 5 s each. If an object has gone, it starts a full scan.

### Pointing and centring

When the patient highlights an object, the screen sends `look` with its stored pan/tilt and the Pi turns there. After a request, the server locks onto the object by name. Each live frame, if the closest matching detection is off-centre by more than 4% of the width or 5% of the height, the server sends a new target of `pose + lock_gain * error * fov` (`lock_gain` 0.5), at most every 0.3 s. If the object is not seen within 2.5 s of the request, `find_object` searches for it. Once the object has been seen and then disappears for `lock_lost_s` (5 s), the server broadcasts `taken`, logs that the request is done, and the screen shows "Done".

## Recognition pipeline

`recognition.Recognizer` runs, per live frame:

```
YOLO (any class, lowest threshold) -> per-class threshold + friendly name -> action-class filter
  -> CLIP verify -> personal items (CLIP on proposals) -> merge -> temporal tracking
```

Scan photos go through the same stages without tracking (`detect_once`).

### Detector

`detector.Detector` loads the first weights it finds: `detector.model_path` (`best.pt`), then `training/eyereach.pt`, searching the project root, `models/`, `training/` and `training/weights/`. If none exists it uses `detector.fallback` (`yolo11n.pt`, pretrained COCO). It runs on `mps` when available, else `cpu`, and warms up on a blank frame before use.

The weights file is watched. At most every 2 s, `detect()` checks for new or changed weights. A file modified less than 1 s ago is left until the next check. The new model is swapped in only after it has loaded and run once. A file that fails to load is not retried until it changes. `training/train.py` copies weights atomically, so a half-written file is never loaded. When the detector version changes, the tracker drops all tracks because class names may differ.

### Thresholds and class filter

The default threshold is `detector.conf_threshold` (0.45). `detector.class_conf` can set a threshold per YOLO class or friendly name (not set in the shipped config). YOLO runs once at the lowest of these thresholds (0.10 when personal items exist, for proposals) and results are filtered per class. Class names are mapped through `friendly_names`. With `recognition.only_action_classes` (default true), only names that have an entry under `by_name` in `actions.yaml` are kept, plus personal items. `allow_classes` and `ignore_classes` apply only when that option is false.

### CLIP verification

`verify.Verifier` uses the CLIP ViT-B/32 model shared with personal items. Text embeddings are built for the synonyms of every friendly name plus a list of look-alikes (screwdriver, cable, pen, keyboard, hand and others), each averaged over three prompt templates. For a crop padded by 8%, it computes a softmax over 100 x cosine similarity. A detection is dropped only if both are true:

- the most likely phrase is a look-alike with probability of at least 0.5;
- the summed probability of the claimed name's synonyms is below `verify.min_prob` (0.20).

In live mode a verdict is reused for 0.5 s for a box of the same name with IoU of at least 0.5.

### Smoothing and tracking

Detections are matched to tracks by name, with IoU of at least 0.3 or a centre distance of at most 0.5 times the box diagonal. A track is shown once it has matched in 4 of the last 6 frames, and is kept for 0.6 s after it disappears (`held: true`). Boxes and confidence are smoothed with weight 0.5 on the newest value. Track IDs keep increasing. The server resets the tracker after a scan and when the pose changes by more than 4 degrees between frames.

### Personal items

A caregiver teaches an item with a name, a base class and 3 to 5 photos in the setup page. `personal.PersonalItems` stores the photos and their L2-normalised CLIP embeddings under `personal/`. CLIP weights are loaded from `models/` with `strict=True`. Downloads are off unless `EYEREACH_ALLOW_DOWNLOAD=1`.

Live search runs at most once per second:

1. Proposals are YOLO boxes of any class with confidence of at least 0.10, plus cached YOLOE boxes, each padded by 10%.
2. Each proposal is compared with every item (maximum cosine over the item's photos). Nine fixed background patches are scored too, and the median over all crops stands for the rest of the frame.
3. An item is found if its best proposal reaches `personal.threshold` (0.88), or reaches `live_min_sim` (0.80) and exceeds the median by `live_margin` (0.08).
4. If no proposal qualifies, a fallback searches fixed square and wide patches (at most every 3 s; about 100 CLIP crops, 300 to 500 ms according to the code comment) and tightens the best patch by hill-climbing.

Between searches, each personal box follows the current YOLO box at the same place (IoU above 0.5). A personal item replaces generic boxes that overlap it (IoU above 0.3).

### Discovery during setup

`discovery.Discovery` provides open-vocabulary detection. Backends are tried in order: YOLOE with text prompts (`yoloe-26s-seg.pt` with MobileCLIP2, or `yoloe-11s-seg.pt`), YOLO-World v2, prompt-free YOLOE, and a COCO model as a last resort. Vocabulary text embeddings are cached in `models/`, so no text encoder is needed after the first run.

During a scan, each photo is run through discovery. Detections of fixed-type things (window, door, curtain, lamp, television and similar) with confidence of at least 0.35 become suggestions. Names that YOLO already handles or that the caregiver already named are skipped, and duplicates within 15 degrees are merged. Up to 20 suggestions are shown for the caregiver to accept or dismiss. Live, YOLOE boxes are also used as personal-item proposals at most once per second.

## Patient input

`face_input.FaceInput` reads the Mac webcam with MediaPipe Face Landmarker in video mode (one face, blendshapes and the facial transformation matrix). All settings come from `patient.yaml`. The default input mode is `lips`; the other modes (`one`, `mouth`, `winks`, `pucker_blink`) use the same quality gate and baselines.

### Lips mode

| Signal | Measure | Value in `patient.yaml` |
|---|---|---|
| Move left / right | lip shift: mean x of lip landmarks 13, 14, 0, 17 minus the nose midline (landmarks 168 and 1), divided by face width (landmarks 234 to 454) | `move` 0.018, held `move_hold_s` 0.2 s |
| Choose | `browInnerUp` blendshape relative to the resting level | `confirm_threshold` 0.4, held `choose_hold_s` 0.6 s |
| Emergency | both eyes closed (minimum of `eyeBlinkLeft` and `eyeBlinkRight`) relative to rest | above 0.5 for `help.hold_s` 3.0 s |

A push to the patient's left gives `prev` and to the right gives `next`. The lip switch re-arms when the lips return about halfway (below 0.6 to 0.8 of `move`, depending on the peak) or cross to the other side. The eyebrow switch re-arms when the value falls below 0.6 of its threshold, and a confirm only counts if it starts from a relaxed face. The two switches are independent. Emergency works from any screen in every mode. A `ready` event plays a short sound when a choice is accepted.

### Baselines

- **Blendshapes.** The resting level is the 20th percentile of the last 15 s (capped at 0.85), updated every 0.5 s. The reported value is `(v - rest) / (1 - rest)`. Nothing fires in the first 2 s.
- **Lip shift.** The rest position is the median of the first 2 s. It then follows slow drift while within 0.008 of rest. If the lips read as pushed (beyond 0.012) for more than 4 s, the current position becomes the new rest.

### Quality gate

Each frame is classified as `ok`, `no_face`, `too_dark`, `too_bright`, `too_far`, `too_close`, `turned_away`, `low_confidence` or `blurry`, with 10% hysteresis. Limits: face brightness 45 to 215, face width 0.10 to 0.65 of the frame, at most 15% of key points off-screen, yaw and pitch within 40 degrees (`quality` in `patient.yaml`; code default 35), sharpness of at least 15, and landmark jitter of at most 0.05 of face width.

A bad frame is never fed to the gestures. If quality stays bad for 0.3 s, every hold in progress is cancelled and input freezes. It unfreezes after 0.5 s of good frames, and a re-acquired face must return to rest before any switch can fire.

### Recalibration

After 2 s of learning (`learn_s`), the recalibrator keeps a reference of face brightness, size, centre and yaw. It relearns the resting face (with input frozen) when:

- brightness changes by more than 40% for 3 s (`light_change`, `light_s`);
- face size changes by more than 40%, the centre moves by more than 0.22 of the frame, or yaw changes by more than 28 degrees, for 2.5 s (`size_change`, `move`, `yaw_change`, `move_s`).

While a move is pending, gestures are also frozen. A re-acquired face is compared at once.

## Screens and messages

| Page | File | Used by | Purpose |
|---|---|---|---|
| `/` | `web/patient.*` | patient | gestures only. Up to 4 objects or phrases per screen plus Back and More. Highlighting turns the camera and speaks the name. Choosing an object shows its actions from `actions.yaml`. Includes "Say something", "Call nurse" and "Look around again". |
| `/setup` | `web/setup.*` | caregiver | **Set up**: five steps (scan, check results and name fixed things or spots, personal items, phrases, test gestures). **Live view**: live camera with boxes, the recognition stages, the room picture and the request and alert log. |
| `/gestures` | `web/gestures.html` | caregiver | live level of every gesture, to choose an input mode |
| `/train` | `web/train.html`, `train_ui.py` | developer | capture, auto-label, review and train without a terminal |

Every page accepts `?demo=1`, which renders fake data and sends no commands. On the patient screen the caregiver can press `A` to acknowledge an emergency. The arrow keys and Enter simulate gestures for testing.

Other HTTP endpoints: `/live.mjpg` (relayed Pi stream), `/face.mjpg` (mirrored self-view), `/room.jpg`, `/crop.jpg?pan&tilt&w&h&px` (an object tile cut from the room picture), `/capture.jpg?cls` or `?x1&y1&x2&y2` (personal-item photo), `/proposals.json` (candidate boxes for the photo step), `/health.json` and `/static/`.

### Browser to Mac (`/ws`, field `cmd`)

| Command | Fields | Effect |
|---|---|---|
| `look` | `pan, tilt` | point the gimbal, clears any lock |
| `center` | | point to 0, 0, clears any lock |
| `scan` | | full room scan |
| `recheck` | `spoken` | check spots and known places, scan if something is missing |
| `find` | `name, spoken` | search for one object |
| `request` | `item, cls, action, say, priority, seconds, gestures` | speak, alert, log, lock on the item |
| `speak` | `text` | say a phrase |
| `emergency` / `ack` | | start / stop the alarm |
| `fixed_add` / `fixed_remove` | `name, pan, tilt, w, h` / `id` | edit the fixed layer |
| `spot_add` / `spot_remove` | `name, pan, tilt` / `id` | edit usual spots |
| `suggest_accept` / `suggest_dismiss` | `id, name` | handle a discovery suggestion |
| `phrase_add` / `phrase_remove` | `text` | edit the caregiver's phrases |
| `personal_add` / `personal_remove` | `name, base_cls, photos[]` / `id` | teach or remove a personal item |
| `clear_moving` | | empty the moving layer |
| `pause_input` | `on` | ignore gestures |

### Mac to browser (field `t`)

| Type | Content |
|---|---|
| `status` | Pi connection, video, pose, field of view, health lights, scan progress, re-check and search state (at least once per second) |
| `room` | object map with actions per object, phrases, personal items, suggestions, known classes, detector weights |
| `room_image` | new picture version (sent per scan photo) |
| `live` | stable detections with pan/tilt, lock state and pipeline timings |
| `face` | gesture levels, quality and calibration state (about 12 times per second) |
| `gesture` | `prev`, `next`, `choose` or `emergency` |
| `patient` | input mode and scan settings (on connect) |
| `taken` | the locked object was picked up |
| `emergency` | alarm on or off |
| `log`, `log_history` | caregiver log entries |
| `toast` | short message for the screen |

## Training pipeline

The scripts in `training/` fine-tune `yolo11n` on photos taken through the gimbal camera. The class list is defined once in `training/common.py`: `water_bottle, cup, phone, glasses, tissues`, followed by any extra classes from `extra_classes.txt` or photo names (for example `headphones`), so existing label IDs never change.

| Step | Script | Output |
|---|---|---|
| Capture | `capture.py` (relayed gimbal stream, webcam or scan photos), or the `/train` page (one frame every 0.5 s) | `data/raw/` |
| Auto-label | `autolabel.py`: YOLO11x for COCO classes (bottle, cup, wine glass, cell phone mapped to ours, conf 0.35); YOLOE for glasses, tissues and extra classes (conf 0.30) | `data/labeled/{images,labels}`, contact sheets |
| Review | `review.py`, keyboard browser UI on port 8431 | corrected labels, `review.json` |
| Prepare | `prepare.py`: 80/20 split of accepted photos only, invalid lines dropped | `dataset/`, `data.yaml` |
| Train | `train.py`: imgsz 640, batch 16, `mps`, early stop after 15 epochs without progress | `training/eyereach.pt` and `best.pt` (previous one kept in `training/backups/`) |
| Evaluate | `evaluate.py`: stock `yolo11n.pt` against ours, match at IoU 0.5 | `eval/results.csv`, `eval/chart.png` |

`run_all.sh` runs prepare, train and evaluate (60 epochs by default; the `/train` page uses 40). Auto-labelling never overwrites existing labels, and photos rejected in review stay out. The running server picks up the new `best.pt` without a restart.

Hard negatives are photos with none of the classes (prefix `empty`, accepted with `E` in review). They are kept as background images with empty label files, so the model learns that walls, faces and an empty table are not objects. `pointing_test.py` measures pointing accuracy on the live system and moves the camera, so it only runs with `--go`.

## Configuration files

### `config.yaml` (shared by the Mac and the Pi)

| Key | Controls |
|---|---|
| `pi_host`, `ws_port`, `stream_port` | where the Mac finds the Pi |
| `detector.*` | weights, fallback, `conf_threshold`, `imgsz`, `live_imgsz`, `live_fps`, `lock_gain`, `lock_lost_s` |
| `personal.*` | `threshold`, `live_min_sim`, `live_margin` |
| `verify.*` | `enabled`, `min_prob` |
| `discovery.enabled` | YOLOE suggestions during scans |
| `pan_limits_deg`, `tilt_limits_deg` | gimbal limits (both machines clamp) |
| `friendly_names` | YOLO class to spoken name |
| `allow_classes`, `ignore_classes` | class filter when `recognition.only_action_classes` is false, and labels for CLIP verification |
| `bed_label` | label written in `alerts.log` |
| `mac.camera_index`, `mac.face_model` | webcam and MediaPipe model for face input |
| `pi.*` | serial port, servo IDs and signs, centre, controller limits, camera size, `hfov_deg`, `scan_tilts`, stream settings, `detect` (Pi-side YOLO, false) |
| `room.tilt_range`, `room.px_per_deg` | panorama band and resolution |

Optional sections not in the shipped file: `detector.class_conf`, `recognition.*` (see `DEFAULTS` in `recognition.py`), `discovery.fixed_things` and `discovery.min_conf`. The other `mac.*` keys and the `vlm_*` keys belong to an earlier prototype and are not read by `server.py`.

### `patient.yaml`

| Key | Controls |
|---|---|
| `input` | `lips`, `one`, `mouth`, `winks` or `pucker_blink` |
| `scan_mode`, `auto_scan_s` | `step` (gestures move the highlight) or `auto` (highlight moves by itself) |
| `speak_items`, `voice` | read each highlighted item aloud, macOS voice |
| `lips`, `mouth`, `winks`, `next`, `choose` | thresholds and hold times per input mode |
| `help.hold_s` | eyes closed for this long raises the alarm |
| `recalibrate`, `quality` | relearning triggers and quality limits |

### `actions.yaml`

| Key | Controls |
|---|---|
| `by_name` | actions per object name: `label` on screen, `say` spoken text, optional `priority`. These names also decide which detections are shown. |
| `default` | actions for any other object (`{name}` is replaced) |
| `phrases` | default "Say something" phrases |
| `help` | the "Call nurse" request (priority high) |

## Testing

Tests run on the Mac without a camera, the Pi or a GPU, except where noted.

| File | Covers |
|---|---|
| `tests/test_gestures.py` | gesture state machines (warm-up, lips, eyebrow confirm, blinks, emergency, other modes), quality classification and gate, recalibration, and `FaceInput` end to end with a fake frame source; synthetic time at 30 fps |
| `tests/test_recognition_pipeline.py` | `Recognizer` with fake models: 4-of-6 smoothing, hold time, stable track IDs, per-class thresholds, action filter, CLIP drops and verdict cache, personal-item proposals and patch fallback, proposal ordering, and detector hot swap |
| `tests/test_recognition.py` | standalone smoke test for `personal.py` and `discovery.py` on the Ultralytics sample images. With CLIP weights in `models/` it also prints a threshold calibration table; without them it checks that personal items degrade without errors |

```
.venv/bin/python -m pytest tests/test_gestures.py tests/test_recognition_pipeline.py -q
.venv/bin/python tests/test_recognition.py      # exits non-zero on failure
```
