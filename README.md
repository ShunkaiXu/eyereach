# EyeReach

A pan-tilt camera that points at objects for people with late-stage ALS.

The patient browses the things in their room with a small lip movement and chooses with raised eyebrows. The camera turns to the real object and holds on it, the laptop says the request out loud, and anyone who walks in can see which object is meant.

Built in one day at the HKU AI Workshop (YOLO Camera Tracker), Shanghai, December 2026.

![The gimbal camera beside the patient turns toward the table; the laptop shows the patient screen](docs/hardware.jpg)

## Why

80 to 95% of people with ALS cannot meet their daily communication needs by speech at some point ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6072854)). In the late stage, hands and head stop working and eye control tires ([Frontiers 2020](https://doi.org/10.3389/fnhum.2020.595890)). The person still knows what they want, but can't say which object or point to it, so the caregiver has to guess.

Voice assistants need speech, eye-gaze boards need reliable eyes, and reading options aloud needs a caregiver in the room. None of them shows the physical object. EyeReach does.

## How it works

![Left: lips shifted to browse. Right: eyebrows up to choose.](docs/gestures.jpg)

![Patient screen after choosing: the camera points at the headphones while the request is spoken](docs/screen_request.jpg)

![After the request: the headphones the camera pointed at, now on](docs/result.jpg)

1. **Room map.** The gimbal takes 36 photos (3 tilt rows × 12 pan steps) and stitches a 360° panorama. Every pixel maps to a motor angle, so every object found has a saved direction.
2. **Recognition.** Our fine-tuned YOLO finds the objects. CLIP checks each box and drops confident mistakes (it rejected a screwdriver YOLO had called a TV remote). CLIP also recognises the patient's own items from 3 to 5 photos, without retraining.
3. **Control.** MediaPipe Face Landmarker tracks the face. A lip shift of 1.8% of face width moves the selection, eyebrows held for 0.6 s choose, and both eyes closed for 3 s calls for help. It learns each person's resting face first.
4. **Pointing.** The gimbal turns to the saved direction, then a proportional centring loop (the workshop tracker's idea) keeps the object in the middle of the view while the request is spoken and logged for the nurse.

![The request is spoken and the camera holds on the object until someone picks it up](docs/screen_done.jpg)

```
Raspberry Pi 5 + USB camera + 2× Feetech STS3215     MacBook (all AI, local)
  pi_server.py                                         server.py
  MJPEG stream :8080  ───────── 5 GHz Wi-Fi ────────►  YOLO → CLIP → room map
  gimbal WebSocket :8765  ◄───────────────────────────  point / centre commands
                                                        MediaPipe face input
                                                        web UI :8420 (patient + caregiver)
```

## Our model

The generic YOLO is trained on eye-level internet photos and has no glasses, tissues or headphones class. Our camera sits low beside a bed, looking across a table, so we fine-tuned YOLO11n on our own photos.

![Training photos with labels, taken through the gimbal camera](docs/training_labels.jpg)

- **Data:** 192 photos through the gimbal camera: about 34 for each of water bottle, phone, glasses, tissues and headphones, plus 21 photos with none of them. Draft boxes came from YOLO11x and the open-vocabulary YOLOE, then we checked the labels in our review tool (`training/review.py`).
- **Training:** 40 epochs, 640 px, on the Mac GPU, about 8 minutes (`training/run_all.sh`).

| Test | Generic YOLO11n | Ours |
|---|---|---|
| Objects found, 37 held-out objects | 0% | **97%** |
| Validation mAP50 | | 0.975 |
| Photos with a false alarm, 21 empty areas of a new room scan | | v1: 13 → v2: **0** |

The held-out photos come from the same session as the training photos, so the 97% is optimistic. The new scan is what found the real weakness: v1 saw "glasses" on faces and walls. Adding 21 empty photos as hard negatives fixed it.

## Measured on the prototype

| | |
|---|---|
| Video, Pi to laptop | 13 fps |
| Network delay (5 GHz hotspot) | ~10 ms |
| Recognition per frame (YOLO + CLIP check) | ~24 ms |
| Panorama alignment error after stitching | 0.1° (was 3.7° with plain placement) |
| Automated tests | 72 passing |

**Limitation:** the network. On a 2.4 GHz hotspot the video lagged 1.5 to 2 s and pointing felt broken. A hospital would need its own link, or everything on one bedside device.

**Next test:** `training/pointing_test.py` sends the gimbal to every object on the map 3 times, with empty places as controls. Pass mark: 90% found, under 3 s, within 5°. Not run yet.

## Running it

**Pi** (Raspberry Pi 5 with the workshop gimbal, servos on `/dev/ttyUSB0`):

```bash
pip install -r pi/requirements.txt
python pi_server.py            # or: bash pi/install.sh --now  (systemd services + watchdog)
```

**Mac:**

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# set pi_host in config.yaml to the Pi's IP
EYEREACH_ALLOW_DOWNLOAD=1 .venv/bin/python personal.py --download   # CLIP weights, ~600 MB
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
.venv/bin/python server.py
```

Open `http://localhost:8420/setup` to scan the room, confirm what was found, teach personal items, add phrases and test the gestures. The patient screen is `http://localhost:8420`. To train your own model, use `http://localhost:8420/train`. `best.pt` in this repo is our trained model; the app falls back to `yolo11n.pt` without it.

Tests: `.venv/bin/python -m pytest tests/ -q`

## Files

| | |
|---|---|
| `server.py` | Mac backend: web UI, WebSocket, live loop, scans, requests |
| `recognition.py` | YOLO → per-class thresholds → tracking → CLIP check → personal items |
| `room.py` | Panorama stitching (SIFT, bundle adjustment, seams, multi-band blending) and the object map |
| `face_input.py` | Face gestures, baselines, quality gate |
| `detector.py`, `verify.py`, `personal.py`, `discovery.py` | YOLO, CLIP check, CLIP personal items, YOLOE suggestions |
| `pi_server.py`, `pi/` | Camera stream and smooth 50 Hz gimbal control on the Pi |
| `training/` | Capture, auto-label, review, train, evaluate |
| `web/` | Patient screen, caregiver setup, training page |

## Credits

Hardware: HKU AI Workshop YOLO Camera Tracker kit. Models: Ultralytics YOLO11 and YOLOE, OpenAI CLIP via open_clip, Google MediaPipe. Code was written with help from Claude (Anthropic).

Licensed under AGPL-3.0, the same licence as Ultralytics YOLO.
