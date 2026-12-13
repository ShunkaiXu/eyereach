# EyeReach

![EyeReach room map: a 360° panorama from the gimbal camera with the objects it found](docs/room_map.jpg)

A pan-tilt camera that points at objects for people with late-stage ALS.

The patient moves through the objects in their room with a small lip movement and selects one by raising their eyebrows. The camera turns to the object and holds on it, the request is spoken aloud and logged, and anyone who comes in can see which object is meant.

Built in one day at the HKU AI Workshop (YOLO Camera Tracker), Shanghai, December 2026, where it won first place.

**[Watch the demo on YouTube (1 min)](https://youtu.be/SHpLcrWE-9Y)**

[![EyeReach demo video: the gimbal camera beside the patient, laptop with the patient screen](docs/hardware.jpg)](https://youtu.be/SHpLcrWE-9Y)

## The problem

Between 80 and 95% of people with ALS cannot meet their daily communication needs by speech at some point in the disease ([review, PMC6072854](https://pmc.ncbi.nlm.nih.gov/articles/PMC6072854)). In the late stage they also lose the use of their hands and head, and eye-tracking can be limited by fatigue ([Frontiers in Human Neuroscience, 2020](https://doi.org/10.3389/fnhum.2020.595890)). The person still knows what they want, but cannot say which object or point to it.

Voice assistants need speech, eye-gaze boards need reliable eye control, and partner-assisted scanning needs a caregiver in the room. None of them indicates the physical object.

## How it works

| | |
|---|---|
| ![Home screen with Glasses selected; the camera view shows the glasses](docs/screen_home.jpg) | ![Request sent; the camera has turned to the glasses and boxes them](docs/screen_request.jpg) |
| **Browse.** Lips left or right moves between the objects the camera has found. The camera turns to each one. | **Select.** Eyebrows up, held for 0.6 s, selects an action. The request is spoken and the camera holds on the object. |
| ![Help me drink: the camera points at the water bottle](docs/screen_drink.jpg) | ![Bring it to me: a personal item taught from photos](docs/screen_personal.jpg) |
| **Everyday objects** are found by our fine-tuned YOLO model. | **Personal items**, such as a specific doll, are taught by the caregiver from 3 to 5 photos and matched with CLIP. |

![Gesture input: lips shifted to one side (left), eyebrows raised (right)](docs/gestures.jpg)

The face is tracked with MediaPipe Face Landmarker through the laptop camera. The lip position is measured against the nose midline and normalised by face width, so a shift of 1.8% of face width is enough. Each patient's resting face is learned first, and input pauses when the image is too dark or the face is turned away. Closing both eyes for 3 s calls for help.

### System

```
Raspberry Pi 5                                  Laptop (all AI runs locally)
  USB camera, 2x Feetech STS3215 servos
  pi_server.py                                  server.py
    MJPEG stream          :8080  ──────────►      recognition: YOLO, CLIP check, personal items
    gimbal commands (WS)  :8765  ◄──────────      room map and pointing
                                                  face input (MediaPipe)
                                                  web UI :8420  patient screen, caregiver setup, training
```

1. **Room map.** The gimbal takes 36 photos (3 tilt rows by 12 pan steps) and stitches a 360° panorama. Each panorama pixel corresponds to a pan and tilt angle, so every object found has a stored direction.

   The map at the top of this page is one such scan (median alignment error 0.13°). On this panorama our YOLO model detects the glasses, water bottle and headphones; the tissues and the doll, a CLIP personal item, are marked by hand for illustration.

2. **Recognition.** Our YOLO model detects objects at about 10 frames per second. CLIP checks each detection against the object name and common look-alikes, and drops confident mistakes. Personal items are matched by CLIP image embeddings.
3. **Pointing.** The gimbal turns to the stored direction, then a proportional centring loop, as in the workshop tracker, keeps the object in the middle of the view.

Full details: [docs/architecture.md](docs/architecture.md).

## Our model

Generic detectors are trained on eye-level photos and have no class for glasses, tissues or headphones. Our camera sits low beside a bed and looks across a table, so we fine-tuned YOLO11n on photos taken through the gimbal camera itself.

![Training photos with labels: glasses, tissues, water bottle, headphones](docs/training_labels.jpg)

- **Data.** 192 photos: about 34 each of water bottle, phone, glasses, tissues and headphones, plus 21 with none of them. Draft boxes came from YOLO11x and the open-vocabulary YOLOE model, and labels were checked by hand in `training/review.py`.
- **Training.** 40 epochs at 640 px on the laptop GPU, about 8 minutes.

| Test | Generic YOLO11n | Ours |
|---|---|---|
| Objects found, 37 objects in held-out photos | 0% | 97% |
| Validation mAP50 | | 0.975 |
| Photos with a false alarm, 21 empty areas in a new room scan | | 13 before, 0 after |

The held-out photos come from the same session as the training photos, so 97% is an optimistic figure. A fresh scan of the room exposed the real weakness: the first model reported glasses on faces and walls. Adding 21 photos of empty areas as hard negatives and retraining removed those false alarms.

## Measurements

| | |
|---|---|
| Video from the Pi | 13 fps |
| Network round trip on a 5 GHz link | about 10 ms |
| Recognition per frame, YOLO and CLIP check | about 24 ms |
| Panorama alignment error, median over five scans | 0.10 to 0.13° |

**Limitation.** On a 2.4 GHz link the video lagged by 1.5 to 2 s and pointing became unusable. A hospital deployment needs a dedicated link, or all processing on one bedside device.

**Next test.** `training/pointing_test.py` sends the gimbal to every object on the map three times, with empty positions as controls. Pass criteria: at least 90% of objects found, in under 3 s, within 5° of centre.

## Getting started

**Raspberry Pi** (workshop gimbal, servos on `/dev/ttyUSB0`):

```bash
pip install -r pi/requirements.txt
python pi_server.py              # or install as a service: bash pi/install.sh --now
```

**Laptop** (tested on an Apple silicon Mac):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python personal.py --download        # CLIP ViT-B/32 weights, about 600 MB
curl -L -o face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
# set pi_host in config.yaml to the Pi's address
.venv/bin/python server.py
```

| URL | |
|---|---|
| `localhost:8420/setup` | Caregiver setup: scan the room, confirm objects, teach personal items, add phrases, test gestures |
| `localhost:8420` | Patient screen |
| `localhost:8420/train` | Capture photos, label, review and train a new model |

`best.pt` is our trained model. Without it the app falls back to the pretrained `yolo11n.pt`.

Run the tests with `.venv/bin/python -m pytest tests/ -q`.

## Repository

| Path | Contents |
|---|---|
| `server.py` | Laptop backend: web UI, WebSocket, live recognition loop, scans, requests |
| `recognition.py` | Detection pipeline: thresholds, tracking, CLIP check, personal items |
| `room.py` | Panorama stitching and the object map |
| `face_input.py` | Face gestures, baselines, image quality checks |
| `detector.py`, `verify.py`, `personal.py`, `discovery.py` | YOLO, CLIP verification, CLIP personal items, YOLOE suggestions |
| `pi_server.py`, `pi/` | Camera stream and gimbal control on the Pi |
| `training/` | Capture, auto-label, review, train, evaluate |
| `web/` | Patient screen, caregiver setup, training page |
| `docs/` | Architecture and images |

## Credits

Team: [Zigao Wang](https://github.com/ZigaoWang) and [Shunkai Xu](https://github.com/ShunkaiXu).

Hardware: HKU AI Workshop YOLO Camera Tracker kit. Models: Ultralytics YOLO11 and YOLOE, OpenAI CLIP through open_clip, Google MediaPipe Face Landmarker. Parts of the code were written with Claude (Anthropic).

Licensed under [AGPL-3.0](LICENSE), matching Ultralytics YOLO.
