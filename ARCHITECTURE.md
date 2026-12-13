# EyeReach: full architecture (handoff)

**What it is:** EyeReach lets a person who can't speak or move their hands (late-stage ALS) ask for things in their room with small face gestures. A pan/tilt camera beside their head knows where everything in the room is. When they choose something, the Mac says the request out loud, logs a nurse alert, and the camera **stays pointed at the object** so whoever walks in can see what they mean.

**Context:** HKU AI workshop pitch (Shanghai, Sun 13 Dec 2026). Deck plus optional demo video are due **17:30**. Hardware: the workshop's YOLO Tracker kit, which is a Raspberry Pi 5 with a USB camera on a 2-servo gimbal (Feetech STS3215, ID 1 = pan, ID 2 = tilt, via an ESP32 board), plus a MacBook (M5 Pro, 64 GB). There is no other hardware.

**Project folder:** this repository on the Mac, and `~/gimbal/` on the Pi.

---

## 1. The big picture

```
 PATIENT (late ALS)                         ROOM
 face gestures only                          gimbal camera beside the patient's head
        │                                          │
        ▼                                          ▼
 ┌──────────────────────────── MAC (does all the thinking) ─────────────────────────────┐
 │ face_input.py  webcam → MediaPipe Face Landmarker → gesture events (prev/next/choose/  │
 │                help), each measured against this patient's own resting face          │
 │ server.py      aiohttp backend: state, commands, speech (`say`), alerts, logging      │
 │   ├ pilink.py     WebSocket to the Pi (commands) + MJPEG relay (video)                │
 │   ├ detector.py   ① YOLO (best.pt, else yolo11n.pt) on the Mac GPU (MPS), ~20 ms      │
 │   ├ verify.py     ② CLIP double-checks every YOLO box (drops look-alikes)             │
 │   ├ personal.py   ③ CLIP finds the patient's own items anywhere in the picture        │
 │   ├ discovery.py  ④ YOLOE open-vocabulary suggestions (setup scan only)               │
 │   └ room.py       360° room picture (stitched from the sweep) + object map            │
 │ web/           the screens (HTML/CSS/JS, served by server.py, shown in Chrome)        │
 │   ├ /          patient screen   (gestures only; no mouse, no touch, no gaze)          │
 │   ├ /setup     caregiver setup  (mouse/touch: scan, name things, personal items)      │
 │   └ /gestures  gesture test page (find which gestures this patient can do)            │
 └───────────────▲──────────────────────────────────────────┬────────────────────────────┘
                 │ MJPEG video :8080                         │ JSON over WebSocket :8765
 ┌───────────────┴──────────── RASPBERRY PI 5 (`pi_server.py`) ──────────────────────────┐
 │ Only streams video and moves the gimbal. Recognition no longer runs here.             │
 │ • 50 Hz motion controller (speed/accel-limited easing), workshop servo code reused    │
 │   (scservo_sdk PortHandler + sms_sts.WritePosEx, /dev/ttyUSB0 @115200, centre 2048)   │
 │ • room sweep: 3 rows (tilt −20/0/+20) × ~12 pan stops over ±175°, returns each photo  │
 │ • MJPEG: each frame encoded once and shared; small send buffer = no lag build-up      │
 └───────────────────────────────────────────────────────────────────────────────────────┘
```

**Network:** the Mac and Pi share an iPhone hotspot. It must be on **5 GHz** (iPhone "Maximize Compatibility" **off**); on 2.4 GHz the video lagged 1–2 s. The Pi is at `172.20.10.3` (several workshop Pis share the hostname `ENGG1101.local`, so the config uses the IP). Mac → Pi ping is about 10 ms, and the video reaches the screens at about 13 fps.

---

## 2. What the patient does (input)

Everything is per patient in `patient.yaml`. These were chosen from **measured** readings on our demo user. The `/gestures` page shows live bars for every gesture.

| Gesture | Meaning | How it's detected |
|---|---|---|
| **Lips pushed to your left** | move highlight left | Lip position vs face midline from face-mesh points (not a blendshape). Measured ±0.03–0.05 of face width; threshold 0.018, held 0.2 s |
| **Lips pushed to your right** | move highlight right | same |
| **Eyebrows up, held 0.6 s** | choose | `browInnerUp` blendshape vs this person's resting level; threshold 0.4 |
| **Both eyes closed 3 s** | HELP alarm from any screen | `eyeBlink` L+R |

**Design rules:**
- **Nothing happens on a glance.** Every action needs a deliberate, held gesture.
- **Resting face learned automatically:** a rolling baseline with a 2 s warm-up, so a "puckered" resting mouth doesn't fire.
- **Lips and eyebrows are independent switches.** A move re-arms as soon as the lips are back in the middle; confirm re-arms when the eyebrows relax.

**Other input modes** (set `input:` in `patient.yaml`):
- `one` (a single gesture: quick = next, held = choose, or an auto-moving highlight)
- `winks`
- `mouth`
- `pucker_blink`

Eye gaze was tried and **rejected** as unreliable. Head control was also rejected, because the user is late-stage ALS.

**Screen feedback:**
- The Mac **says each highlighted item out loud**, so the patient doesn't need to read the screen.
- The gimbal turns to the highlighted object.
- A *tink* sound plays when a choice is accepted.

---

## 3. Screens

### Patient screen `/` (`web/patient.*`)
- **Header:** "What would you like?", three gesture cards with live meters, and a small self-view.
- **Big room camera:** live YOLO/CLIP boxes, plus a caption with the highlighted item and "Seen now".
- **Tiles:**
  - every object in the room map, sorted left→right, each with a picture cut from the room picture and its direction in words;
  - *Say something* (the patient's phrases, spoken by the Mac);
  - *Call nurse*.
- **Choose an object** → its actions (from `actions.yaml`, e.g. cup → "I'm thirsty", "Bring it to me").
- **Choose an action:**
  - the Mac says it for the patient ("Could you bring me the cup, please?");
  - it's logged as a nurse alert;
  - a "Request sent" card appears;
  - the camera **locks on the object** and re-centres it using live YOLO/CLIP;
  - if the object disappears for 5 s (someone picked it up), the screen shows "Done".
- **Emergency:** a full red screen and a repeating alarm. The caregiver presses **A** to stop it.
- **Test keys** (caregiver only): ←/→ move, Enter choose, H emergency, A acknowledge.

### Caregiver setup `/setup` (`web/setup.*`)
- **Live camera with the "How EyeReach sees" bar:** ① YOLO (model, boxes, ms) → ② CLIP check (confirmed / rejected and why) → ③ CLIP personal items (found, match %).
- **Box colours:** green = YOLO (✓ = CLIP-confirmed); blue = personal item with %.
- **Room picture** (360°): click to turn the camera there. *Name something* → click the window or door → name it (fixed layer).
- **Tabs:**
  - **Room:** scan the room; discovery suggestions (✓/✕); fixed and moving lists.
  - **Personal items:** name + what it is + 3 photos (from the room camera or upload).
  - **Phrases:** the patient's own sentences.

### Gesture test `/gestures`
Live bars and the peak for each gesture. It suggests the `patient.yaml` line.

---

## 4. Recognition: which model does what (the AI part)

| # | Model | Where / when | Job | Result |
|---|---|---|---|---|
| ① | **YOLO**: our `best.pt` (trained in ModelScope on bedside-camera photos; classes `water_bottle, cup, food, phone, glasses, tissues`), falling back to pretrained `yolo11n.pt` (COCO) until it's in the folder | Mac GPU, every live frame (~10/s, ~20 ms) and every scan photo | Finds objects with boxes | Green boxes; the room map's **moving** layer |
| ② | **CLIP ViT-B/32** (open_clip, OpenAI weights, local) | After every YOLO box | Zero-shot second opinion with synonyms and look-alikes. A box is dropped only if CLIP is ≥50% sure it's a look-alike **and** gives the claimed name <20% | Fixes YOLO mistakes, e.g. a screwdriver it called "TV remote" |
| ③ | **CLIP** (same model) | About once a second, over ~100 square and wide patches of the frame | Finds **personal items** taught with 3 photos ("Grandpa's mug", "Doll") with **no YOLO class needed**. Found when the best patch is ≥0.80 similar **and** ≥0.08 above the frame's median (measured: doll 0.87 vs background 0.73) | Blue boxes, named in the map, tiles and speech |
| ④ | **YOLOE-26s** (open vocabulary, text prompts with MobileCLIP2) | Setup sweep only | Suggests **fixed** things YOLO doesn't know (window, door, TV, lamp, curtain…), conf ≥0.35 | Amber "window?" pins for the caregiver to confirm |
| – | **MediaPipe Face Landmarker** | Mac webcam, ~30 fps | Face mesh + 52 blendshapes for the gestures | Patient input |
| – | Local VLM (Gemma via LM Studio) | **Off** | It was tried for unknown objects but hallucinated ("glass of water" on blank paper). Now honest: "I can't recognise anything there" | (none) |

**Why YOLO and not only a VLM:**
- It's fast (real-time).
- It gives exact boxes for pointing, centring and lock-on.
- It's local and private.
- It doesn't hallucinate.
- The rubric grades our own trained dataset.

**Why CLIP on top:** it fixes YOLO's mistakes, and it learns **this patient's own objects from 3 photos** without retraining.

**Personal-item threshold:** 0.88 for same-object matching (test: 100% correct accepts, 0% false accepts); live search uses the relative rule above.

**Gotcha found today:** the first CLIP download was corrupted after several resumed downloads, so it gave random outputs. Fixed by re-downloading and checking the SHA-256 against Hugging Face (`e6d1bd77…`). `personal.py` now loads weights explicitly with `strict=True`, because open_clip 4.3 silently ignores a file path passed as `pretrained`.

---

## 5. The room (`room.py`)

**One flat 360° picture, no 3D.**
- Every pixel is a direction: `x = (pan + 180) × 10 px/deg`, `y = (32 − tilt) × 10`, giving 3600 × 640 px.
- The gimbal sits beside the patient's head, so the picture matches their view: left is their left.

**Stitching:**
- Exact pinhole projection for every pixel (rotation-only camera, measured HFOV 49°).
- The **level row is placed first**; every other photo is nudged into line by phase correlation against what's already placed, and a nudge is kept **only if the overlap matches better afterwards**.
- Centre-weighted soft seams; brightness-only exposure matching (gentle, no colour tint, no overflow); cropped to the fully covered band.
- `python room.py restitch scans/<folder>` rebuilds the picture offline. Every scan's raw photos are kept in `scans/<timestamp>/` and are also useful as training data.

**Object map** (`room.json`):
- `fixed`: named once by a caregiver (window, door, TV…), never rescanned.
- `moving`: YOLO/CLIP results, updated **live** as the camera sees things, whether moved or new.
- `phrases`: the patient's own phrases.
- `spots`: usual places such as the bedside table and tray. Planned: re-check these first, and do a full scan only if something is lost.

---

## 6. Messages

**Browser ↔ Mac** (`/ws`, JSON):
- Browser → Mac `cmd`:
  - `scan`, `look {pan,tilt}`, `center`
  - `request {item,cls,action,say,priority,seconds,gestures}`, `speak {text}`
  - `emergency`, `ack`
  - `fixed_add {name,pan,tilt}`, `fixed_remove`
  - `suggest_accept`, `suggest_dismiss`
  - `phrase_add`, `phrase_remove`
  - `personal_add {name,base_cls,photos[]}`, `personal_remove`
- Mac → browser `t`:
  - `status` (Pi, live, pose, scan progress, fov)
  - `room` (map + image version)
  - `room_image`
  - `live` (boxes + pipeline stats)
  - `face` (gesture levels)
  - `gesture` (prev/next/choose/emergency)
  - `taken`, `emergency`, `toast`, `patient` (input settings)
- HTTP:
  - `/room.jpg` (the room picture)
  - `/live.mjpg` (room camera, relayed)
  - `/face.mjpg` (self-view)
  - `/crop.jpg?pan&tilt&w&h` (tile pictures)
  - `/capture.jpg?cls` (personal-item photo)

**Mac ↔ Pi** (`ws://172.20.10.3:8765`, JSON):
- `point {pan_deg,tilt_deg,ack}`, `velocity {pan_dps,tilt_dps}`, `center`
- `scan {frames:true,tilts}` → many `scan_progress {pan,tilt,jpeg_b64,frame_w,frame_h,hfov}`, then `scan_result`
- `get_frame`
- Video: `http://172.20.10.3:8080/stream`.

---

## 7. Logs (for the "next test" slide)
- `requests.csv`: timestamp, item, action, priority, seconds from first gesture to request, number of gestures, input mode.
- `alerts.log`: every nurse alert and emergency.
- `training/evaluate.py`: `yolo11n.pt` vs `best.pt` on labelled test photos. It prints found / missed / false alarms per class and writes `training/eval/chart.png` + `results.csv`.

---

## 8. Files

| File | Role |
|---|---|
| `server.py` | Mac backend (aiohttp, port 8420): ties everything together |
| `face_input.py` | Webcam gestures: `LipSwitches`, `MouthShift`, `Baseline`, `EyesClosed`, plus older modes |
| `detector.py` | YOLO on the Mac (`best.pt` → fallback `yolo11n.pt`) |
| `verify.py` | CLIP double-check |
| `personal.py` | CLIP personal items (store in `personal/`, models in `models/`) |
| `discovery.py` | YOLOE open-vocabulary suggestions |
| `room.py` | Room picture stitching, alignment, object map |
| `pilink.py` | Pi WebSocket client + MJPEG relay |
| `pi_server.py` | Runs on the Pi: gimbal controller, sweep, MJPEG (`~/gimbal/run_server.sh` restarts it) |
| `calibrate_stitch.py` | Measures FOV/tilt from a saved scan (diagnostic) |
| `config.yaml` | All settings (Pi IP, detector, CLIP thresholds, scan rows, room geometry, stream) |
| `patient.yaml` | Per-patient input (lips + eyebrows, thresholds) |
| `actions.yaml` | Actions per object, default phrases, nurse call |
| `web/` | `patient.*`, `setup.*`, `gestures.html`, `common.js`, `ui.css` |
| `training/` | `capture.py`, `autolabel.py`, `prepare.py`, `train.py`, `fresh_test.py`, `evaluate.py`, `deploy.sh`, `README.md` |
| `mac_app.py`, `pan_test.py`, `test_*.py` | Older OpenCV prototypes and tests (not used by the current app) |

---

## 9. How to run
```
# Pi (already set up; restart if needed)
ssh engg1101@172.20.10.3 '~/gimbal/run_server.sh'

# Mac
cd ~/Documents/GitHub/eyereach
.venv/bin/python server.py --open setup      # or --open patient
#   setup:    http://localhost:8420/setup
#   patient:  http://localhost:8420/
#   gestures: http://localhost:8420/gestures
```
**To use our trained model:** put `best.pt` in the project folder and restart `server.py`. To compare models: `.venv/bin/python training/evaluate.py <labelled test folder>`.

---

## 10. Status (13 Dec, ~15:15) and what's left

**Working on real hardware:**
- Smooth gimbal (50 Hz easing).
- 360° scan + aligned room picture.
- Live YOLO + CLIP double-check + CLIP personal items (doll found at 87%).
- Patient screen with lips + eyebrows.
- Spoken requests, nurse alerts, lock-on.
- Caregiver setup: name things, personal items, phrases.
- Discovery suggestions.
- Latency fixed (5 GHz, shared encoding).

**Left:**
1. Drop in our trained `best.pt`; run `evaluate.py` for the comparison chart; run the fresh-photo test.
2. Rescan the room once (old entries from before CLIP worked, such as "TV remote" for the screwdriver, are still in `room.json`).
3. Record the demo video (about 40 s): lips move → the gimbal turns and names it → eyebrows choose the object → "Help me drink" → the camera holds on the bottle → someone picks it up → "Done".
4. Deck (PPTX + PDF) with the required AI-use declaration slide: Claude (code), CLIP / YOLO / YOLOE / MediaPipe (models).

**Known limits to state honestly:**
- **Webcam face tracking:** lighting and pose matter (the face was lost in ~40% of frames in one test).
- **Close objects:** they show parallax seams in the room picture (the lens sits in front of the rotation axes).
- **Small displays:** personal-item boxes are coarse (patch-based).
- **Network:** a 2.4 GHz hotspot makes the video unusable.
