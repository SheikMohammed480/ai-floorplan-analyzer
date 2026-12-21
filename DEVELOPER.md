# Developer Guide — AI Floorplan Analyzer

This guide explains the **complete flow** of the project: from annotating floorplans, to training the
models, to what happens inside the API when you upload an image, to where the results are stored.

**Contents:** 1 Big picture · 2 Structure · 3 Classes · 4 Offline flow · 5 Online flow (`/analyze`) · 6 API · 7 Tests ·
8 Troubleshooting · **9 Problem & elevator pitch · 10 Why each technique/tool was chosen · 11 Core concepts explained ·
12 Results & honest limitations · 13 Interview Q&A · 14 Glossary**

> New to the project? Read **9 → 1 → 5 → 10 → 11 → 12 → 13** and you can explain the whole thing.

---

## 1. Big picture

```
 ┌────────────┐   ┌──────────────────┐   ┌───────────────┐   ┌──────────────────┐
 │ 1 Annotate │ → │ 2 Build dataset  │ → │ 3 Train YOLO  │ → │ 4 Trained weights│
 │ Label Studio│   │ YOLO txt labels  │   │ detect + seg  │   │ models/*.pt      │
 └────────────┘   └──────────────────┘   └───────────────┘   └────────┬─────────┘
                                                                       │
 ┌──────────────┐   ┌────────────────┐   ┌───────────────┐   ┌────────▼─────────┐
 │ 8 Web UI / API│ ← │ 7 SQLite/PG    │ ← │ 6 Geometry    │ ← │ 5 Inference      │
 │ JSON + PNG    │   │ analyses table │   │ rooms, graph  │   │ boxes + wall mask│
 └──────────────┘   └────────────────┘   └───────────────┘   └──────────────────┘
```

Stages 1–4 happen **offline** (once, or whenever you add data). Stages 5–8 happen **on every upload**.

---

## 2. Project structure

```
AI_Floorplan_Analyzer/
├── app/
│   ├── main.py                 # FastAPI app: endpoints, upload limits, wiring of the pipeline
│   ├── db.py                   # SQLite (default) or PostgreSQL (DATABASE_URL) storage
│   └── pipeline/
│       ├── detector.py         # YOLOv8-seg / YOLOv8 inference -> detections + binary wall mask
│       ├── geometry.py         # OpenCV: wall mask -> rooms, dimensions, areas, connectivity graph
│       ├── visualizer.py       # Draws the annotated overlay PNG
│       └── schema.py           # Pydantic response models (the structured architectural JSON)
├── scripts/
│   ├── common.py               # Shared constants: CLASSES, IMGSZ, data.yaml writer
│   ├── prepare_dataset.py      # Source images + Label Studio/LabelMe JSON -> YOLO detect & segment datasets
│   ├── resplit_dataset.py      # Re-splits dataset/ into a clean train/val (no overlap)
│   ├── train_yolo.py           # Trains detect + segment models, validates, merges metrics
│   ├── evaluate_accuracy.py    # Validates weights against the val set (mAP, precision, recall)
│   ├── label_studio_setup.py   # Starts Label Studio and imports project + tasks
│   └── generate_sample_floorplans.py  # Synthetic sample floorplans for quick demos
├── tests/                      # test_geometry.py, test_api.py (pytest)
├── dataset/{detect,segment}/   # images/{train,val}, labels/{train,val}, data.yaml
├── models/                     # floorplan_detect.pt, floorplan_seg.pt, training_metrics.json
├── label_studio_project/       # label_config.xml + pre-annotated tasks
├── runs/                       # Ultralytics training curves, confusion matrices, checkpoints
├── outputs/                    # Annotated PNGs produced by /analyze
├── static/index.html           # Web Studio UI
└── floorplan_analyzer.db       # SQLite analysis history (created automatically)
```

Setup:

```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
```
(The commands below use `python`; use your own interpreter path if you work in a different environment.)

---

## 3. The 12 classes

`Wall, Door, Window, Sink, Western_T, Bathtub, Stove, Table, Sofa, Bed, Steps, Balcony`

Defined once in `scripts/common.py` (`CLASSES`) and written into every `data.yaml` and the Label Studio
config. Class ids are the list index (Wall = 0 … Balcony = 11). **Never reorder this list** after training,
or old weights will be mislabelled.

---

## 4. Offline flow

### Step 1 — Annotate (Label Studio)

```powershell
$env:LABEL_STUDIO_EXE = "C:\path\to\label-studio.exe"   # only if it is not on PATH
python scripts\label_studio_setup.py --start --port 8080       # launches Label Studio
python scripts\label_studio_setup.py --token YOUR_API_TOKEN    # creates project + imports tasks
```
`label_studio_project/label_config.xml` defines both `RectangleLabels` (boxes → detection) and
`PolygonLabels` (polygons → segmentation) for all 12 classes. Annotate, then export the JSON per image.

### Step 2 — Build the YOLO datasets

```powershell
# From the original source folders (images + one JSON per image):
python scripts\prepare_dataset.py --img-dir "<images folder>" --lbl-dir "<json folder>"
# or set FLOORPLAN_IMG_DIR / FLOORPLAN_LBL_DIR; --max-images N limits the sample (0 = all)

# If the source folders are no longer around, just re-split what is already in dataset/:
python scripts\resplit_dataset.py --val-ratio 0.15
```
What it does:
- Matches each image to its JSON by file stem; reads every shape (`label`, `points`).
- For every shape it writes **a box** (`class cx cy w h`, normalised) into `dataset/detect/labels/...`
  and **a polygon** (`class x1 y1 x2 y2 …`, normalised) into `dataset/segment/labels/...`.
- Does a seeded 85/15 split. **Every image goes into exactly one split** — `prepare_dataset.py` wipes
  the old `dataset/` first, and `resplit_dataset.py` de-duplicates by file stem, so validation scores are
  not inflated by train/val overlap.
- Regenerates both `data.yaml` files with the absolute path of the current checkout.

### Step 3 — Train

```powershell
python scripts\train_yolo.py --task both --epochs 50          # detect + segment
python scripts\train_yolo.py --task segment --epochs 80 --model-size s   # one task, bigger model
```
- Fine-tunes `yolov8{n,s,m}.pt` (detect) and `yolov8{n,s,m}-seg.pt` (segment) at `IMGSZ = 512`.
- Early stopping (`--patience`, default 15). Curves and checkpoints land in `runs/<task>/floorplan/`.
- Copies the best checkpoint to `models/floorplan_detect.pt` / `models/floorplan_seg.pt`.
- Validates and **merges** the result into `models/training_metrics.json` under its own key
  (`detect` / `segment`), so training one task never erases the other's metrics.

### Step 4 — Evaluate

```powershell
python scripts\evaluate_accuracy.py --task segment
```
Reports mAP@50, mAP@50-95, precision, recall and per-class AP50 on the validation set (also exposed as
`POST /validate`). Use the same `IMGSZ` as training; `scripts/common.py` is the single source of truth.

> **Reading the metrics:** the Wall/Door/Window classes are the ones the geometry stage depends on. Rare
> classes (Steps, Balcony, Table, Sofa) need more annotated examples before they become reliable —
> add data, re-run steps 2–4.

---

## 5. Online flow — what happens on `POST /analyze`

Start the server:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` (Web Studio) or `http://127.0.0.1:8000/docs` (Swagger).

Request: multipart form with `file` (image, max 15 MB), optional `pixels_per_meter` (scale) and
`confidence` (0–1, default 0.25).

**5.1 Decode** (`app/main.py`) — bytes → OpenCV BGR image. Invalid image → HTTP 400, too large → 413,
missing weights → 503.

**5.2 Inference** (`app/pipeline/detector.py`) — `FloorplanDetector.predict()` runs the
segmentation model (falls back to the detection model) at `IMGSZ`. For each detection it returns
`id`, `label`, `confidence`, `bbox`, and the mask `polygon` (seg model). All polygons labelled `Wall` are
filled into a single binary **wall mask** (`H×W uint8`).

**5.3 Geometry** (`app/pipeline/geometry.py`) — `analyze_geometry()`:
1. **Wall mask.** Uses the YOLO wall mask. If it covers < 0.5 % of the image (model found almost no
   walls) it falls back to a classic OpenCV threshold + morphology wall extraction.
2. **Seal gaps.** Morphological close (15×15) then dilate (9×9) so small gaps in walls disappear.
3. **Barriers.** Door and window boxes are painted solid so rooms on either side of an opening become
   separate regions.
4. **Free space → rooms.** Invert, then `cv2.connectedComponentsWithStats`. Each component is a
   candidate room.
5. **Filter.** Drop components that are too small (< 0.5 % of the image or 400 px) or too big (> 75 %),
   and drop the **exterior**: any region touching more than 10 % of the image border.
6. **Restore size.** The seal dilation shrinks every room; each room is grown back by the same amount
   (never into walls/openings) so areas/dimensions are not under-reported.
7. **Polygon + metrics.** Contour → `approxPolyDP` polygon, bbox width/height, area in px². With
   `pixels_per_meter` it also gives metres (`area_m2`, `width_m`, `height_m`) and `area_ft2`.
8. **Fixtures & names.** Fixtures whose centre falls in a room are listed in `fixtures_inside`, and the
   room is named from them (Bed → Bedroom, Stove → Kitchen, Western_T/Bathtub → Bathroom,
   Balcony, Sofa → Living Room, Sink → Wash Area, Table → Dining / Study, otherwise `Room N`).
9. **Connectivity graph.** Each Door/Window box is padded by 14 px; if the padded patch touches two or
   more rooms, an edge `{room_a, room_b, via_opening_id, opening_type}` is created.

**5.4 Visualise** (`app/pipeline/visualizer.py`) — draws translucent room fills, boxes, labels and
connection lines onto the image → `outputs/<analysis_id>_annotated.png`.

**5.5 Assemble JSON** (`app/main.py`, schema in `app/pipeline/schema.py`) — splits detections into
`walls`, `doors`, `windows`, `fixtures`, adds `rooms`, `connections`, a `summary` (counts), the `scale`,
and `annotated_image_url`.

**5.6 Persist** (`app/db.py`) — the full JSON is stored in `floorplan_analyses` (SQLite file
`floorplan_analyzer.db`, or PostgreSQL if `DATABASE_URL` is set) together with counts and a UTC timestamp.

**5.7 Respond** — the JSON is returned; the UI shows the overlay image, the room table and the raw JSON.

### Example response (shortened)

```json
{
  "analysis_id": "a1b2c3d4e5f6",
  "summary": {"walls_count": 14, "doors_count": 5, "windows_count": 4,
              "fixtures_count": 7, "rooms_count": 5, "connections_count": 6},
  "rooms": [{"room_id": "room_1", "name": "Bedroom 1", "area_m2": 12.4,
             "width_m": 3.6, "height_m": 3.4, "fixtures_inside": ["Bed"], "polygon": [[..]]}],
  "connections": [{"room_a": "room_1", "room_b": "room_2",
                   "via_opening_id": "door_3", "opening_type": "Door"}],
  "annotated_image_url": "/outputs/a1b2c3d4e5f6_annotated.png"
}
```

---

## 6. API endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | API status and whether trained weights exist |
| `GET` | `/metrics` | Contents of `models/training_metrics.json` |
| `POST` | `/analyze` | Image (+ `pixels_per_meter`, `confidence`) → structured JSON + annotated PNG |
| `GET` | `/analyses` | Recent analyses (`?limit=20`) |
| `GET` | `/analyses/{id}` | Full stored JSON of one analysis |
| `POST` | `/validate?task=detect\|segment` | Runs ground-truth validation on demand |

### PostgreSQL instead of SQLite

```powershell
$env:DATABASE_URL = "postgresql://user:password@localhost:5432/floorplan_db"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
The table is created automatically on startup.

---

## 7. Tests

```powershell
python -m pytest -q tests
```
- `test_geometry.py` — synthetic two-room plan: checks room count, areas, door connection, and that the
  exterior is not reported as a room.
- `test_api.py` — `/health`, invalid image → 400, and a full `/analyze` on a sample floorplan.

---

## 8. Troubleshooting & known limits

| Symptom | Cause / fix |
| :--- | :--- |
| `/analyze` returns 503 | No weights in `models/` — run `scripts/train_yolo.py` |
| Few or no rooms found | Walls not detected well; lower `confidence`, add more annotated data, retrain |
| Rooms merged / split wrongly | Missed doors/windows or gaps larger than the seal kernel (see `geometry.py`) |
| Table / Sofa / Steps / Balcony rarely detected | Too few annotated examples — annotate more, retrain |
| Metrics look too good | Check there is no train/val overlap: re-run `resplit_dataset.py` |
| `data.yaml` path errors after moving the folder | Re-run any dataset script or `train_yolo.py` — it rewrites `data.yaml` |

Accuracy is bounded by annotation quantity/quality and the small default model (`yolov8n`); use
`--model-size s` or `m` and more epochs when hardware allows.

---

## 9. The problem and the 30-second pitch

**Problem.** Architects, real-estate and interior-design teams have floorplans as *pictures* (PNG/JPG/scans).
A picture can't be searched, measured or fed into software. Someone has to read it by eye: how many rooms,
how big, where the doors are, which rooms connect.

**Solution.** This app takes a floorplan image and returns **structured JSON** — walls, doors, windows,
fixtures (bed, sink, stove…), every room with its polygon, size and area, and a graph of which rooms are
connected through which door or window — plus an annotated picture. It combines two ideas:

1. **Deep learning (YOLOv8)** *recognises* things in the image (what is a wall, door, bed…).
2. **Classical computer vision (OpenCV geometry)** *reasons about space* (which closed regions are rooms,
   how big they are, what connects to what).

**Pitch you can say out loud:**
> "I built an end-to-end computer-vision system that turns floorplan images into structured architectural
> data. I annotated floorplans in Label Studio, trained YOLOv8 detection and instance-segmentation models
> on 12 architectural classes, then used OpenCV connected-components on the predicted wall mask to find
> rooms, compute their areas, and build a room-connectivity graph through doors and windows. It is served
> through a FastAPI service with a web UI and stores every result in SQLite or PostgreSQL."

---

## 10. Why each technique and tool was chosen

| Choice | What it does here | Why this and not something else |
| :--- | :--- | :--- |
| **Label Studio** | Annotation tool for boxes + polygons | Free, runs locally, supports both box and polygon labelling and exports JSON; no data leaves the machine |
| **YOLOv8 (Ultralytics)** | Detects objects in one pass | Fast, accurate, simple training API, pre-trained weights, runs on a CPU for small models. Two-stage detectors (Faster R-CNN) are slower and heavier for the same job |
| **Detection *and* Segmentation models** | Boxes for objects; pixel masks for walls | Boxes are enough for a bed or a door, but a wall is long, thin and often diagonal/L-shaped — a box would cover half the room. A polygon mask follows the wall exactly, so I can rebuild a clean wall mask and find enclosed rooms |
| **Transfer learning** (`yolov8n.pt`, `yolov8n-seg.pt`) | Start from COCO-pretrained weights, fine-tune on floorplans | Only ~440 annotated images. Training from scratch would need tens of thousands. Pre-trained layers already know edges/lines/shapes |
| **YOLOv8 *nano* size** | Smallest model | Trains and runs on CPU in minutes/hours. `--model-size s|m` is available when a GPU exists |
| **imgsz = 512** | Training/inference resolution | Floorplans have thin lines; too small (e.g. 320) erases them, too large is slow on CPU. One shared constant (`scripts/common.py`) is used for training, validation and inference so the model never sees a size it wasn't trained on |
| **OpenCV connected components** | Finds rooms | A room is simply "a region of free space enclosed by walls". Flood-filling the inverse of the wall mask finds those regions directly — no need to train a model to "detect rooms" (which would also need costly room annotations) |
| **Morphological close + dilate** | Seal small gaps in walls | Predicted masks have tiny holes; a hole would let two rooms leak into one. Closing fills holes; dilating thickens walls slightly |
| **Door/window boxes as barriers** | Separate rooms at openings | A doorway is a gap in a wall; without a barrier, connected rooms would merge into one component |
| **Grow rooms back after dilation** | Corrects area | The dilation shrinks every room by a few pixels per side; growing back (but not into walls) keeps areas honest |
| **`approxPolyDP`** | Simplifies room outline | Raw contours have hundreds of jittery points; a simplified polygon is smaller, cleaner and drawable |
| **`pixels_per_meter` input** | Real-world units | A picture has no inherent scale. The user supplies one known scale; area = px² ÷ scale² |
| **Pydantic schema** | Defines the JSON contract | Validates the output shape, auto-generates the API docs, and gives clients a stable format |
| **FastAPI** | REST service | Async, fast, automatic Swagger docs and request validation, easy file upload |
| **SQLite (default) / PostgreSQL** | Stores each analysis | SQLite needs zero setup for development and demos; PostgreSQL is selected with one env var (`DATABASE_URL`) for production/multi-user. Same code path, same table |
| **Plain HTML/JS UI (no framework, no CDN)** | Web Studio | Works offline, no build step, served directly by FastAPI |
| **Seeded, de-duplicated 85/15 split** | Train/validation division | Reproducible, and no image in both sets — otherwise the model is graded on pictures it has already seen and the scores lie |

---

## 11. Core concepts explained simply

**Object detection vs instance segmentation.** Detection answers *"what is where?"* with a rectangle.
Segmentation answers it with the exact outline (a mask) of each individual object.

**How YOLO works (short version).** The image goes through a convolutional network once. The network
outputs, for many locations, a class, a confidence score and a box (and in `-seg`, a mask). Overlapping
duplicates are removed by *non-maximum suppression*. "You Only Look Once" = a single forward pass, hence fast.

**Confidence threshold (default 0.25).** Detections below it are discarded. Lower → more objects found but
more false alarms; higher → stricter. The UI exposes this as a slider.

**Evaluation metrics.**
- **Precision** — of everything the model reported, how much was correct.
- **Recall** — of everything really there, how much the model found.
- **IoU** — overlap between predicted and true box/mask (intersection ÷ union).
- **AP / mAP@50** — area under the precision-recall curve counting a detection correct if IoU ≥ 0.5;
  averaged over classes = mAP@50. **mAP@50-95** averages over stricter IoU thresholds (0.5 to 0.95), so it is lower.
- **Per-class AP** — shows which classes are weak.

**Training vocabulary.** *Epoch* = one pass over the training set. *Validation set* = images held out to
measure real performance. *Overfitting* = memorising training images; *early stopping* (`patience`) halts
training when validation stops improving. *Augmentation* (Ultralytics default: mosaic, flips, colour jitter)
creates varied copies of images so a small dataset generalises better.

**Data leakage.** If the same image is in train and validation, the validation score is meaningless. An
earlier version of this project had 38 such images; the dataset was rebuilt with zero overlap
(`resplit_dataset.py`), and training was re-run.

**Annotation → YOLO format.** Each image has a `.txt` label file, one object per line.
Detect: `class cx cy w h`; Segment: `class x1 y1 x2 y2 …` — all coordinates normalised to 0–1 so they don't
depend on image size.

**Room finding, step by step (`geometry.py`).**
1. Fill all predicted `Wall` polygons → binary wall mask.
2. Close small holes, dilate to seal gaps.
3. Paint door/window boxes as walls so each room is closed.
4. Invert the mask → free space; label each separate free region (`connectedComponentsWithStats`).
5. Throw away regions that are tiny, huge, or that touch the image border (the outside world).
6. Each remaining region is a room → polygon, bbox, pixel area → metres with the scale.
7. Check which fixtures' centres fall inside each region → name the room (Bed → Bedroom).
8. For every door/window, look at a slightly padded patch around it; if it touches two rooms, those two rooms
   are connected through it → graph edge.

**Fallback.** If the model finds almost no wall pixels (<0.5 % of the image), the code switches to a plain
OpenCV threshold-and-morphology wall extraction so the app still returns something useful.

---

## 12. Results and honest limitations

Final numbers come from the last full training run (40 epochs, CPU, `yolov8n` / `yolov8n-seg`, imgsz 512, clean
85/15 split with **no train/val overlap**: 373 train / 66 val images, 3,440 validation objects). They are stored
in `models/training_metrics.json` and shown in the UI's *Model metrics* tab.

| Model | mAP@50 | mAP@50-95 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| Detection (`floorplan_detect.pt`) | **0.501** | 0.350 | 0.55 | 0.46 |
| Segmentation, boxes (`floorplan_seg.pt`) | **0.475** | 0.325 | 0.48 | 0.46 |
| Segmentation, masks | **0.415** | 0.206 | — | — |

Per-class AP@50 (segmentation model, the one used by `/analyze`):
Bathtub 0.83 · Door 0.81 · Wall 0.76 · Window 0.70 · Bed 0.65 · Stove 0.59 · Western_T 0.45 · Sink 0.32 ·
Sofa 0.31 · Steps 0.25 · Table 0.04 · Balcony 0.00.

### Did accuracy improve after retraining? (before vs after)

Yes. Comparison for the segmentation model (the one `/analyze` uses):

| Metric | Before (11 epochs, leaked split) | After (40 epochs, clean split) |
| :--- | :--- | :--- |
| Box mAP@50 | 0.295 | **0.475** |
| Mask mAP@50 | 0.254 | **0.415** |
| Recall | 0.29 | **0.46** |
| Precision | 0.49 | 0.48 (about the same) |

| Class (AP@50) | Before | After |
| :--- | :--- | :--- |
| Wall | 0.70 | 0.76 |
| Door | 0.76 | 0.81 |
| Window | 0.63 | 0.70 |
| Bed | 0.36 | 0.65 |
| Stove | 0.15 | 0.59 |
| Table | 0.005 | 0.04 |
| Balcony | 0.00 | 0.00 |

The detection model went from about **0.003** (3 epochs) to **0.50** mAP@50 (40 epochs). `/analyze` uses the
segmentation model; detection is only a fallback.

**Why it improved:** (1) the old segmentation run stopped at 11 epochs, the new one ran the full 40;
(2) the dataset was rebuilt with a de-duplicated split; (3) recall rose from 0.29 to 0.46 — the model now finds
more of the objects that are really there, while precision stayed about the same.

**Important caveat — the comparison is not strictly like-for-like.** The old 0.295 was measured on a
validation set that shared 38 images with the training set, so it was flattered. The new 0.475 is measured
on a clean set. The old weights were overwritten and were never run on the new validation set, so an exact
like-for-like gain was not measured; the real improvement is probably larger than the 0.18 difference shown,
but that is an estimate, not a measurement.

**What to say in an interview:** *"mAP@50 rose from about 0.30 on a split that leaked validation images into
training to 0.475 on a clean split, because I found and removed the leakage and trained the full 40 epochs.
Wall, Door and Window — the classes that drive room detection — are the strongest; Table and Balcony are
still not usable because they have too few annotated examples."*

Also worth mentioning: an interrupted segmentation run was resumed from its checkpoint
(`train_yolo.py --resume`).

What the numbers mean in practice:
- **Strong classes:** Bathtub, Door, Wall, Window, Bed (AP@50 ≈ 0.65–0.83) — Wall, Door and Window drive the
  room geometry, which is why the pipeline is built around them.
- **Weak classes:** Table (0.04), Balcony (0.00), Steps, Sofa, Sink (≈ 0.25–0.32) (few or ambiguous examples) → room *names* based on
  them can be wrong. Fix = annotate more examples, not a different algorithm.
- **Tiny dataset** (~440 images) and a **nano model** on **CPU** — chosen for feasibility, not peak accuracy.
  Larger model + GPU + more data would raise mAP.
- **Geometry is heuristic.** Missed doors/walls can merge two rooms; a gap larger than the sealing kernel
  can leak; the connection graph uses a fixed 14 px patch. It is rule-based, not learned.
- **Scale is manual.** The user must provide pixels-per-meter; the app does not read dimension text from the
  drawing (OCR would be a future step).
- **Original upload is not stored**, only the annotated PNG and the JSON.
- Fixed during development: train/val leakage, metrics overwritten between tasks, mismatched image sizes,
  exterior counted as a room, shrunken room areas, upload limits, hard-coded paths.

**Future improvements:** more data / active learning with Label Studio; bigger model on GPU; OCR for
dimension text and room labels; learn rooms directly with a semantic-segmentation class; vector (CAD/DXF/IFC)
export; auth and async job queue for large files.

---

## 13. Interview Q&A

**Q: What does the project do?** Converts a floorplan image into structured JSON (walls, doors, windows,
fixtures, rooms with area, connectivity graph) and an annotated image, via a REST API and web UI.

**Q: Why both detection and segmentation?** Detection gives fast boxes for small objects; segmentation gives
exact outlines needed for walls. The wall mask is the foundation for finding rooms. (At inference the app
uses the segmentation model because it returns boxes *and* masks.)

**Q: Why YOLOv8?** Single-pass, real-time-capable, pre-trained, easy fine-tuning, works on CPU in nano size,
and one library covers both detection and segmentation.

**Q: How did you get training data?** Annotated floorplans (boxes/polygons per class) in Label Studio,
converted to YOLO txt format by `prepare_dataset.py`, split 85/15 with a fixed seed.

**Q: Why not train a model to detect rooms?** Rooms are defined by the walls around them. Geometry finds
them exactly from the wall mask and needs no extra annotations; it also gives a precise polygon and area.

**Q: How do you compute the area in square metres?** Pixel area of the room region ÷ (pixels_per_meter)².
Feet² = m² × 10.7639.

**Q: How do you know which rooms are connected?** Each door/window box is padded; if that patch overlaps two
different room regions, the two rooms are linked by that opening.

**Q: How do you name rooms?** Rule-based on fixtures inside: Bed → Bedroom, Stove → Kitchen,
Western_T/Bathtub → Bathroom, Sofa → Living Room, etc.; otherwise "Room N".

**Q: How did you evaluate it?** On a held-out validation set: precision, recall, mAP@50, mAP@50-95, and
per-class AP — available via `scripts/evaluate_accuracy.py`, `POST /validate`, and the UI.

**Q: What was the biggest problem you found and fixed?** Data leakage: images appeared in both train and
validation, inflating the metrics. I rebuilt a de-duplicated split and retrained. Also fixed metrics being
overwritten and inconsistent image sizes.

**Q: Did the accuracy improve after training? By how much?** Yes. Segmentation box mAP@50 went from 0.295 to
0.475 and mask mAP@50 from 0.254 to 0.415; recall from 0.29 to 0.46 (precision stayed about 0.49). Detection went
from about 0.003 to 0.50. Caveat: the old number was measured on a leaky split, so the true gain is probably
larger, but I did not measure it like-for-like (see section 12).

**Q: Why are some classes weak?** Few training examples and visually similar symbols (e.g. table vs sofa at
small size). More annotated data is the fix. I'd also report per-class results rather than one average.

**Q: How would you improve accuracy?** More/cleaner labels, larger model (s/m) on GPU, more epochs, tuned
augmentation, higher resolution tiling for big plans, and OCR for scale and labels.

**Q: How is it deployed / stored?** Uvicorn serves FastAPI and the static UI. Each result's full JSON is stored
in SQLite by default, or PostgreSQL when `DATABASE_URL` is set. Annotated images go to `outputs/`.

**Q: How did you make it robust?** Input validation (invalid image → 400, >15 MB → 413, missing weights → 503),
a classical-CV fallback when walls aren't detected, regenerated `data.yaml` paths, automated tests for the
geometry and the API.

**Q: Limitations?** See section 12 — small dataset, weak rare classes, heuristic geometry, manual scale.

---

## 14. Glossary

| Term | Meaning |
| :--- | :--- |
| **YOLO** | "You Only Look Once" — one-pass object detector family |
| **Instance segmentation** | Per-object pixel masks |
| **Transfer learning** | Re-using a model pre-trained on a large dataset and fine-tuning it |
| **mAP** | Mean Average Precision — the standard detection accuracy score |
| **IoU** | Intersection over Union — overlap of prediction and truth |
| **NMS** | Non-Maximum Suppression — removes duplicate overlapping detections |
| **Epoch** | One full pass through the training data |
| **Connected components** | Labelling each separate blob of pixels in a binary image |
| **Morphological close / dilate** | Fill small holes / thicken shapes in a binary mask |
| **Contour / approxPolyDP** | Outline of a shape / simplification of that outline into few vertices |
| **Adjacency graph** | Nodes = rooms, edges = openings that connect them |
| **Label Studio** | Open-source data-labelling tool |
| **Pydantic** | Python data-validation library; defines the JSON schema |
| **pixels_per_meter** | Scale factor that converts image pixels to real distance |

## 15. Deployment (live on Render)

**Live URL:** https://ai-floorplan-analyzer.onrender.com/

| Item | Detail |
|---|---|
| Host | Render, free web service, built from the `Dockerfile` via `render.yaml` (a Blueprint). |
| Build | `python:3.10-slim`, `libgl1` and `libglib2.0-0` for OpenCV, then one `pip install -r requirements.txt`. CPU-only PyTorch comes from the PyTorch CPU index set in `requirements.txt`. |
| Start | `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}`. Render injects `$PORT`. |
| Health check | `GET /health` returns `detect_weights_ready` and `seg_weights_ready`. |
| Weights | `models/*.pt` are committed to git (about 13 MB), so the image contains them. |
| Auto deploy | Pushing to `main` redeploys. |

**Limits of the free tier (say this in an interview):**
- It sleeps after about 15 minutes idle; the first request then takes about a minute.
- 512 MB of RAM: a very large image can run out of memory. A paid plan fixes it.
- The disk is temporary, so analysis history and annotated images reset on restart.
- The dataset is not in the repo, so `/validate` does not work there.

**Other entry points**
- `gradio_app.py`: a Gradio UI that runs the same pipeline (`FloorplanDetector`, `analyze_geometry`, `render_annotated_floorplan`). It is for a Hugging Face Gradio Space. The Docker SDK needed a paid plan on the account used, so the Docker host is Render instead. Install `gradio` separately to run it locally.
- `train_yolo.py --resume`: continues an interrupted run from `runs/<task>/floorplan/weights/last.pt`. It was added after a training run stopped at epoch 24.

**Problem met while deploying:** the first Docker build failed in the pip step. The fix was a single pip pass and removing Gradio from the base requirements, which cut the number of packages installed.

