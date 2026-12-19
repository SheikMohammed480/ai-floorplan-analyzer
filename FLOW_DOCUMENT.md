# Flow Document — AI Floorplan Analyzer

## 1. End-to-End Computer Vision Pipeline

```mermaid
flowchart LR
    LS["1. Label Studio\n(Annotate & Export)"] --> Prep["2. prepare_dataset.py\n(YOLO Detect + Seg Splits)"]
    Prep --> Train["3. train_yolo.py\n(PyTorch + YOLOv8 / YOLOv8-seg)"]
    Train --> Weights["Trained Weights\n(floorplan_detect.pt / floorplan_seg.pt)"]

    Upload["User Uploads Floorplan\n(POST /analyze)"] --> Infer["4. FloorplanDetector\n(Walls, Doors, Windows, Fixtures)"]
    Weights --> Infer
    Infer --> Geo["5. OpenCV Geometry Engine\n(Wall Mask -> Rooms, Areas, Space Graph)"]
    Geo --> Viz["6. OpenCV Visualizer\n(Annotated Overlay PNG)"]
    Geo --> JSON["7. Structured Architectural JSON"]
    JSON --> DB["8. PostgreSQL / SQLite\n(floorplan_analyses)"]
```

---

## 2. Geometric Room & Connectivity Algorithm (`app/pipeline/geometry.py`)

```mermaid
flowchart TD
    Mask["Binary Wall Mask\n(YOLOv8-seg + OpenCV Morphological Close)"] --> Seal["Seal Door/Window Gaps\n(cv2.dilate + opening barriers)"]
    Seal --> CC["Connected Components\n(cv2.connectedComponentsWithStats)"]
    CC --> Filter["Filter Exterior Background & Noise\n(Area & Border Check)"]
    Filter --> Poly["Contour Polygon Extraction\n(cv2.findContours + approxPolyDP)"]
    Poly --> Dim["Calculate Dimensions & Areas\n(px2, m2, ft2 via pixels_per_meter)"]
    Dim --> Fix["Map Fixtures Inside Each Room\n(Bed -> Bedroom, Stove -> Kitchen, etc.)"]
    CC --> Graph["Pad Door/Window Boxes (+14px)\nFind Adjacent Room IDs -> Space Connections"]
```
