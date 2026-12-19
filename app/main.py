import json
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.db import get_analysis, list_analyses, save_analysis
from app.pipeline.detector import FloorplanDetector
from app.pipeline.geometry import analyze_geometry
from app.pipeline.schema import FloorplanAnalysisResult, ScaleInfo
from app.pipeline.visualizer import render_annotated_floorplan

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="AI Floorplan Analyzer API",
    description="Computer Vision & Deep Learning floorplan pipeline (YOLOv8 Detection + Segmentation, OpenCV Geometry, Spatial Graph, Structured JSON).",
    version="1.0.0",
)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = FloorplanDetector()


def _format_object(det: dict, ppm: Optional[float]):
    b = det["bbox"]
    w_px = round(b["x2"] - b["x1"], 2)
    h_px = round(b["y2"] - b["y1"], 2)
    return {
        "id": det["id"],
        "label": det["label"],
        "confidence": det["confidence"],
        "bbox": b,
        "polygon": det.get("polygon"),
        "width_px": w_px,
        "height_px": h_px,
        "width_m": round(w_px / ppm, 2) if ppm and ppm > 0 else None,
        "height_m": round(h_px / ppm, 2) if ppm and ppm > 0 else None,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "detect_weights_ready": (MODELS_DIR / "floorplan_detect.pt").exists(),
        "seg_weights_ready": (MODELS_DIR / "floorplan_seg.pt").exists(),
    }


@app.get("/metrics")
def get_training_metrics():
    metrics_path = MODELS_DIR / "training_metrics.json"
    if not metrics_path.exists():
        return {"message": "No training metrics recorded yet."}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/analyze", response_model=FloorplanAnalysisResult)
async def analyze_floorplan(
    file: UploadFile = File(...),
    pixels_per_meter: Optional[float] = Form(None),
    confidence: float = Form(0.25),
):
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 15 MB).")
    if not 0.0 < confidence <= 1.0:
        raise HTTPException(status_code=400, detail="confidence must be in (0, 1].")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    h, w = image_bgr.shape[:2]
    try:
        detections, wall_mask = detector.predict(image_bgr, conf=confidence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    rooms, connections = analyze_geometry(image_bgr, detections, wall_mask, pixels_per_meter=pixels_per_meter)

    analysis_id = uuid.uuid4().hex[:12]
    out_img_name = f"{analysis_id}_annotated.png"
    render_annotated_floorplan(image_bgr, detections, rooms, connections, OUTPUTS_DIR / out_img_name)

    walls = [_format_object(d, pixels_per_meter) for d in detections if d["label"].lower() == "wall"]
    doors = [_format_object(d, pixels_per_meter) for d in detections if d["label"].lower() == "door"]
    windows = [_format_object(d, pixels_per_meter) for d in detections if d["label"].lower() == "window"]
    fixtures = [_format_object(d, pixels_per_meter) for d in detections if d["label"].lower() not in ("wall", "door", "window")]

    result_dict = {
        "analysis_id": analysis_id,
        "filename": file.filename or "floorplan.png",
        "image_width": w,
        "image_height": h,
        "scale": ScaleInfo(
            pixels_per_meter=pixels_per_meter,
            unit="meters" if pixels_per_meter and pixels_per_meter > 0 else "pixels",
        ).model_dump(),
        "summary": {
            "walls_count": len(walls),
            "doors_count": len(doors),
            "windows_count": len(windows),
            "fixtures_count": len(fixtures),
            "rooms_count": len(rooms),
            "connections_count": len(connections),
        },
        "walls": walls,
        "doors": doors,
        "windows": windows,
        "fixtures": fixtures,
        "rooms": rooms,
        "connections": connections,
        "annotated_image_url": f"/outputs/{out_img_name}",
    }

    save_analysis(result_dict)
    return result_dict


@app.get("/analyses")
def get_recent_analyses(limit: int = 20):
    return {"analyses": list_analyses(limit=limit)}


@app.get("/analyses/{analysis_id}")
def get_single_analysis(analysis_id: str):
    item = get_analysis(analysis_id)
    if not item:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return item


@app.post("/validate")
def validate_model_accuracy(task: str = "detect"):
    from scripts.common import IMGSZ, write_data_yaml
    from scripts.evaluate_accuracy import evaluate_ground_truth

    if task not in ("detect", "segment"):
        raise HTTPException(status_code=400, detail="task must be 'detect' or 'segment'.")
    w_path = MODELS_DIR / ("floorplan_detect.pt" if task == "detect" else "floorplan_seg.pt")
    y_path = write_data_yaml(task)
    if not w_path.exists():
        raise HTTPException(status_code=404, detail=f"Trained weights not found at {w_path}")
    return evaluate_ground_truth(w_path, y_path, imgsz=IMGSZ)


SAMPLES_DIR = BASE_DIR / "sample_floorplans"
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
