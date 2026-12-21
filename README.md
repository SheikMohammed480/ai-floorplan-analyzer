---
title: AI Floorplan Analyzer
emoji: 🏗️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
app_file: gradio_app.py
python_version: "3.10"
pinned: false
---

# 🏗️ AI Floorplan Analyzer — Computer Vision & Spatial Computing

An end-to-end **Computer Vision & Deep Learning** application that transforms raw architectural floorplan images into **structured architectural JSON**, room dimensions/areas, and spatial connectivity graphs using **YOLOv8 Detection & Segmentation**, **PyTorch**, **OpenCV**, **Label Studio**, **FastAPI**, and **PostgreSQL/SQLite**.

---

**Live demo:** https://ai-floorplan-analyzer.onrender.com/ (free tier: the first request after idle takes about a minute to wake up)

## 🌟 Core Capabilities

1. **Label Studio Integration (`scripts/label_studio_setup.py`)**:
   - Auto-generates Label Studio XML config (`Wall`, `Door`, `Window`, `Sink`, `Western_T`, `Bathtub`, `Stove`, `Table`, `Sofa`, `Bed`, `Steps`, `Balcony`) and pre-annotated tasks.
   - Connects to local Label Studio (`--start` or `--token <API_KEY>`) to create the project and import floorplans.
2. **YOLO Object Detection & Instance Segmentation (`scripts/train_yolo.py`)**:
   - Trains both `yolov8n.pt` (Detection) and `yolov8n-seg.pt` (Segmentation) on your local floorplan dataset.
   - Validates detection accuracy (`mAP@50`, `mAP@50-95`, `Precision`, `Recall`, per-class AP) against annotated ground truth.
3. **OpenCV Geometric & Spatial Analysis (`app/pipeline/geometry.py`)**:
   - Extracts binary wall masks, seals openings, and runs connected-components + contour approximation to identify individual rooms.
   - Calculates room dimensions (`width`, `height`) and areas ($\text{px}^2$, $\text{m}^2$, $\text{ft}^2$) when `pixels_per_meter` scale is supplied.
   - Detects connected spaces and openings (spatial adjacency graph across `Door` and `Window` bounding boxes).
4. **Visualization & Structured JSON (`app/pipeline/visualizer.py`, `app/main.py`)**:
   - Renders translucent room fills, bounding boxes, and room-to-room connectivity lines over the floorplan image.
   - Exposes a **FastAPI** REST service + modern Web Studio UI (`static/index.html`) backed by **PostgreSQL** (`DATABASE_URL`) or SQLite fallback.

---

## 🚀 Quick Start

```powershell
cd <project folder>
pip install -r requirements.txt

# 1. Start the FastAPI server & Web Studio UI
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`** (or **`http://127.0.0.1:8000/docs`** for Swagger API).

For full training, Label Studio setup, and architecture flowcharts, see [`DEVELOPER.md`](DEVELOPER.md) and [`FLOW_DOCUMENT.md`](FLOW_DOCUMENT.md).

---

## ☁️ Deployment

The repo can be deployed three ways:

| Host | How |
| :--- | :--- |
| **Render** (any Docker host) | `Dockerfile` + `render.yaml` — Render → New → Blueprint → select this repo. Serves the FastAPI app + web UI, `/health` as health check |
| **Hugging Face Space (Gradio SDK)** | `gradio_app.py` is the Space entry point (see the header of this README) |
| **Local Docker** | `docker build -t floorplan-analyzer .` then `docker run -p 7860:7860 floorplan-analyzer` |

Free tiers have little RAM (PyTorch + YOLO inference needs roughly 500 MB–1 GB) and ephemeral storage:
analysis history and annotated images reset when the service restarts.
