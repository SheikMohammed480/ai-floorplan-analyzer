"""
Gradio front end for Hugging Face Spaces (free SDK).

It runs the exact same pipeline as the FastAPI service (app/main.py):
YOLOv8-seg detection -> OpenCV room geometry -> annotated overlay + structured JSON.
Run locally with:  python gradio_app.py
"""
import json
import uuid
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from app.pipeline.detector import FloorplanDetector
from app.pipeline.geometry import analyze_geometry
from app.pipeline.visualizer import render_annotated_floorplan

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)
SAMPLES = sorted((BASE_DIR / "sample_floorplans").glob("*.png"))

detector = FloorplanDetector()
ROOM_COLUMNS = ["Room", "Area (m²)", "Area (ft²)", "Width × Height", "Fixtures"]


def analyze(image_rgb, pixels_per_meter, confidence):
    if image_rgb is None:
        raise gr.Error("Please upload a floorplan image first.")
    ppm = float(pixels_per_meter) if pixels_per_meter else None
    image_bgr = cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR)

    try:
        detections, wall_mask = detector.predict(image_bgr, conf=float(confidence))
    except FileNotFoundError as exc:
        raise gr.Error(str(exc))
    rooms, connections = analyze_geometry(image_bgr, detections, wall_mask, pixels_per_meter=ppm)

    out_path = OUT_DIR / f"{uuid.uuid4().hex[:12]}_annotated.png"
    render_annotated_floorplan(image_bgr, detections, rooms, connections, out_path)
    annotated = cv2.cvtColor(cv2.imread(str(out_path)), cv2.COLOR_BGR2RGB)
    out_path.unlink(missing_ok=True)

    def count(*labels):
        return sum(1 for d in detections if d["label"].lower() in labels)

    summary = {
        "walls": count("wall"), "doors": count("door"), "windows": count("window"),
        "fixtures": sum(1 for d in detections if d["label"].lower() not in ("wall", "door", "window")),
        "rooms": len(rooms), "connections": len(connections),
    }
    rows = []
    for r in rooms:
        if ppm:
            size = f"{r['width_m']} × {r['height_m']} m"
            rows.append([r["name"], r["area_m2"], r["area_ft2"], size, ", ".join(r["fixtures_inside"]) or "—"])
        else:
            size = f"{round(r['width_px'])} × {round(r['height_px'])} px"
            rows.append([r["name"], None, None, size, ", ".join(r["fixtures_inside"]) or "—"])

    names = {r["room_id"]: r["name"] for r in rooms}
    links = [f"{names[c['room_a']]}  ↔  {names[c['room_b']]}   (via {c['opening_type']} {c['via_opening_id']})"
             for c in connections]
    note = "" if ppm else "Enter a scale (pixels per meter) to get real-world areas."
    result = {
        "image_width": image_bgr.shape[1], "image_height": image_bgr.shape[0],
        "summary": summary, "rooms": rooms, "connections": connections,
        "objects": [{k: d[k] for k in ("id", "label", "confidence", "bbox")} for d in detections],
    }
    return annotated, summary, rows, "\n".join(links) or "No room-to-room connections detected. " + note, result


with gr.Blocks(title="AI Floorplan Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🏗️ AI Floorplan Analyzer\n"
        "Upload a floorplan image → **YOLOv8 segmentation** finds walls, doors, windows and fixtures → "
        "**OpenCV geometry** finds rooms, areas and which rooms connect. "
        "[Source code](https://github.com/SheikMohammed480/ai-floorplan-analyzer)"
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Floorplan image", height=360)
            ppm = gr.Number(label="Scale: pixels per meter (optional, gives m² / ft²)", value=None, minimum=0)
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detection confidence")
            btn = gr.Button("Analyze floorplan", variant="primary")
            if SAMPLES:
                gr.Examples([[str(p), 40, 0.25] for p in SAMPLES], inputs=[inp, ppm, conf], label="Sample floorplans")
        with gr.Column(scale=2):
            out_img = gr.Image(label="Annotated result", height=460)
            out_sum = gr.JSON(label="Summary")
    with gr.Tabs():
        with gr.Tab("Rooms"):
            out_rooms = gr.Dataframe(headers=ROOM_COLUMNS, interactive=False)
        with gr.Tab("Connections"):
            out_links = gr.Textbox(label="Rooms connected through doors / windows", lines=6)
        with gr.Tab("Full JSON"):
            out_json = gr.JSON(label="Structured architectural JSON")
    btn.click(analyze, [inp, ppm, conf], [out_img, out_sum, out_rooms, out_links, out_json])

    gr.Markdown(
        "_Models: YOLOv8n-seg fine-tuned on ~440 annotated floorplans (mAP@50 ≈ 0.48). "
        "Table, Sofa, Steps and Balcony are still weak, so room names from fixtures can be wrong._"
    )

if __name__ == "__main__":
    demo.launch()
