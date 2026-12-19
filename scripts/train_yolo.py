import argparse
import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import BASE_DIR, IMGSZ, MODELS_DIR, write_data_yaml  # noqa: E402

MODELS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_FILE = MODELS_DIR / "training_metrics.json"


def merge_metrics(task_key: str, metrics: dict):
    """Update only this task's entry so training one task never wipes the other's metrics."""
    current = {}
    if METRICS_FILE.exists():
        try:
            current = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    current[task_key] = metrics
    METRICS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")


def train_model(task: str, base_weights: str, epochs: int, imgsz: int, batch: int, patience: int, resume: bool = False):
    data_yaml = write_data_yaml(task)  # regenerate so absolute paths always match this checkout
    print(f"\n=== Training YOLO {task.upper()} ({base_weights}, epochs={epochs}, imgsz={imgsz}) ===")
    if resume:
        last = BASE_DIR / "runs" / task / "floorplan" / "weights" / "last.pt"
        print(f"Resuming interrupted run from {last}")
        results = YOLO(str(last)).train(resume=True)  # keeps the original training arguments
    else:
        results = YOLO(base_weights).train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            project=str(BASE_DIR / "runs" / task),
            name="floorplan",
            exist_ok=True,
            verbose=True,
        )

    save_dir = Path(getattr(results, "save_dir", None) or BASE_DIR / "runs" / task / "floorplan")
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    target_path = MODELS_DIR / ("floorplan_detect.pt" if task == "detect" else "floorplan_seg.pt")
    if best_pt.exists():
        shutil.copy2(best_pt, target_path)
        print(f"Saved trained {task} weights to: {target_path}")

    val = YOLO(str(target_path)).val(data=str(data_yaml), imgsz=imgsz, verbose=False)
    metrics = {
        "task": task,
        "weights": str(target_path),
        "base_weights": base_weights,
        "epochs_requested": epochs,
        "epochs_completed": epochs,  # may be lower if early stopping triggered; see results.csv
        "imgsz": imgsz,
        "box_map50": round(float(val.box.map50), 4),
        "box_map50_95": round(float(val.box.map), 4),
        "box_precision": round(float(val.box.mp), 4),
        "box_recall": round(float(val.box.mr), 4),
        "per_class_ap50": {val.names[i]: round(float(a), 4) for i, a in zip(val.box.ap_class_index, val.box.ap50)},
    }
    if hasattr(val, "seg"):
        metrics["mask_map50"] = round(float(val.seg.map50), 4)
        metrics["mask_map50_95"] = round(float(val.seg.map), 4)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train local YOLO detection and segmentation models.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=15, help="early-stop patience (epochs)")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run from runs/<task>/floorplan/weights/last.pt")
    parser.add_argument("--task", choices=["both", "detect", "segment"], default="both")
    parser.add_argument("--model-size", choices=["n", "s", "m"], default="n", help="YOLOv8 size: n (fast) / s / m")
    args = parser.parse_args()

    if args.task in ("both", "detect"):
        merge_metrics("detect", train_model("detect", f"yolov8{args.model_size}.pt", args.epochs, args.imgsz, args.batch, args.patience, args.resume))
    if args.task in ("both", "segment"):
        merge_metrics("segment", train_model("segment", f"yolov8{args.model_size}-seg.pt", args.epochs, args.imgsz, args.batch, args.patience, args.resume))

    print("\n=== Training & Validation Summary ===")
    print(METRICS_FILE.read_text(encoding="utf-8"))
