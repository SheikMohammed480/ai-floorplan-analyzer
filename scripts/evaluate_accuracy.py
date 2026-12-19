import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import BASE_DIR, IMGSZ, write_data_yaml  # noqa: E402


def evaluate_ground_truth(
    weights_path: Path,
    data_yaml: Path,
    imgsz: int = IMGSZ,
) -> dict:
    """Validate detection/segmentation accuracy against annotated ground-truth labels."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, verbose=False)

    names = model.names
    per_class = {}
    if hasattr(metrics, "box") and hasattr(metrics.box, "ap50"):
        for idx, ap50 in enumerate(metrics.box.ap50):
            cls_name = names.get(idx, str(idx))
            per_class[cls_name] = round(float(ap50), 4)

    result = {
        "weights": str(weights_path),
        "mAP50": round(float(metrics.box.map50), 4) if hasattr(metrics, "box") else None,
        "mAP50_95": round(float(metrics.box.map), 4) if hasattr(metrics, "box") else None,
        "precision": round(float(metrics.box.mp), 4) if hasattr(metrics, "box") else None,
        "recall": round(float(metrics.box.mr), 4) if hasattr(metrics, "box") else None,
        "per_class_ap50": per_class,
    }
    if hasattr(metrics, "seg"):
        result["mask_mAP50"] = round(float(metrics.seg.map50), 4)
        result["mask_mAP50_95"] = round(float(metrics.seg.map), 4)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate YOLO floorplan accuracy against ground truth.")
    parser.add_argument("--task", choices=["detect", "segment"], default="detect")
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    args = parser.parse_args()

    w_path = BASE_DIR / "models" / ("floorplan_detect.pt" if args.task == "detect" else "floorplan_seg.pt")
    y_path = write_data_yaml(args.task)
    res = evaluate_ground_truth(w_path, y_path, imgsz=args.imgsz)
    print(json.dumps(res, indent=2))
