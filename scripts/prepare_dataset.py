import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import BASE_DIR, CLASSES, CLASS_TO_ID, write_data_yaml  # noqa: E402

# Source folders: override with --img-dir / --lbl-dir or the FLOORPLAN_IMG_DIR / FLOORPLAN_LBL_DIR env vars.
DEFAULT_IMG_DIR = Path(os.environ.get("FLOORPLAN_IMG_DIR", BASE_DIR / "source" / "images"))
DEFAULT_LBL_DIR = Path(os.environ.get("FLOORPLAN_LBL_DIR", BASE_DIR / "source" / "labels"))

CLASS_COLORS = {
    "Wall": "#ef4444",
    "Door": "#22c55e",
    "Window": "#38bdf8",
    "Sink": "#a855f7",
    "Western_T": "#f59e0b",
    "Bathtub": "#06b6d4",
    "Stove": "#f97316",
    "Table": "#eab308",
    "Sofa": "#ec4899",
    "Bed": "#8b5cf6",
    "Steps": "#64748b",
    "Balcony": "#10b981",
}


def write_label_studio_config(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rect_labels = "\n".join(
        f'    <Label value="{c}" background="{CLASS_COLORS[c]}"/>' for c in CLASSES
    )
    poly_labels = "\n".join(
        f'    <Label value="{c}" background="{CLASS_COLORS[c]}"/>' for c in CLASSES
    )
    xml = f"""<View>
  <Header value="AI Floorplan Analyzer — Architectural Detection &amp; Segmentation"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="bbox" toName="image">
{rect_labels}
  </RectangleLabels>
  <PolygonLabels name="polygon" toName="image">
{poly_labels}
  </PolygonLabels>
</View>
"""
    (out_dir / "label_config.xml").write_text(xml, encoding="utf-8")


def convert_shape_to_bbox_and_poly(shape: dict, w: int, h: int):
    pts = shape.get("points") or []
    if len(pts) < 2:
        return None, None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    x_min = max(0.0, min(xs))
    x_max = min(float(w), max(xs))
    y_min = max(0.0, min(ys))
    y_max = min(float(h), max(ys))

    bw = x_max - x_min
    bh = y_max - y_min
    if bw <= 1.0 or bh <= 1.0:
        return None, None

    cx = ((x_min + x_max) / 2.0) / w
    cy = ((y_min + y_max) / 2.0) / h
    nw = bw / w
    nh = bh / h
    bbox_line = (cx, cy, nw, nh)

    if len(pts) >= 3:
        poly_coords = []
        for px, py in pts:
            poly_coords.append(max(0.0, min(1.0, float(px) / w)))
            poly_coords.append(max(0.0, min(1.0, float(py) / h)))
    else:
        poly_coords = [
            x_min / w, y_min / h,
            x_max / w, y_min / h,
            x_max / w, y_max / h,
            x_min / w, y_max / h,
        ]
    return bbox_line, poly_coords


def prepare_datasets(img_dir: Path, lbl_dir: Path, max_images: int = 0, val_ratio: float = 0.15):
    random.seed(42)
    img_map = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in img_dir.glob(ext):
            img_map[p.stem] = p

    pairs = []
    for jp in sorted(lbl_dir.glob("*.json")):
        if jp.stem in img_map:
            pairs.append((img_map[jp.stem], jp))

    if not pairs:
        raise RuntimeError(f"No matched image/json pairs found between {img_dir} and {lbl_dir}")

    random.shuffle(pairs)
    if max_images and len(pairs) > max_images:
        pairs = pairs[:max_images]

    val_count = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    # Start from a clean dataset so repeated runs never mix old and new splits (no train/val leakage).
    for mode in ("detect", "segment"):
        if (BASE_DIR / "dataset" / mode).exists():
            shutil.rmtree(BASE_DIR / "dataset" / mode)
    for mode in ("detect", "segment"):
        for split in ("train", "val"):
            (BASE_DIR / "dataset" / mode / "images" / split).mkdir(parents=True, exist_ok=True)
            (BASE_DIR / "dataset" / mode / "labels" / split).mkdir(parents=True, exist_ok=True)

    ls_tasks = []
    stats = {"train": 0, "val": 0, "boxes": 0}

    for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        for img_path, json_path in split_pairs:
            with Image.open(img_path) as im:
                w, h = im.size

            with open(json_path, "r", encoding="utf-8", errors="ignore") as f:
                ann = json.load(f)

            det_lines = []
            seg_lines = []
            ls_results = []

            for idx, shape in enumerate(ann.get("shapes", [])):
                label = shape.get("label")
                if label not in CLASS_TO_ID:
                    continue
                cls_id = CLASS_TO_ID[label]
                bbox, poly = convert_shape_to_bbox_and_poly(shape, w, h)
                if not bbox:
                    continue

                cx, cy, nw, nh = bbox
                det_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                poly_str = " ".join(f"{v:.6f}" for v in poly)
                seg_lines.append(f"{cls_id} {poly_str}")
                stats["boxes"] += 1

                if len(ls_tasks) < 50:
                    ls_results.append({
                        "id": f"ann_{img_path.stem}_{idx}",
                        "type": "rectanglelabels",
                        "from_name": "bbox",
                        "to_name": "image",
                        "original_width": w,
                        "original_height": h,
                        "value": {
                            "x": (cx - nw / 2.0) * 100.0,
                            "y": (cy - nh / 2.0) * 100.0,
                            "width": nw * 100.0,
                            "height": nh * 100.0,
                            "rotation": 0,
                            "rectanglelabels": [label],
                        },
                    })

            if not det_lines:
                continue

            stats[split_name] += 1
            for mode, lines in (("detect", det_lines), ("segment", seg_lines)):
                dst_img = BASE_DIR / "dataset" / mode / "images" / split_name / img_path.name
                dst_lbl = BASE_DIR / "dataset" / mode / "labels" / split_name / f"{img_path.stem}.txt"
                shutil.copy2(img_path, dst_img)
                dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            if len(ls_tasks) < 50:
                ls_tasks.append({
                    "data": {"image": f"/data/local-files/?d=dataset/detect/images/{split_name}/{img_path.name}"},
                    "annotations": [{"result": ls_results}],
                })

    for mode in ("detect", "segment"):
        write_data_yaml(mode)

    # Write Label Studio config & sample pre-annotated tasks
    ls_dir = BASE_DIR / "label_studio_project"
    write_label_studio_config(ls_dir)
    (ls_dir / "tasks_with_annotations.json").write_text(
        json.dumps(ls_tasks, indent=2), encoding="utf-8"
    )

    print(f"Dataset prepared: train={stats['train']}, val={stats['val']}, total_boxes={stats['boxes']}")
    print(f"Detect YAML : {BASE_DIR / 'dataset' / 'detect' / 'data.yaml'}")
    print(f"Segment YAML: {BASE_DIR / 'dataset' / 'segment' / 'data.yaml'}")
    print(f"Label Studio config & {len(ls_tasks)} tasks saved to: {ls_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare YOLO detect & segment datasets and Label Studio config.")
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR)
    parser.add_argument("--lbl-dir", type=Path, default=DEFAULT_LBL_DIR)
    parser.add_argument("--max-images", type=int, default=0, help="0 = use all matched pairs")
    args = parser.parse_args()
    prepare_datasets(args.img_dir, args.lbl_dir, max_images=args.max_images)
