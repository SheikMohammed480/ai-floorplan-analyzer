"""Shared constants and helpers for the dataset / training / evaluation scripts."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"

# One inference/training/validation image size used everywhere (train_yolo, evaluate, detector, /validate).
IMGSZ = 512

CLASSES = [
    "Wall", "Door", "Window", "Sink", "Western_T", "Bathtub",
    "Stove", "Table", "Sofa", "Bed", "Steps", "Balcony",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def write_data_yaml(mode: str) -> Path:
    """(Re)write dataset/<mode>/data.yaml with the absolute path of *this* checkout."""
    root = DATASET_DIR / mode
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\n\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return yaml_path
