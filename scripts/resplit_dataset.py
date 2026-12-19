"""
Rebuild a clean train/val split from the images + labels already inside dataset/.

Fixes train/val leakage: every image stem ends up in exactly one split, identically for
detect and segment. Run this (instead of prepare_dataset.py) when the original source
folders are not available.

    python scripts/resplit_dataset.py --val-ratio 0.15
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.common import DATASET_DIR, write_data_yaml  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg"}


def collect(mode: str):
    """stem -> (image_path, label_path), de-duplicated across train/val."""
    items = {}
    for split in ("train", "val"):
        for img in sorted((DATASET_DIR / mode / "images" / split).iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = DATASET_DIR / mode / "labels" / split / f"{img.stem}.txt"
            if lbl.exists() and lbl.read_text().strip() and img.stem not in items:
                items[img.stem] = (img, lbl)
    return items


def resplit(val_ratio: float, seed: int):
    det = collect("detect")
    seg = collect("segment")
    stems = sorted(set(det) & set(seg))
    random.Random(seed).shuffle(stems)
    n_val = max(1, round(len(stems) * val_ratio))
    split_of = {s: ("val" if i < n_val else "train") for i, s in enumerate(stems)}

    for mode, items in (("detect", det), ("segment", seg)):
        tmp = DATASET_DIR / f"_{mode}_new"
        if tmp.exists():
            shutil.rmtree(tmp)
        for split in ("train", "val"):
            (tmp / "images" / split).mkdir(parents=True)
            (tmp / "labels" / split).mkdir(parents=True)
        for stem in stems:
            img, lbl = items[stem]
            sp = split_of[stem]
            shutil.copy2(img, tmp / "images" / sp / img.name)
            shutil.copy2(lbl, tmp / "labels" / sp / lbl.name)
        old = DATASET_DIR / mode
        shutil.rmtree(old)
        tmp.rename(old)
        write_data_yaml(mode)

    print(f"Unique images: {len(stems)}  train={len(stems) - n_val}  val={n_val}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    resplit(a.val_ratio, a.seed)
