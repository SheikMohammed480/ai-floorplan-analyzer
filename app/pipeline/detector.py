from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

IMGSZ = 512  # keep in sync with scripts/common.py (training / validation size)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DETECT_WEIGHTS = BASE_DIR / "models" / "floorplan_detect.pt"
SEG_WEIGHTS = BASE_DIR / "models" / "floorplan_seg.pt"


class FloorplanDetector:
    """Runs YOLOv8 detection and YOLOv8-seg instance segmentation on floorplan images."""

    def __init__(
        self,
        detect_weights: Path = DETECT_WEIGHTS,
        seg_weights: Path = SEG_WEIGHTS,
    ):
        self.detect_weights = detect_weights
        self.seg_weights = seg_weights
        self._detect_model: Optional[YOLO] = None
        self._seg_model: Optional[YOLO] = None

    @property
    def detect_model(self) -> YOLO:
        if self._detect_model is None:
            if not self.detect_weights.exists():
                raise FileNotFoundError(
                    f"No trained weights found ({self.detect_weights} / {self.seg_weights}). "
                    "Run scripts/train_yolo.py first."
                )
            weights = str(self.detect_weights)
            self._detect_model = YOLO(weights)
        return self._detect_model

    @property
    def seg_model(self) -> Optional[YOLO]:
        if self._seg_model is None and self.seg_weights.exists():
            self._seg_model = YOLO(str(self.seg_weights))
        return self._seg_model

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        imgsz: int = IMGSZ,
    ) -> Tuple[List[Dict], np.ndarray]:
        """
        Run object detection and segmentation.
        Returns (list of detection dicts, binary wall mask HxW uint8).
        """
        h, w = image_bgr.shape[:2]
        wall_mask = np.zeros((h, w), dtype=np.uint8)
        detections: List[Dict] = []

        # Prefer segmentation model if available for polygon masks + boxes
        model = self.seg_model if self.seg_model is not None else self.detect_model
        results = model.predict(source=image_bgr, conf=conf, imgsz=imgsz, verbose=False)

        if not results:
            return detections, wall_mask

        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        masks = getattr(res, "masks", None)

        if boxes is None:
            return detections, wall_mask

        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item())
            label = names.get(cls_id, str(cls_id))
            score = float(boxes.conf[idx].item())
            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].tolist()]

            polygon = None
            if masks is not None and masks.xy is not None and idx < len(masks.xy):
                pts = masks.xy[idx]
                if len(pts) >= 3:
                    polygon = [[round(float(px), 2), round(float(py), 2)] for px, py in pts]

            detections.append({
                "id": f"{label.lower()}_{idx + 1}",
                "label": label,
                "confidence": round(score, 4),
                "bbox": {"x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2)},
                "polygon": polygon,
            })

            if label.lower() == "wall":
                if polygon and len(polygon) >= 3:
                    pts_arr = np.array(polygon, dtype=np.int32)
                    cv2.fillPoly(wall_mask, [pts_arr], 255)
                else:
                    cv2.rectangle(wall_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)

        return detections, wall_mask
