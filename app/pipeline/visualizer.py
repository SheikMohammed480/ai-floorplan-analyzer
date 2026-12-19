from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

COLOR_MAP = {
    "wall": (68, 68, 239),      # Red (BGR)
    "door": (94, 197, 34),      # Green
    "window": (248, 189, 56),   # Sky Blue
}
DEFAULT_FIXTURE_COLOR = (247, 85, 168)  # Purple

ROOM_PALETTE = [
    (255, 179, 186),
    (186, 255, 201),
    (186, 225, 255),
    (255, 255, 186),
    (255, 223, 186),
    (220, 186, 255),
]


def render_annotated_floorplan(
    image_bgr: np.ndarray,
    detections: List[Dict],
    rooms: List[Dict],
    connections: List[Dict],
    output_path: Path,
) -> Path:
    """Render translucent room overlays, detected walls/doors/windows, and spatial connection graph."""
    canvas = image_bgr.copy()
    overlay = image_bgr.copy()

    # 1. Translucent room polygons
    room_centers: Dict[str, tuple] = {}
    for idx, room in enumerate(rooms):
        color = ROOM_PALETTE[idx % len(ROOM_PALETTE)]
        poly = room.get("polygon") or []
        if len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], color)
        b = room["bbox"]
        cx = int((b["x1"] + b["x2"]) / 2)
        cy = int((b["y1"] + b["y2"]) / 2)
        room_centers[room["room_id"]] = (cx, cy)

    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

    # 2. Draw architectural detections (Walls, Doors, Windows, Fixtures)
    for det in detections:
        lbl = det["label"]
        color = COLOR_MAP.get(lbl.lower(), DEFAULT_FIXTURE_COLOR)
        b = det["bbox"]
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if lbl.lower() in ("door", "window"):
            cv2.putText(
                canvas,
                f"{lbl} {det['confidence']:.2f}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

    # 3. Draw spatial connections between rooms
    for conn in connections:
        ca = room_centers.get(conn["room_a"])
        cb = room_centers.get(conn["room_b"])
        if ca and cb:
            cv2.line(canvas, ca, cb, (0, 215, 255), 2, cv2.LINE_AA)

    # 4. Draw room labels & areas
    for room in rooms:
        cx, cy = room_centers[room["room_id"]]
        label_txt = room["name"]
        area_txt = f"{room['area_m2']} m2" if room.get("area_m2") is not None else f"{int(room['area_px'])} px2"
        cv2.putText(canvas, label_txt, (cx - 35, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, label_txt, (cx - 35, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, area_txt, (cx - 30, cy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 23, 42), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path
