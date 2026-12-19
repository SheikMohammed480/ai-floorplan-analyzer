import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.pipeline.geometry import analyze_geometry  # noqa: E402


def _two_room_plan():
    """320x220 white canvas; two rooms split by a partition wall (door gap added by the caller)."""
    img = np.full((220, 320, 3), 255, np.uint8)
    wall = np.zeros((220, 320), np.uint8)
    cv2.rectangle(wall, (20, 20), (300, 200), 255, 6)  # outer walls
    cv2.line(wall, (160, 20), (160, 200), 255, 6)      # partition
    img[wall > 0] = 0
    door = {"id": "door_1", "label": "Door", "confidence": 0.9,
            "bbox": {"x1": 152, "y1": 90, "x2": 168, "y2": 120}, "polygon": None}
    return img, wall, [door]


def test_two_rooms_and_connection():
    img, wall, dets = _two_room_plan()
    wall[90:120, 155:166] = 0  # open the door gap in the mask
    rooms, conns = analyze_geometry(img, dets, wall, pixels_per_meter=50.0)
    assert len(rooms) == 2
    assert all(r["area_m2"] and r["area_m2"] > 0 for r in rooms)
    assert len(conns) == 1 and conns[0]["via_opening_id"] == "door_1"


def test_exterior_not_a_room():
    img, wall, _ = _two_room_plan()
    rooms, _ = analyze_geometry(img, [], wall)
    assert len(rooms) == 2  # outside background must not be reported
