from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _opencv_fallback_wall_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Supplement YOLO wall mask with OpenCV morphological wall extraction when walls are sparse."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def _infer_room_name(fixtures: List[str], idx: int) -> str:
    """Name a room from the fixtures found inside it (only the 12 trained classes are used)."""
    fset = {f.lower() for f in fixtures}
    if "bed" in fset:
        return f"Bedroom {idx}"
    if "stove" in fset:
        return f"Kitchen {idx}"
    if "western_t" in fset or "bathtub" in fset:
        return f"Bathroom {idx}"
    if "balcony" in fset:
        return f"Balcony {idx}"
    if "sofa" in fset:
        return f"Living Room {idx}"
    if "sink" in fset:
        return f"Wash Area {idx}"
    if "table" in fset:
        return f"Dining / Study {idx}"
    return f"Room {idx}"


def _border_contact_ratio(comp_mask: np.ndarray) -> float:
    """Fraction of the image perimeter that this component touches (0..1)."""
    h, w = comp_mask.shape
    touching = (
        np.count_nonzero(comp_mask[0, :]) + np.count_nonzero(comp_mask[-1, :])
        + np.count_nonzero(comp_mask[:, 0]) + np.count_nonzero(comp_mask[:, -1])
    )
    return touching / float(2 * (h + w))


def analyze_geometry(
    image_bgr: np.ndarray,
    detections: List[Dict],
    wall_mask: np.ndarray,
    pixels_per_meter: Optional[float] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Use OpenCV connected-component & contour geometry on the wall/opening mask to:
    1. Identify enclosed individual rooms and calculate pixel + real-world dimensions/areas.
    2. Identify connected spaces via Door & Window openings (spatial adjacency graph).
    """
    h, w = image_bgr.shape[:2]
    total_area = float(h * w)

    # Combine YOLO wall mask with morphological closing; fall back to OpenCV if YOLO found < 0.5% walls
    if np.count_nonzero(wall_mask) < 0.005 * total_area:
        combined_walls = _opencv_fallback_wall_mask(image_bgr)
    else:
        combined_walls = wall_mask.copy()

    # Seal small door/window gaps so enclosed rooms become distinct connected components
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed_walls = cv2.morphologyEx(combined_walls, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    seal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    sealed_walls = cv2.dilate(closed_walls, seal_kernel, iterations=1)

    # Also draw detected doors/windows on a temporary barrier mask to separate rooms cleanly
    barrier = sealed_walls.copy()
    doors = [d for d in detections if d["label"].lower() == "door"]
    windows = [d for d in detections if d["label"].lower() == "window"]
    fixtures = [d for d in detections if d["label"].lower() not in ("wall", "door", "window")]

    for op in doors + windows:
        b = op["bbox"]
        cv2.rectangle(barrier, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), 255, -1)

    free_space = cv2.bitwise_not(barrier)
    num_labels, labels_map, stats, _ = cv2.connectedComponentsWithStats(free_space, connectivity=4)

    rooms: List[Dict] = []
    room_label_ids: Dict[int, str] = {}
    room_idx = 0

    min_room_area = max(400.0, 0.005 * total_area)
    max_room_area = 0.75 * total_area  # Exclude outer background
    exterior_border_ratio = 0.10  # a free-space region touching >10% of the image border is outside the building
    # The seal dilation shrinks rooms by ~half its size per wall; grow each room back (never into walls/openings).
    grow_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    solid = barrier > 0

    for comp_id in range(1, num_labels):
        x, y, rw, rh, area = stats[comp_id]
        if area < min_room_area or area > max_room_area:
            continue
        comp_mask = (labels_map == comp_id).astype(np.uint8)
        # Skip the exterior: free space that wraps around / touches the image border
        if _border_contact_ratio(comp_mask) > exterior_border_ratio:
            continue

        # Restore the area lost to the seal dilation
        grown = cv2.dilate(comp_mask, grow_kernel, iterations=1)
        grown[solid & (comp_mask == 0)] = 0
        comp_mask = grown
        area = int(np.count_nonzero(comp_mask))
        ys, xs = np.nonzero(comp_mask)
        x, y, rw, rh = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

        room_idx += 1
        room_id = f"room_{room_idx}"
        room_label_ids[comp_id] = room_id

        # Extract simplified contour polygon
        contours, _ = cv2.findContours(comp_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygon: List[List[float]] = []
        if contours:
            largest = max(contours, key=cv2.contourArea)
            epsilon = 0.015 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            polygon = [[round(float(pt[0][0]), 1), round(float(pt[0][1]), 1)] for pt in approx]

        # Find fixtures whose center lies inside this room
        inside_fixtures: List[str] = []
        for fx in fixtures:
            fb = fx["bbox"]
            cx = int(min(w - 1, max(0, (fb["x1"] + fb["x2"]) / 2.0)))
            cy = int(min(h - 1, max(0, (fb["y1"] + fb["y2"]) / 2.0)))
            if labels_map[cy, cx] == comp_id:
                inside_fixtures.append(fx["label"])

        area_m2 = width_m = height_m = area_ft2 = None
        if pixels_per_meter and pixels_per_meter > 0:
            width_m = round(float(rw) / pixels_per_meter, 2)
            height_m = round(float(rh) / pixels_per_meter, 2)
            area_m2 = round(float(area) / (pixels_per_meter ** 2), 2)
            area_ft2 = round(area_m2 * 10.7639, 2)

        rooms.append({
            "room_id": room_id,
            "name": _infer_room_name(inside_fixtures, room_idx),
            "bbox": {"x1": float(x), "y1": float(y), "x2": float(x + rw), "y2": float(y + rh)},
            "polygon": polygon,
            "area_px": float(area),
            "width_px": float(rw),
            "height_px": float(rh),
            "area_m2": area_m2,
            "area_ft2": area_ft2,
            "width_m": width_m,
            "height_m": height_m,
            "fixtures_inside": inside_fixtures,
        })

    # Identify connected spaces via Doors & Windows
    connections: List[Dict] = []
    seen_edges = set()
    pad = 14

    for op in doors + windows:
        b = op["bbox"]
        x1 = max(0, int(b["x1"]) - pad)
        y1 = max(0, int(b["y1"]) - pad)
        x2 = min(w, int(b["x2"]) + pad)
        y2 = min(h, int(b["y2"]) + pad)

        patch = labels_map[y1:y2, x1:x2]
        unique_comps = [int(c) for c in np.unique(patch) if int(c) in room_label_ids]
        if len(unique_comps) >= 2:
            for i in range(len(unique_comps)):
                for j in range(i + 1, len(unique_comps)):
                    ra = room_label_ids[unique_comps[i]]
                    rb = room_label_ids[unique_comps[j]]
                    edge_key = tuple(sorted([ra, rb])) + (op["id"],)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        connections.append({
                            "room_a": ra,
                            "room_b": rb,
                            "via_opening_id": op["id"],
                            "opening_type": op["label"],
                        })

    return rooms, connections
