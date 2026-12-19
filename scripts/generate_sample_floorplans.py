from pathlib import Path
import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_floorplans"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _draw_wall(img, pt1, pt2, thickness=12):
    cv2.line(img, pt1, pt2, (20, 20, 20), thickness)


def _draw_door_h(img, x, y, width=48, swing_up=True):
    # Clear wall gap
    cv2.rectangle(img, (x, y - 8), (x + width, y + 8), (255, 255, 255), -1)
    # Door leaf & swing arc
    if swing_up:
        cv2.line(img, (x, y), (x, y - width), (34, 150, 34), 2)
        cv2.ellipse(img, (x, y), (width, width), 0, 270, 360, (34, 150, 34), 1)
    else:
        cv2.line(img, (x, y), (x, y + width), (34, 150, 34), 2)
        cv2.ellipse(img, (x, y), (width, width), 0, 0, 90, (34, 150, 34), 1)


def _draw_door_v(img, x, y, height=48, swing_right=True):
    cv2.rectangle(img, (x - 8, y), (x + 8, y + height), (255, 255, 255), -1)
    if swing_right:
        cv2.line(img, (x, y), (x + height, y), (34, 150, 34), 2)
        cv2.ellipse(img, (x, y), (height, height), 0, 0, 90, (34, 150, 34), 1)
    else:
        cv2.line(img, (x, y), (x - height, y), (34, 150, 34), 2)
        cv2.ellipse(img, (x, y), (height, height), 0, 90, 180, (34, 150, 34), 1)


def _draw_window_h(img, x, y, width=70):
    cv2.rectangle(img, (x, y - 6), (x + width, y + 6), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y - 5), (x + width, y + 5), (30, 144, 255), 2)
    cv2.line(img, (x, y), (x + width, y), (30, 144, 255), 1)


def _draw_window_v(img, x, y, height=70):
    cv2.rectangle(img, (x - 6, y), (x + 6, y + height), (255, 255, 255), -1)
    cv2.rectangle(img, (x - 5, y), (x + 5, y + height), (30, 144, 255), 2)
    cv2.line(img, (x, y), (x, y + height), (30, 144, 255), 1)


def create_1bhk() -> Path:
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Outer boundary
    cv2.rectangle(img, (60, 60), (740, 540), (20, 20, 20), 12)
    # Interior walls
    _draw_wall(img, (420, 60), (420, 540), 10)   # Vertical split: left Living/Kitchen, right Bedroom/Bath
    _draw_wall(img, (60, 340), (420, 340), 10)   # Left split: Living (top), Kitchen (bottom)
    _draw_wall(img, (420, 360), (740, 360), 10)  # Right split: Bedroom (top), Bath (bottom)

    # Doors & Windows
    _draw_door_h(img, 200, 540, 55, swing_up=True)   # Main entrance
    _draw_door_h(img, 180, 340, 50, swing_up=False)  # Living -> Kitchen
    _draw_door_v(img, 420, 170, 50, swing_right=True) # Living -> Bedroom
    _draw_door_h(img, 540, 360, 45, swing_up=False)  # Bedroom -> Bath

    _draw_window_h(img, 160, 60, 90)
    _draw_window_h(img, 530, 60, 90)
    _draw_window_v(img, 740, 420, 60)

    out = OUT_DIR / "sample_1bhk_apartment.png"
    cv2.imwrite(str(out), img)
    return out


def create_2bhk() -> Path:
    img = np.full((700, 1000, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (940, 640), (20, 20, 20), 12)
    # Central living/hallway + rooms
    _draw_wall(img, (380, 60), (380, 640), 10)
    _draw_wall(img, (660, 60), (660, 640), 10)
    _draw_wall(img, (60, 360), (380, 360), 10)
    _draw_wall(img, (660, 350), (940, 350), 10)
    _draw_wall(img, (380, 460), (660, 460), 10)

    # Doors
    _draw_door_h(img, 490, 640, 55, swing_up=True)
    _draw_door_v(img, 380, 180, 50, swing_right=False)
    _draw_door_v(img, 380, 490, 50, swing_right=False)
    _draw_door_v(img, 660, 180, 50, swing_right=True)
    _draw_door_v(img, 660, 480, 50, swing_right=True)
    _draw_door_h(img, 480, 460, 48, swing_up=True)

    # Windows
    _draw_window_h(img, 160, 60, 90)
    _draw_window_h(img, 470, 60, 100)
    _draw_window_h(img, 750, 60, 90)
    _draw_window_v(img, 60, 470, 80)
    _draw_window_v(img, 940, 450, 80)

    out = OUT_DIR / "sample_2bhk_layout.png"
    cv2.imwrite(str(out), img)
    return out


def create_office() -> Path:
    img = np.full((600, 900, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (850, 550), (20, 20, 20), 12)
    _draw_wall(img, (320, 50), (320, 550), 10)
    _draw_wall(img, (600, 50), (600, 340), 10)
    _draw_wall(img, (320, 340), (850, 340), 10)
    _draw_wall(img, (50, 300), (320, 300), 10)

    _draw_door_h(img, 430, 550, 55, swing_up=True)
    _draw_door_h(img, 420, 340, 50, swing_up=True)
    _draw_door_h(img, 700, 340, 50, swing_up=True)
    _draw_door_v(img, 320, 140, 50, swing_right=False)
    _draw_door_v(img, 320, 410, 50, swing_right=False)

    _draw_window_h(img, 140, 50, 80)
    _draw_window_h(img, 410, 50, 90)
    _draw_window_h(img, 690, 50, 80)

    out = OUT_DIR / "sample_office_suite.png"
    cv2.imwrite(str(out), img)
    return out


if __name__ == "__main__":
    files = [create_1bhk(), create_2bhk(), create_office()]
    for f in files:
        print("Generated:", f)
