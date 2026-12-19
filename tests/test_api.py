import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "healthy"


def test_analyze_rejects_bad_image():
    r = client.post("/analyze", files={"file": ("x.png", b"not-an-image", "image/png")})
    assert r.status_code == 400


def test_analyze_sample():
    sample = Path(__file__).resolve().parent.parent / "sample_floorplans" / "sample_2bhk_layout.png"
    r = client.post("/analyze", files={"file": (sample.name, sample.read_bytes(), "image/png")},
                    data={"pixels_per_meter": "40"})
    assert r.status_code == 200
    assert {"walls", "doors", "windows", "fixtures", "rooms", "connections", "summary"} <= r.json().keys()
