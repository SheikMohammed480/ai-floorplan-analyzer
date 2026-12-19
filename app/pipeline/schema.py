from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectedObject(BaseModel):
    id: str
    label: str
    confidence: float
    bbox: BoundingBox
    polygon: Optional[List[List[float]]] = None
    width_px: float
    height_px: float
    width_m: Optional[float] = None
    height_m: Optional[float] = None


class RoomInfo(BaseModel):
    room_id: str
    name: str
    bbox: BoundingBox
    polygon: List[List[float]]
    area_px: float
    width_px: float
    height_px: float
    area_m2: Optional[float] = None
    area_ft2: Optional[float] = None
    width_m: Optional[float] = None
    height_m: Optional[float] = None
    fixtures_inside: List[str] = Field(default_factory=list)


class SpaceConnection(BaseModel):
    room_a: str
    room_b: str
    via_opening_id: str
    opening_type: str  # "Door" or "Window"


class ScaleInfo(BaseModel):
    pixels_per_meter: Optional[float] = None
    unit: str = "pixels"


class FloorplanAnalysisResult(BaseModel):
    analysis_id: str
    filename: str
    image_width: int
    image_height: int
    scale: ScaleInfo
    summary: Dict[str, Any]
    walls: List[DetectedObject]
    doors: List[DetectedObject]
    windows: List[DetectedObject]
    fixtures: List[DetectedObject]
    rooms: List[RoomInfo]
    connections: List[SpaceConnection]
    annotated_image_url: str
