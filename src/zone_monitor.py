"""
src/zone_monitor.py
-------------------
Spatial zone monitoring using polygon regions.
Detects ZONE_ENTRY and ZONE_EXIT transitions using each object's bottom-center
bounding-box point and prevents duplicate events while an object remains inside.
"""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from src.detection import TrackedObject


@dataclass
class Zone:
    """A named polygonal monitoring region."""
    name: str
    polygon: List[Tuple[float, float]]
    color: Tuple[int, int, int] = (0, 200, 255)  # BGR

    def is_normalized(self) -> bool:
        """Return True if all polygon coordinates are in [0.0, 1.0]."""
        return all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in self.polygon)

    def get_pixel_polygon(self, frame_width: int, frame_height: int) -> np.ndarray:
        """Convert polygon coordinates to an int32 array of pixel coordinates."""
        if self.is_normalized():
            pts = [
                (int(round(x * frame_width)), int(round(y * frame_height)))
                for x, y in self.polygon
            ]
        else:
            pts = [(int(round(x)), int(round(y))) for x, y in self.polygon]
        return np.array(pts, dtype=np.int32)

    def contains_point(
        self, point: Tuple[int, int], frame_width: int, frame_height: int
    ) -> bool:
        """Return True if *point* (x, y) lies inside or on the edge of this zone."""
        poly = self.get_pixel_polygon(frame_width, frame_height)
        if len(poly) < 3:
            return False
        result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False)
        return result >= 0


@dataclass
class ZoneEvent:
    """Represents a spatial zone transition event."""
    timestamp: str
    event_type: str      # "ZONE_ENTRY" or "ZONE_EXIT"
    track_id: int
    class_name: str
    confidence: float
    zone_name: str


def load_zones_from_json(json_path: str) -> List[Zone]:
    """
    Load monitoring zones from a JSON file.
    Returns an empty list if the file is missing or malformed.
    """
    path = Path(json_path)
    if not path.exists():
        print(f"[WARNING] Zones config '{json_path}' not found. Zone monitoring disabled.")
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        zones: List[Zone] = []
        for item in data.get("zones", []):
            name = str(item["name"])
            raw_poly = item["polygon"]
            if len(raw_poly) < 3:
                print(f"[WARNING] Skipping zone '{name}': polygon needs >= 3 points.")
                continue
            polygon = [(float(p[0]), float(p[1])) for p in raw_poly]
            raw_color = item.get("color", [0, 200, 255])
            color = (int(raw_color[0]), int(raw_color[1]), int(raw_color[2]))
            zones.append(Zone(name=name, polygon=polygon, color=color))
        print(f"[INFO] Loaded {len(zones)} monitoring zone(s) from '{json_path}'.")
        return zones
    except Exception as exc:
        print(f"[WARNING] Failed to parse '{json_path}': {exc}. Zone monitoring disabled.")
        return []


class ZoneMonitor:
    """
    Tracks per-object zone membership and emits ZONE_ENTRY / ZONE_EXIT events
    only when an object's state changes.
    """

    def __init__(self, zones: List[Zone], exit_grace_frames: int = 10):
        self.zones = zones
        self.exit_grace_frames = max(1, exit_grace_frames)
        # zone_name -> set of track_ids currently considered inside
        self._inside_ids: Dict[str, Set[int]] = {z.name: set() for z in zones}
        # (zone_name, track_id) -> consecutive frames missing from detections
        self._missing_counts: Dict[Tuple[str, int], int] = {}
        # track_id -> (class_name, confidence) for generating clean exit events
        self._last_info: Dict[int, Tuple[str, float]] = {}

    def update(
        self,
        detections: List[TrackedObject],
        frame_width: int,
        frame_height: int,
        timestamp: Optional[str] = None,
    ) -> List[ZoneEvent]:
        """
        Evaluate all tracked objects against all configured zones.
        Returns only new ZONE_ENTRY / ZONE_EXIT events for this frame.
        """
        if not self.zones:
            return []

        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        events: List[ZoneEvent] = []

        # Map valid tracked detections in this frame
        tracked_by_id: Dict[int, TrackedObject] = {}
        for det in detections:
            if det.track_id >= 0:
                tracked_by_id[det.track_id] = det
                self._last_info[det.track_id] = (det.class_name, det.confidence)

        for zone in self.zones:
            inside_set = self._inside_ids.setdefault(zone.name, set())

            # 1. Check objects currently detected in this frame
            for tid, det in tracked_by_id.items():
                is_inside = zone.contains_point(
                    det.bottom_center, frame_width, frame_height
                )
                was_inside = tid in inside_set

                if is_inside and not was_inside:
                    inside_set.add(tid)
                    self._missing_counts.pop((zone.name, tid), None)
                    events.append(
                        ZoneEvent(
                            timestamp=ts,
                            event_type="ZONE_ENTRY",
                            track_id=tid,
                            class_name=det.class_name,
                            confidence=det.confidence,
                            zone_name=zone.name,
                        )
                    )
                elif is_inside and was_inside:
                    # Still inside: reset missing counter, emit no duplicate event
                    self._missing_counts.pop((zone.name, tid), None)
                elif not is_inside and was_inside:
                    # Explicitly moved outside the zone
                    inside_set.remove(tid)
                    self._missing_counts.pop((zone.name, tid), None)
                    events.append(
                        ZoneEvent(
                            timestamp=ts,
                            event_type="ZONE_EXIT",
                            track_id=tid,
                            class_name=det.class_name,
                            confidence=det.confidence,
                            zone_name=zone.name,
                        )
                    )

            # 2. Check objects that were inside but are absent from this frame
            absent_ids = [tid for tid in inside_set if tid not in tracked_by_id]
            for tid in absent_ids:
                key = (zone.name, tid)
                self._missing_counts[key] = self._missing_counts.get(key, 0) + 1
                if self._missing_counts[key] >= self.exit_grace_frames:
                    inside_set.remove(tid)
                    self._missing_counts.pop(key, None)
                    cls_name, conf = self._last_info.get(tid, ("unknown", 0.0))
                    events.append(
                        ZoneEvent(
                            timestamp=ts,
                            event_type="ZONE_EXIT",
                            track_id=tid,
                            class_name=cls_name,
                            confidence=conf,
                            zone_name=zone.name,
                        )
                    )

        return events

    def get_active_zone_counts(self) -> Dict[str, int]:
        """Return {zone_name: count_of_objects_currently_inside}."""
        return {name: len(ids) for name, ids in self._inside_ids.items()}

    def is_object_in_any_zone(self, track_id: int) -> bool:
        """Return True if *track_id* is currently inside at least one zone."""
        return any(track_id in ids for ids in self._inside_ids.values())

    def reset(self) -> None:
        """Reset all zone occupancy states."""
        for ids in self._inside_ids.values():
            ids.clear()
        self._missing_counts.clear()
        self._last_info.clear()
