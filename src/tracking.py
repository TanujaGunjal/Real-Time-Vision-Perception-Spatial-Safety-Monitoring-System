"""
src/tracking.py
---------------
Manages bounded movement history (trails) and consistent per-ID colors
for tracked objects.
"""

from collections import deque
from typing import Deque, Dict, List, Tuple

from src.detection import TrackedObject

# Distinct BGR palette for tracked objects
_PALETTE: List[Tuple[int, int, int]] = [
    (56, 56, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (187, 212, 0),
    (255, 194, 0),
    (255, 108, 4),
    (247, 24, 110),
    (151, 157, 255),
    (134, 219, 61),
    (252, 59, 4),
]


def color_for_id(obj_id: int) -> Tuple[int, int, int]:
    """Return a consistent BGR color for a given tracking or class ID."""
    return _PALETTE[abs(obj_id) % len(_PALETTE)]


class TrackHistoryManager:
    """
    Stores a bounded history of recent bottom-center positions for each track ID.
    Automatically prunes stale tracks that have not been seen for *max_stale_frames*
    to prevent unbounded memory growth during long runs.
    """

    def __init__(self, max_history: int = 30, max_stale_frames: int = 90):
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        self.max_history = max_history
        self.max_stale_frames = max_stale_frames
        self._trails: Dict[int, Deque[Tuple[int, int]]] = {}
        self._last_seen_frame: Dict[int, int] = {}
        self._frame_index: int = 0

    def update(self, detections: List[TrackedObject]) -> None:
        """Record positions for all currently tracked objects and prune stale ones."""
        self._frame_index += 1

        for det in detections:
            if det.track_id < 0:
                continue
            if det.track_id not in self._trails:
                self._trails[det.track_id] = deque(maxlen=self.max_history)
            self._trails[det.track_id].append(det.bottom_center)
            self._last_seen_frame[det.track_id] = self._frame_index

        stale_ids = [
            tid
            for tid, last_frame in self._last_seen_frame.items()
            if (self._frame_index - last_frame) > self.max_stale_frames
        ]
        for tid in stale_ids:
            self._trails.pop(tid, None)
            self._last_seen_frame.pop(tid, None)

    def get_trail(self, track_id: int) -> List[Tuple[int, int]]:
        """Return recent points for *track_id* as a list."""
        trail = self._trails.get(track_id)
        return list(trail) if trail is not None else []

    def get_all_trails(self) -> Dict[int, List[Tuple[int, int]]]:
        """Return a snapshot of all active trails."""
        return {tid: list(pts) for tid, pts in self._trails.items()}

    def active_track_count(self, detections: List[TrackedObject]) -> int:
        """Count detections in the current frame that have a valid tracking ID."""
        return sum(1 for det in detections if det.track_id >= 0)

    def reset(self) -> None:
        """Clear all stored trails and frame counters."""
        self._trails.clear()
        self._last_seen_frame.clear()
        self._frame_index = 0
