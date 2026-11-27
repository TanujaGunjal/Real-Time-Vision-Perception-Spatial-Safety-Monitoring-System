"""
tests/test_perception.py
------------------------
Lightweight unit tests for core spatial monitoring, event deduplication,
tracking history limits, and CSV event logging.
Runs completely offline without a webcam or YOLO model download.
"""

import csv
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection import TrackedObject
from src.event_logger import CSV_HEADER, EventLogger
from src.tracking import TrackHistoryManager
from src.zone_monitor import Zone, ZoneMonitor


def make_obj(track_id: int, cx: int, y2: int, cls_name: str = "person") -> TrackedObject:
    """Helper to create a TrackedObject whose bottom_center is (cx, y2)."""
    return TrackedObject(
        track_id=track_id,
        class_id=0,
        class_name=cls_name,
        confidence=0.9,
        bbox=(cx - 20, y2 - 60, cx + 20, y2),
    )


class TestZoneMembership(unittest.TestCase):
    def test_normalized_polygon_contains_point(self):
        # Covers x in [64, 320], y in [48, 240] on a 640x480 frame
        zone = Zone(
            name="TestZone",
            polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)],
        )
        self.assertTrue(zone.contains_point((200, 150), 640, 480))
        self.assertFalse(zone.contains_point((500, 400), 640, 480))
        # Boundary point
        self.assertTrue(zone.contains_point((64, 48), 640, 480))

    def test_pixel_polygon_contains_point(self):
        zone = Zone(
            name="PixelZone",
            polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        )
        self.assertTrue(zone.contains_point((200, 200), 640, 480))
        self.assertFalse(zone.contains_point((50, 50), 640, 480))


class TestZoneMonitorEvents(unittest.TestCase):
    def setUp(self):
        self.zone = Zone(
            name="Restricted",
            polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        )
        self.monitor = ZoneMonitor([self.zone], exit_grace_frames=2)

    def test_zone_entry_and_deduplication(self):
        # Frame 1: outside
        ev1 = self.monitor.update([make_obj(1, 50, 50)], 640, 480, timestamp="t1")
        self.assertEqual(ev1, [])

        # Frame 2: enters zone -> ZONE_ENTRY
        ev2 = self.monitor.update([make_obj(1, 200, 200)], 640, 480, timestamp="t2")
        self.assertEqual(len(ev2), 1)
        self.assertEqual(ev2[0].event_type, "ZONE_ENTRY")
        self.assertEqual(ev2[0].track_id, 1)
        self.assertEqual(ev2[0].zone_name, "Restricted")

        # Frame 3 & 4: remains inside -> no duplicate events
        ev3 = self.monitor.update([make_obj(1, 210, 210)], 640, 480, timestamp="t3")
        ev4 = self.monitor.update([make_obj(1, 220, 220)], 640, 480, timestamp="t4")
        self.assertEqual(ev3, [])
        self.assertEqual(ev4, [])

    def test_zone_exit_on_movement_outside(self):
        self.monitor.update([make_obj(1, 200, 200)], 640, 480, timestamp="t1")
        ev_exit = self.monitor.update([make_obj(1, 400, 400)], 640, 480, timestamp="t2")
        self.assertEqual(len(ev_exit), 1)
        self.assertEqual(ev_exit[0].event_type, "ZONE_EXIT")
        self.assertEqual(ev_exit[0].track_id, 1)

    def test_zone_exit_after_grace_frames_when_missing(self):
        self.monitor.update([make_obj(2, 200, 200)], 640, 480, timestamp="t1")
        # Absent 1 frame (< grace=2): no exit yet
        self.assertEqual(self.monitor.update([], 640, 480, timestamp="t2"), [])
        # Absent 2nd frame (== grace=2): ZONE_EXIT emitted
        ev_exit = self.monitor.update([], 640, 480, timestamp="t3")
        self.assertEqual(len(ev_exit), 1)
        self.assertEqual(ev_exit[0].event_type, "ZONE_EXIT")
        self.assertEqual(ev_exit[0].track_id, 2)


class TestTrackHistoryManager(unittest.TestCase):
    def test_bounded_history_length(self):
        mgr = TrackHistoryManager(max_history=5, max_stale_frames=50)
        for i in range(12):
            mgr.update([make_obj(10, 100 + i, 200)])
        trail = mgr.get_trail(10)
        self.assertEqual(len(trail), 5)
        self.assertEqual(trail[0], (107, 200))
        self.assertEqual(trail[-1], (111, 200))

    def test_stale_track_pruning(self):
        mgr = TrackHistoryManager(max_history=10, max_stale_frames=3)
        mgr.update([make_obj(99, 100, 200)])
        self.assertEqual(len(mgr.get_trail(99)), 1)
        for _ in range(4):
            mgr.update([])
        self.assertEqual(mgr.get_trail(99), [])


class TestEventLogger(unittest.TestCase):
    def test_csv_logging(self):
        zone = Zone("Gate", [(0, 0), (100, 0), (100, 100), (0, 100)])
        monitor = ZoneMonitor([zone])
        events = monitor.update([make_obj(7, 50, 50, "car")], 640, 480, timestamp="2026-01-01 12:00:00")

        with tempfile.TemporaryDirectory() as tmpdir:
            logger = EventLogger(log_dir=tmpdir, filename="test_events.csv")
            logger.log_events(events)

            with logger.log_path.open("r", encoding="utf-8") as f:
                rows = list(csv.reader(f))

            self.assertEqual(rows[0], CSV_HEADER)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][1], "ZONE_ENTRY")
            self.assertEqual(rows[1][2], "7")
            self.assertEqual(rows[1][3], "car")
            self.assertEqual(rows[1][5], "Gate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
