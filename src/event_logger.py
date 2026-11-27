"""
src/event_logger.py
-------------------
Logs spatial zone transition events (ZONE_ENTRY / ZONE_EXIT) to a CSV file.
"""

import csv
from datetime import datetime
from pathlib import Path
from typing import List

from src.zone_monitor import ZoneEvent

CSV_HEADER = [
    "timestamp",
    "event_type",
    "track_id",
    "class_name",
    "confidence",
    "zone_name",
]


class EventLogger:
    """Writes ZoneEvent records to a timestamped CSV file inside *log_dir*."""

    def __init__(self, log_dir: str = "event_logs", filename: str = ""):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if not filename:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"events_{stamp}.csv"

        self.log_path = self.log_dir / filename
        self.total_events = 0
        self._init_csv()

    def _init_csv(self) -> None:
        """Create the CSV file with headers if it does not already exist."""
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADER)

    def log_events(self, events: List[ZoneEvent]) -> None:
        """Append a batch of ZoneEvents to the CSV file and print them to console."""
        if not events:
            return

        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for ev in events:
                writer.writerow([
                    ev.timestamp,
                    ev.event_type,
                    ev.track_id,
                    ev.class_name,
                    f"{ev.confidence:.3f}",
                    ev.zone_name,
                ])
                self.total_events += 1
                print(
                    f"[EVENT] {ev.timestamp} | {ev.event_type:<10} | "
                    f"ID={ev.track_id} ({ev.class_name} {ev.confidence:.2f}) | "
                    f"Zone={ev.zone_name}"
                )
