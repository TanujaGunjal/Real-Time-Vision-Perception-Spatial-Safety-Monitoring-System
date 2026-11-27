"""
yolo_detector.py
----------------
Real-Time Vision Perception & Spatial Safety Monitoring System.
Runs natively on Windows using YOLOv8, ByteTrack, and OpenCV.

Supports:
  - Webcam input (--source 0)
  - Video file input (--source path/to/video.mp4)
  - Static image input (--source path/to/image.jpg)
  - Persistent object tracking (ByteTrack) with movement trails
  - Configurable polygon monitoring zones (zones.json)
  - Zone entry/exit event detection and CSV logging (event_logs/)

Keyboard Controls:
  Q / ESC : Quit
  P       : Pause / Resume
  + / -   : Adjust confidence threshold (+/- 0.05)
  T       : Toggle tracking trails
  Z       : Toggle zone overlay
  R       : Reset tracking history & zone states
"""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Deque

import cv2
import numpy as np

# Ensure repo root is on sys.path even if invoked from another directory
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detection import (
    PerceptionDetector,
    is_image_source,
    load_image_source,
    open_video_source,
)
from src.event_logger import EventLogger
from src.tracking import TrackHistoryManager
from src.visualization import draw_detections, draw_hud, draw_trails, draw_zones
from src.zone_monitor import ZoneEvent, ZoneMonitor, load_zones_from_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Vision Perception & Spatial Monitoring (YOLOv8 + ByteTrack)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Input source: webcam index (e.g. 0), video file path, or image path. Default: 0",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 weights (yolov8n.pt, yolov8s.pt, yolov8m.pt, etc.). Default: yolov8n.pt",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold in (0.0, 1.0). Default: 0.35",
    )
    parser.add_argument(
        "--tracker",
        default=str(REPO_ROOT / "tracker_config.yaml"),
        help="Path to ByteTrack YAML config. Default: tracker_config.yaml",
    )
    parser.add_argument(
        "--zones",
        default=str(REPO_ROOT / "zones.json"),
        help="Path to monitoring zones JSON config. Default: zones.json",
    )
    parser.add_argument(
        "--log-dir",
        default=str(REPO_ROOT / "event_logs"),
        help="Directory for CSV event logs. Default: event_logs/",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Processing frame width in pixels. Default: 640",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Processing frame height in pixels. Default: 480",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=30,
        help="Max trail points stored per tracked object. Default: 30",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV GUI window (useful for headless video processing).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until video ends or user quits). Default: 0",
    )
    return parser.parse_args()


def render_frame(
    frame: np.ndarray,
    detections,
    history: TrackHistoryManager,
    zones,
    zone_monitor: ZoneMonitor,
    fps: float,
    conf_threshold: float,
    paused: bool,
    show_trails: bool,
    show_zones: bool,
    recent_events: Deque[ZoneEvent],
) -> np.ndarray:
    """Render all visual overlays onto a copy of *frame*."""
    canvas = frame.copy()
    if show_zones:
        draw_zones(canvas, zones, zone_monitor)
    if show_trails:
        draw_trails(canvas, detections, history)
    draw_detections(canvas, detections, zone_monitor)
    draw_hud(
        canvas,
        fps=fps,
        detected_count=len(detections),
        tracked_count=history.active_track_count(detections),
        conf_threshold=conf_threshold,
        paused=paused,
        show_trails=show_trails,
        show_zones=show_zones,
        recent_events=recent_events,
    )
    return canvas


def run_image_mode(args: argparse.Namespace) -> None:
    """Process and display a single static image."""
    image = load_image_source(args.source)
    frame = cv2.resize(image, (args.width, args.height))

    detector = PerceptionDetector(
        model_name=args.model,
        tracker_config=args.tracker,
        conf_threshold=args.conf,
    )
    zones = load_zones_from_json(args.zones)
    zone_monitor = ZoneMonitor(zones, exit_grace_frames=1)
    history = TrackHistoryManager(max_history=args.history)
    logger = EventLogger(log_dir=args.log_dir)

    t0 = time.perf_counter()
    detections = detector.detect_and_track(frame, track=False)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    fps = 1.0 / elapsed

    # Evaluate zone membership for detected objects (assign temporary index if untracked)
    for idx, det in enumerate(detections):
        if det.track_id < 0:
            det.track_id = idx + 1
    events = zone_monitor.update(detections, args.width, args.height)
    logger.log_events(events)
    recent_events: Deque[ZoneEvent] = deque(events, maxlen=5)

    display = render_frame(
        frame, detections, history, zones, zone_monitor,
        fps=fps, conf_threshold=args.conf, paused=False,
        show_trails=False, show_zones=True, recent_events=recent_events,
    )

    print(
        f"[INFO] Image processed: {len(detections)} object(s) detected, "
        f"{len(events)} zone event(s) logged to '{logger.log_path}'."
    )

    if not args.no_display:
        win = "Vision Perception & Spatial Monitor"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 720)
        cv2.imshow(win, display)
        print("[INFO] Press Q or ESC in the window to exit.")
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
        cv2.destroyAllWindows()


def run_video_mode(args: argparse.Namespace) -> None:
    """Run real-time perception loop on webcam or video file."""
    cap, is_webcam = open_video_source(args.source)
    detector = PerceptionDetector(
        model_name=args.model,
        tracker_config=args.tracker,
        conf_threshold=args.conf,
    )
    zones = load_zones_from_json(args.zones)
    zone_monitor = ZoneMonitor(zones, exit_grace_frames=10)
    history = TrackHistoryManager(max_history=args.history)
    logger = EventLogger(log_dir=args.log_dir)

    window_title = "Vision Perception & Spatial Monitor"
    if not args.no_display:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, 960, 720)

    paused = False
    show_trails = True
    show_zones = True
    frame_times: Deque[float] = deque(maxlen=30)
    recent_events: Deque[ZoneEvent] = deque(maxlen=5)
    last_display: np.ndarray | None = None
    processed_frames = 0
    last_tick = time.perf_counter()

    print("\n[INFO] Perception system running.")
    print(f"[INFO] Event log: {logger.log_path}")
    print("[INFO] Controls: Q/ESC=Quit | P=Pause | +/-=Conf | T=Trails | Z=Zones | R=Reset\n")

    try:
        while True:
            if not args.no_display:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("p"), ord("P")):
                    paused = not paused
                    print(f"[INFO] {'Paused' if paused else 'Resumed'}")
                elif key in (ord("+"), ord("=")):
                    detector.conf_threshold = min(0.95, round(detector.conf_threshold + 0.05, 2))
                    print(f"[INFO] Confidence threshold -> {detector.conf_threshold:.2f}")
                elif key in (ord("-"), ord("_")):
                    detector.conf_threshold = max(0.05, round(detector.conf_threshold - 0.05, 2))
                    print(f"[INFO] Confidence threshold -> {detector.conf_threshold:.2f}")
                elif key in (ord("t"), ord("T")):
                    show_trails = not show_trails
                    print(f"[INFO] Trails -> {'ON' if show_trails else 'OFF'}")
                elif key in (ord("z"), ord("Z")):
                    show_zones = not show_zones
                    print(f"[INFO] Zones -> {'ON' if show_zones else 'OFF'}")
                elif key in (ord("r"), ord("R")):
                    history.reset()
                    zone_monitor.reset()
                    detector.reset_tracker()
                    recent_events.clear()
                    print("[INFO] Tracking history and zone states reset.")

            if paused:
                if not args.no_display and last_display is not None:
                    cv2.imshow(window_title, last_display)
                time.sleep(0.03)
                continue

            ret, frame = cap.read()
            if not ret:
                if is_webcam:
                    print("[WARNING] Failed to read frame from webcam. Retrying...")
                    time.sleep(0.05)
                    continue
                print("[INFO] End of video stream reached.")
                break

            frame_resized = cv2.resize(frame, (args.width, args.height))

            detections = detector.detect_and_track(frame_resized, track=True)
            history.update(detections)
            events = zone_monitor.update(detections, args.width, args.height)
            if events:
                logger.log_events(events)
                recent_events.extend(events)

            now = time.perf_counter()
            frame_times.append(now - last_tick)
            last_tick = now
            avg_dt = sum(frame_times) / len(frame_times)
            fps = 1.0 / avg_dt if avg_dt > 0 else 0.0

            processed_frames += 1

            if not args.no_display:
                last_display = render_frame(
                    frame_resized,
                    detections,
                    history,
                    zones,
                    zone_monitor,
                    fps=fps,
                    conf_threshold=detector.conf_threshold,
                    paused=paused,
                    show_trails=show_trails,
                    show_zones=show_zones,
                    recent_events=recent_events,
                )
                cv2.imshow(window_title, last_display)

            if args.max_frames > 0 and processed_frames >= args.max_frames:
                print(f"[INFO] Reached --max-frames ({args.max_frames}). Stopping.")
                break
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(
            f"[INFO] Stopped after {processed_frames} frame(s). "
            f"Total zone events logged: {logger.total_events} ({logger.log_path})."
        )


def main() -> None:
    args = parse_args()
    if not (0.0 < args.conf < 1.0):
        print(f"[ERROR] --conf must be between 0.0 and 1.0 (got {args.conf})")
        sys.exit(1)

    if is_image_source(args.source):
        run_image_mode(args)
    else:
        run_video_mode(args)


if __name__ == "__main__":
    main()
