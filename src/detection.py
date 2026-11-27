"""
src/detection.py
----------------
Handles YOLOv8 model loading, input source opening (webcam, video file, or image),
and running detection + ByteTrack tracking per frame.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


@dataclass
class TrackedObject:
    """Represents a single detected (and optionally tracked) object in a frame."""
    track_id: int          # -1 if tracker did not assign an ID
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)

    @property
    def bottom_center(self) -> Tuple[int, int]:
        """Bottom-center point of the bounding box (used for ground-plane zone checks)."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)


def is_image_source(source: Union[str, int]) -> bool:
    """Return True if *source* points to a static image file."""
    if isinstance(source, int):
        return False
    return Path(str(source)).suffix.lower() in IMAGE_EXTENSIONS


def open_video_source(source: Union[str, int]) -> Tuple[cv2.VideoCapture, bool]:
    """
    Open an OpenCV VideoCapture for a webcam index or video file path.
    Returns (cap, is_webcam) or exits with a clear message on error.
    """
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")):
        if not Path(source).exists():
            print(
                f"\n[ERROR] Video file not found: '{source}'\n"
                "  • Check that the file path is correct.\n"
                "  • Or use webcam: --source 0\n"
            )
            sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        if isinstance(source, int):
            print(
                f"\n[ERROR] Could not open webcam (index {source}).\n"
                "  • Make sure a camera is connected and not used by another app.\n"
                "  • Try a different index: --source 1\n"
                "  • Or use a video/image file: --source path/to/video.mp4\n"
            )
        else:
            print(
                f"\n[ERROR] Could not open video source: '{source}'\n"
                "  • Supported video formats: .mp4, .avi, .mov, .mkv\n"
            )
        sys.exit(1)

    return cap, isinstance(source, int)


def load_image_source(source: str) -> np.ndarray:
    """Load a static image file from disk, or exit with a clear error."""
    path = Path(source)
    if not path.exists():
        print(f"\n[ERROR] Image file not found: '{source}'\n")
        sys.exit(1)

    image = cv2.imread(str(path))
    if image is None:
        print(f"\n[ERROR] Failed to decode image file: '{source}'\n")
        sys.exit(1)
    return image


def resolve_model_path(model_name: str) -> str:
    """
    Prefer an existing local weights file (including in the legacy ROS package folder)
    before letting Ultralytics download weights to the current directory.
    """
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)

    legacy_path = (
        Path(__file__).resolve().parent.parent
        / "perception_ws"
        / "src"
        / "vision_detector"
        / "vision_detector"
        / model_name
    )
    if legacy_path.exists():
        return str(legacy_path)

    return model_name


def load_yolo_model(model_name: str) -> YOLO:
    """Load a pretrained YOLOv8 model (auto-downloads on first use if missing)."""
    resolved = resolve_model_path(model_name)
    print(f"[INFO] Loading YOLOv8 model: {resolved}")
    try:
        model = YOLO(resolved)
        print(f"[INFO] Model loaded ({len(model.names)} classes).")
        return model
    except Exception as exc:
        print(
            f"\n[ERROR] Could not load model '{model_name}':\n  {exc}\n"
            "  Ensure ultralytics is installed: pip install -r requirements.txt\n"
        )
        sys.exit(1)


class PerceptionDetector:
    """Wraps YOLOv8 detection and Ultralytics ByteTrack tracking."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        tracker_config: str = "tracker_config.yaml",
        conf_threshold: float = 0.35,
    ):
        self.model = load_yolo_model(model_name)
        self.tracker_config = tracker_config
        self.conf_threshold = conf_threshold

    def detect_and_track(
        self, frame: np.ndarray, track: bool = True
    ) -> List[TrackedObject]:
        """
        Run YOLOv8 on *frame*.
        When *track* is True, uses Ultralytics ByteTrack with persistent IDs.
        When *track* is False (e.g., static single image), runs plain inference.
        """
        if track:
            tracker_arg = (
                self.tracker_config
                if Path(self.tracker_config).exists()
                else "bytetrack.yaml"
            )
            results = self.model.track(
                frame,
                persist=True,
                tracker=tracker_arg,
                conf=self.conf_threshold,
                verbose=False,
            )
        else:
            results = self.model(
                frame,
                conf=self.conf_threshold,
                verbose=False,
            )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)
        conf_list = boxes.conf.cpu().numpy().astype(float)

        if boxes.id is not None:
            id_list = boxes.id.cpu().numpy().astype(int)
        else:
            id_list = [-1] * len(xyxy_list)

        detections: List[TrackedObject] = []
        for (x1, y1, x2, y2), cls_id, conf, track_id in zip(
            xyxy_list, cls_list, conf_list, id_list
        ):
            class_name = self.model.names.get(int(cls_id), str(cls_id))
            detections.append(
                TrackedObject(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    class_name=class_name,
                    confidence=float(conf),
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                )
            )
        return detections

    def reset_tracker(self) -> None:
        """Reset internal ByteTrack state so new IDs start fresh."""
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                for tracker in self.model.predictor.trackers:
                    if hasattr(tracker, "reset"):
                        tracker.reset()
