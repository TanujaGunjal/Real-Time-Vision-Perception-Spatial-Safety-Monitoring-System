# Real-Time Vision Perception & Spatial Safety Monitoring System

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)](https://docs.ultralytics.com/)
[![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-2EA44F)](https://github.com/ifzhang/ByteTrack)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?logo=windows&logoColor=white)](#)

A modular, real-time computer vision perception and spatial safety monitoring pipeline built with **YOLOv8**, **ByteTrack**, and **OpenCV**, running natively on Windows.

Originally adapted from a ROS 2 / Gazebo TurtleBot3 perception package (`perception_ws/`), this project replaces Linux-only ROS middleware with a native Python pipeline featuring persistent multi-object tracking, bounded movement trails, configurable polygonal monitoring zones, stateful entry/exit event deduplication, and timestamped CSV logging.

---

## Quick Start

```cmd
git clone https://github.com/shimmer0909/ROS2-Vision-Perception.git
cd ROS2-Vision-Perception
pip install -r requirements.txt
python yolo_detector.py
```

---

## Architecture & Processing Pipeline

```mermaid
flowchart LR
    A[Webcam / Video / Image<br/>OpenCV VideoCapture] --> B[YOLOv8 + ByteTrack<br/>src/detection.py]
    B --> C[Track History Manager<br/>src/tracking.py]
    B --> D[Spatial Zone Monitor<br/>src/zone_monitor.py]
    D -->|ZONE_ENTRY / ZONE_EXIT| E[CSV Event Logger<br/>src/event_logger.py]
    B --> F[Adaptive UI & HUD<br/>src/visualization.py]
    C --> F
    D --> F
```

| Stage | Module | Responsibility |
|---|---|---|
| **1. Capture** | [`src/detection.py`](src/detection.py) | Opens webcam, video file, or static image; validates paths; resizes frames (default `640x480`). |
| **2. Detection & Tracking** | [`src/detection.py`](src/detection.py) | Runs pretrained YOLOv8 (`yolov8n.pt`) with Ultralytics ByteTrack (`persist=True`) for persistent object IDs. |
| **3. Trajectory History** | [`src/tracking.py`](src/tracking.py) | Stores a bounded `deque` of recent bottom-center positions per track ID and prunes stale tracks. |
| **4. Spatial Zone Monitor** | [`src/zone_monitor.py`](src/zone_monitor.py) | Checks each object's bottom-center anchor against polygon zones (`cv2.pointPolygonTest`) and emits `ZONE_ENTRY` / `ZONE_EXIT` only on state changes. |
| **5. Event Logging** | [`src/event_logger.py`](src/event_logger.py) | Writes deduplicated transition events to timestamped CSV files inside `event_logs/`. |
| **6. Visualization** | [`src/visualization.py`](src/visualization.py) | Renders transparent zones, trails, per-ID bounding boxes, a compact HUD, and a non-overlapping shortcut bar. |

---

## Key Features

- **Multi-Source Input**: Live webcam (`--source 0`), video files (`.mp4`, `.avi`, `.mov`, `.mkv`), and static images (`.jpg`, `.png`, `.bmp`, `.webp`).
- **Persistent Multi-Object Tracking**: ByteTrack assigns consistent IDs across frames (`tracker_config.yaml`), paired with consistent per-ID colours and bounded movement trails.
- **Configurable Spatial Zones**: Define polygonal safety/restricted zones in `zones.json` using resolution-independent normalized (`0.0–1.0`) or pixel coordinates.
- **Stateful Event Deduplication**: Prevents per-frame spam—`ZONE_ENTRY` triggers once on entry, and `ZONE_EXIT` triggers on exit or after `exit_grace_frames` (default `10` frames) to avoid occlusion flicker.
- **Resolution-Adaptive OpenCV UI**:
  - Compact top-left telemetry HUD (status, rolling 30-frame FPS, detected/tracked counts, confidence threshold, trail/zone toggles, and latest zone event).
  - Dedicated bottom shortcut bar that scales and wraps cleanly across frame resolutions without overlapping the HUD or zones.
  - Translucent zone overlays with concise display badges (`SAFE ZONE`, `RESTRICTED`) while preserving full zone names in CSV logs.
- **Offline Unit Tests**: Core geometry, state transitions, deduplication, history limits, stale-track pruning, and CSV logging run without a webcam or model weights.

---

## Project Structure

```text
ROS2-Vision-Perception/
├── yolo_detector.py          # Main application entrypoint
├── requirements.txt          # Python dependencies (Windows)
├── tracker_config.yaml       # ByteTrack hyperparameters
├── zones.json                # Sample spatial monitoring zones
├── README.md                 # Project documentation
├── event_logs/               # Timestamped CSV event logs
├── src/
│   ├── __init__.py
│   ├── detection.py          # Source handling, YOLOv8 + ByteTrack wrapper
│   ├── tracking.py           # Bounded trail history & per-ID colour palette
│   ├── zone_monitor.py       # Polygon zone checks & entry/exit state machine
│   ├── event_logger.py       # CSV event writer
│   └── visualization.py      # Zones, trails, bounding boxes & adaptive HUD
├── tests/
│   └── test_perception.py    # Offline unit tests (unittest)
└── perception_ws/            # Legacy ROS 2 workspace (preserved for reference)
```

---

## Installation (Windows)

1. Verify **Python 3.9+** is installed and available on `PATH`:
   ```cmd
   python --version
   ```
2. Install dependencies from the repository root:
   ```cmd
   pip install -r requirements.txt
   ```
   Dependencies installed: `ultralytics`, `opencv-python`, `numpy`, `lap` (required by ByteTrack), and `PyYAML`.
   *(Pretrained `yolov8n.pt` weights (~6 MB) download automatically on first run if not already present.)*

---

## Usage

Run commands from the repository root (`ROS2-Vision-Perception`):

### Live Webcam
```cmd
python yolo_detector.py
```
Use a secondary camera:
```cmd
python yolo_detector.py --source 1
```

### Video File
```cmd
python yolo_detector.py --source "C:\path\to\video.mp4"
```

### Static Image
```cmd
python yolo_detector.py --source "C:\path\to\image.jpg"
```

### CLI Options
| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index, video file path, or image path |
| `--model` | `yolov8n.pt` | YOLOv8 weights (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, etc.) |
| `--conf` | `0.35` | Detection confidence threshold (`0.0` – `1.0`) |
| `--zones` | `zones.json` | Path to polygon zones JSON configuration |
| `--tracker` | `tracker_config.yaml` | Path to ByteTrack YAML configuration |
| `--log-dir` | `event_logs` | Output directory for CSV event logs |
| `--width` / `--height` | `640` / `480` | Frame processing resolution in pixels |
| `--history` | `30` | Maximum trail points stored per tracked object |
| `--no-display` | `False` | Run headlessly without opening an OpenCV window |
| `--max-frames` | `0` | Stop after N frames (`0` = unlimited) |

---

## Configuring Monitoring Zones (`zones.json`)

Zones are defined as polygons in `zones.json`. Normalized coordinates (`0.0` to `1.0`) scale automatically to any `--width` / `--height`; pixel coordinates are also supported:

```json
{
  "zones": [
    {
      "name": "Safety_Zone_Left",
      "color": [0, 200, 255],
      "polygon": [
        [0.05, 0.25],
        [0.42, 0.25],
        [0.42, 0.90],
        [0.05, 0.90]
      ]
    },
    {
      "name": "Restricted_Area_Right",
      "color": [0, 80, 255],
      "polygon": [
        [0.58, 0.25],
        [0.95, 0.25],
        [0.95, 0.90],
        [0.58, 0.90]
      ]
    }
  ]
}
```
- `color` uses BGR ordering (OpenCV convention).
- Zone membership is evaluated using the **bottom-center** point of each bounding box to approximate ground-plane contact.
- On screen, names containing `safe` or `restrict` render concisely as `SAFE ZONE` and `RESTRICTED`, while CSV logs record the exact configured `name`.

---

## Keyboard Controls

| Key | Action |
|---|---|
| `Q` or `ESC` | Quit and release camera/window resources |
| `P` | Pause / Resume |
| `+` or `=` | Increase confidence threshold by `0.05` |
| `-` | Decrease confidence threshold by `0.05` |
| `T` | Toggle movement trails on/off |
| `Z` | Toggle monitoring zones overlay on/off |
| `R` | Reset tracking history, ByteTrack IDs, and zone states |

---

## Event Logging (`event_logs/`)

Each session creates a timestamped CSV file (for example, `event_logs/events_20261127_102503.csv`):

```csv
timestamp,event_type,track_id,class_name,confidence,zone_name
2026-11-27 10:25:05,ZONE_ENTRY,4,bus,0.783,Safety_Zone_Left
2026-11-27 10:25:06,ZONE_EXIT,4,bus,0.858,Safety_Zone_Left
```

---

## Running Tests

Run the offline unit test suite (no webcam or YOLO weights required):

```cmd
python -m unittest discover -s tests -v
```

Covers:
- Normalized & pixel polygon membership (`Zone.contains_point`)
- `ZONE_ENTRY` and `ZONE_EXIT` state transitions
- Grace-frame exit handling for missing/occluded objects
- Event deduplication while objects remain inside a zone
- Bounded tracking history (`deque(maxlen=...)`) and stale track pruning
- CSV event log formatting and file output

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `Could not open webcam (index 0)` | Close other apps using the camera (Teams/Zoom/Browser), try `--source 1`, or pass a video file with `--source path\to\video.mp4`. |
| Low FPS on laptop CPU | Keep the default `yolov8n.pt` and `640x480` resolution, or reduce resolution via `--width 480 --height 360`. |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in the active Python environment. |

---

## Limitations & Future Improvements

- **2D Ground-Plane Approximation**: Zone checks use the 2D bounding-box bottom-center point rather than true 3D depth or camera homography calibration.
- **CPU Inference Throughput**: Larger models (`yolov8m.pt`, `yolov8l.pt`) significantly reduce FPS on CPU-only systems compared to `yolov8n.pt`.
- **Occlusion Re-Identification**: ByteTrack relies on motion and IoU matching (`track_buffer: 30`); extended occlusions may assign a new tracking ID.
- **Future Work**: Interactive mouse-drawn zone editor, per-class alert filtering (e.g., monitor `person` only), and homography-based metric distance estimation.

---

## ROS 2 Heritage & License

Adapted from [ROS2-Vision-Perception](https://github.com/shimmer0909/ROS2-Vision-Perception). The original ROS 2 / Gazebo files remain in `perception_ws/` for reference (with `perception_ws/src/vision_detector/vision_detector/yolo_detector.py` preserved as a compatibility wrapper).

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
