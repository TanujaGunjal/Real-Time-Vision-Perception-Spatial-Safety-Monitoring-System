"""
Compatibility wrapper for the legacy ROS2 package path.
Delegates execution to the root yolo_detector.py entrypoint.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from yolo_detector import main


if __name__ == "__main__":
    main()
