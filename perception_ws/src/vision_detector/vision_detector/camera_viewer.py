"""
camera_viewer.py  –  Simple Windows-native camera preview
==========================================================
Adapted from the original ROS 2 CameraViewer node in this repo.

WHAT CHANGED vs. the original:
  - Removed: rclpy, cv_bridge, sensor_msgs  (Linux/ROS 2 only)
  - Removed: ROS topic subscription (/camera/image_raw)
  - Added:   OpenCV VideoCapture for webcam OR video-file input
  - Kept:    the same display logic (cv2.imshow)

This is a lightweight preview tool – no YOLO inference.
Use yolo_detector.py if you want object detection.

HOW TO RUN:
  # Default webcam
  python camera_viewer.py

  # Different webcam index
  python camera_viewer.py --source 1

  # Video file
  python camera_viewer.py --source path/to/video.mp4

KEYBOARD SHORTCUTS:
  q  or  ESC  → quit
"""

import argparse
import sys
import time

import cv2


def open_source(source):
    """Open an OpenCV VideoCapture; raises SystemExit on failure."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        if isinstance(source, int):
            print(
                f"\n[ERROR] Could not open webcam (index {source}).\n"
                "  • Make sure a camera is connected.\n"
                "  • Try a different index: --source 1\n"
                "  • Or use a video file:   --source path/to/video.mp4\n"
            )
        else:
            print(
                f"\n[ERROR] Could not open video source: '{source}'\n"
                "  • Check that the file path is correct.\n"
            )
        sys.exit(1)
    return cap, isinstance(source, int)


def run_viewer(source):
    """
    Display a live camera or video-file feed.
    Mirrors the original CameraViewer node's image_callback display logic.
    """
    cap, is_webcam = open_source(source)
    window_title = "Camera Viewer  –  ROS2-Vision-Perception (Windows)"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, 960, 540)

    print("[INFO] Camera viewer running. Press q or ESC to quit.\n")

    fps_start = time.time()
    frame_count = 0
    fps = 0.0

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

        ret, frame = cap.read()
        if not ret:
            if is_webcam:
                print("[WARNING] Failed to read from webcam. Retrying…")
                time.sleep(0.1)
                continue
            else:
                print("[INFO] End of video file reached.")
                break

        # FPS counter
        frame_count += 1
        if frame_count % 10 == 0:
            elapsed = time.time() - fps_start
            fps = 10.0 / elapsed if elapsed > 0 else 0.0
            fps_start = time.time()

        # Overlay FPS (matches original node's style)
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Press q / ESC to quit",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
        )

        cv2.imshow(window_title, frame)

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera viewer stopped.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simple camera preview – Windows-native (no ROS 2 required)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source", default="0",
        help="Input source: webcam index (e.g. 0) or path to a video file. Default: 0",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_viewer(source=args.source)


if __name__ == "__main__":
    main()
