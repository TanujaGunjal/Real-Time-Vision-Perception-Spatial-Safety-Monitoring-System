"""
src/visualization.py
--------------------
Renders bounding boxes, tracking IDs, movement trails, monitoring zones,
and a clean, resolution-adaptive HUD onto OpenCV frames.
"""

from collections import deque
from typing import Deque, List, Tuple

import cv2
import numpy as np

from src.detection import TrackedObject
from src.tracking import TrackHistoryManager, color_for_id
from src.zone_monitor import Zone, ZoneEvent, ZoneMonitor

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Muted, professional UI colors (BGR)
_HUD_BG = (24, 24, 28)
_TEXT_PRIMARY = (235, 235, 240)
_TEXT_MUTED = (180, 185, 195)
_STATUS_RUN = (110, 210, 130)
_STATUS_PAUSE = (80, 190, 245)
_ACCENT_WARN = (85, 145, 245)
_ZONE_IDLE_FALLBACK = (180, 160, 70)
_ZONE_ACTIVE = (70, 90, 235)


def _ui_scale(frame_w: int, frame_h: int) -> float:
    """Compute a clean font scale adapted to the frame dimensions."""
    base = min(frame_w, frame_h)
    return max(0.36, min(0.62, base / 960.0))


def _format_zone_label(zone_name: str) -> str:
    """Return a concise display label while keeping *zone_name* unchanged internally."""
    lower = zone_name.lower()
    if "restrict" in lower:
        return "RESTRICTED"
    if "safe" in lower:
        return "SAFE ZONE"
    cleaned = zone_name.replace("_", " ").strip().upper()
    return cleaned if len(cleaned) <= 16 else cleaned[:15] + "."


def _draw_pill_text(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    scale: float,
    fg_color: Tuple[int, int, int],
    bg_color: Tuple[int, int, int],
    alpha: float = 0.65,
    pad_x: int = 5,
    pad_y: int = 3,
) -> Tuple[int, int]:
    """Draw *text* inside a compact translucent pill; return (width, height)."""
    h, w = frame.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, 1)
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    x = max(0, min(origin[0], w - box_w))
    y = max(0, min(origin[1], h - box_h))

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), bg_color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)

    cv2.putText(
        frame,
        text,
        (x + pad_x, y + pad_y + th),
        _FONT,
        scale,
        fg_color,
        1,
        cv2.LINE_AA,
    )
    return box_w, box_h


def draw_zones(
    frame: np.ndarray,
    zones: List[Zone],
    zone_monitor: ZoneMonitor,
    alpha: float = 0.11,
) -> None:
    """Draw subtle, transparent monitoring zones and short pill labels."""
    if not zones:
        return

    h, w = frame.shape[:2]
    scale = _ui_scale(w, h) * 0.9
    counts = zone_monitor.get_active_zone_counts()

    for zone in zones:
        poly = zone.get_pixel_polygon(w, h)
        if len(poly) < 3:
            continue

        count = counts.get(zone.name, 0)
        occupied = count > 0
        color = _ZONE_ACTIVE if occupied else zone.color
        zone_alpha = min(0.18, alpha + 0.06) if occupied else alpha

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, zone_alpha, frame, 1.0 - zone_alpha, 0, dst=frame)
        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=1 if not occupied else 2, lineType=cv2.LINE_AA)

        short_name = _format_zone_label(zone.name)
        label = f"{short_name} ({count})" if occupied else short_name

        label_x = int(poly[:, 0].min()) + 6
        label_y = int(poly[:, 1].min()) + 6
        _draw_pill_text(
            frame,
            label,
            (label_x, label_y),
            scale=scale,
            fg_color=_TEXT_PRIMARY,
            bg_color=_HUD_BG,
            alpha=0.60,
            pad_x=5,
            pad_y=3,
        )


def draw_trails(
    frame: np.ndarray,
    detections: List[TrackedObject],
    history: TrackHistoryManager,
) -> None:
    """Draw subtle movement trails for currently tracked objects."""
    h, w = frame.shape[:2]
    max_thick = 2 if min(w, h) >= 480 else 1

    overlay = frame.copy()
    has_lines = False
    for det in detections:
        if det.track_id < 0:
            continue
        pts = history.get_trail(det.track_id)
        if len(pts) < 2:
            continue

        color = color_for_id(det.track_id)
        for i in range(1, len(pts)):
            thickness = 1 if i < len(pts) // 2 else max_thick
            cv2.line(overlay, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
            has_lines = True

    if has_lines:
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)


def draw_detections(
    frame: np.ndarray,
    detections: List[TrackedObject],
    zone_monitor: ZoneMonitor,
) -> None:
    """Draw crisp bounding boxes, compact labels, and bottom-center anchor dots."""
    h, w = frame.shape[:2]
    scale = _ui_scale(w, h) * 0.92
    anchor_r = max(3, int(round(min(w, h) / 140.0)))

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color_key = det.track_id if det.track_id >= 0 else det.class_id
        color = color_for_id(color_key)

        in_zone = det.track_id >= 0 and zone_monitor.is_object_in_any_zone(det.track_id)
        box_thickness = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)

        bx, by = det.bottom_center
        bx = max(0, min(bx, w - 1))
        by = max(0, min(by, h - 1))
        cv2.circle(frame, (bx, by), anchor_r, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), anchor_r, _HUD_BG, 1, cv2.LINE_AA)

        id_prefix = f"#{det.track_id} " if det.track_id >= 0 else ""
        text = f"{id_prefix}{det.class_name} {det.confidence:.2f}"
        if in_zone:
            text += " *"

        (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, 1)
        pill_w = tw + 8
        pill_h = th + baseline + 6
        label_x = max(0, min(x1, w - pill_w))
        label_y = y1 - pill_h if (y1 - pill_h) >= 0 else min(y1 + 2, h - pill_h)

        cv2.rectangle(
            frame,
            (label_x, label_y),
            (label_x + pill_w, label_y + pill_h),
            color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (label_x + 4, label_y + th + 3),
            _FONT,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def _draw_footer_controls(frame: np.ndarray, scale: float) -> int:
    """
    Draw a full-width, non-overlapping bottom bar with keyboard shortcuts.
    Returns the height of the footer bar in pixels.
    """
    h, w = frame.shape[:2]
    ctrl_scale = max(0.34, scale * 0.82)
    full_hint = "Q/ESC: Quit   P: Pause   +/-: Conf   T: Trails   Z: Zones   R: Reset"
    short_hint = "Q:Quit  P:Pause  +/-:Conf  T:Trails  Z:Zones  R:Reset"

    (tw, th), baseline = cv2.getTextSize(full_hint, _FONT, ctrl_scale, 1)
    hint = full_hint if tw <= (w - 20) else short_hint
    (tw, th), baseline = cv2.getTextSize(hint, _FONT, ctrl_scale, 1)

    if tw > (w - 16):
        # Two compact lines for very narrow frames
        lines = ["Q:Quit  P:Pause  +/-:Conf", "T:Trails  Z:Zones  R:Reset"]
    else:
        lines = [hint]

    line_h = th + baseline + 6
    bar_h = len(lines) * line_h + 6
    y_top = max(0, h - bar_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_top), (w, h), _HUD_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)

    y = y_top + 4 + th
    for line in lines:
        cv2.putText(
            frame, line, (10, y),
            _FONT, ctrl_scale, _TEXT_MUTED, 1, cv2.LINE_AA,
        )
        y += line_h

    return bar_h


def draw_hud(
    frame: np.ndarray,
    fps: float,
    detected_count: int,
    tracked_count: int,
    conf_threshold: float,
    paused: bool,
    show_trails: bool,
    show_zones: bool,
    recent_events: Deque[ZoneEvent],
) -> None:
    """Draw a compact, resolution-adaptive HUD and bottom controls bar."""
    h, w = frame.shape[:2]
    scale = _ui_scale(w, h)

    footer_h = _draw_footer_controls(frame, scale)

    status = "PAUSED" if paused else "RUNNING"
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        (f"{status}  |  FPS {fps:.1f}", _STATUS_PAUSE if paused else _STATUS_RUN),
        (
            f"Det {detected_count}  |  Trk {tracked_count}  |  Conf {conf_threshold:.2f}",
            _TEXT_PRIMARY,
        ),
        (
            f"Trails {'ON' if show_trails else 'OFF'}  |  Zones {'ON' if show_zones else 'OFF'}",
            _TEXT_MUTED,
        ),
    ]

    if recent_events:
        ev = recent_events[-1]
        ev_type = "ENTRY" if ev.event_type == "ZONE_ENTRY" else "EXIT"
        ev_zone = _format_zone_label(ev.zone_name)
        lines.append((f"Event: {ev_type} #{ev.track_id} -> {ev_zone}", _ACCENT_WARN))

    # Measure text dynamically so the panel fits tightly and never overflows
    pad_x = 10
    pad_y = 8
    max_tw = 0
    sample_h = 12
    for text, _ in lines:
        (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, 1)
        max_tw = max(max_tw, tw)
        sample_h = th + baseline

    line_step = sample_h + 6
    panel_w = min(max_tw + pad_x * 2, w - 16)
    panel_h = min(pad_y * 2 + len(lines) * line_step - 4, max(40, h - footer_h - 16))

    x0, y0 = 8, 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), _HUD_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (65, 68, 78), 1)

    y = y0 + pad_y + sample_h - 2
    for text, color in lines:
        if y > y0 + panel_h - 4:
            break
        cv2.putText(
            frame, text, (x0 + pad_x, y),
            _FONT, scale, color, 1, cv2.LINE_AA,
        )
        y += line_step
