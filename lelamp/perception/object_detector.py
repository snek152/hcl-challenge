"""
lelamp/perception/object_detector.py
──────────────────────────────────────
YOLOv8-backed object detector.

The model is loaded lazily on the first ``detect`` call and cached for the
process lifetime.  When ``ultralytics`` is not installed the module degrades
gracefully: ``detect`` logs a one-time warning and returns an empty list.

Frame-position grid
-------------------
The frame is divided into a 3×3 grid:

    upper-left  |  upper-center  |  upper-right
    ─────────────────────────────────────────────
    left        |  center        |  right
    ─────────────────────────────────────────────
    lower-left  |  lower-center  |  lower-right

Depth zone
----------
Estimated from the bounding-box area relative to the full frame area:
    ≥ 15 %  → "near"
    5–15 %  → "mid"
    < 5 %   → "far"
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional ultralytics import ───────────────────────────────────────────────
try:
    from ultralytics import YOLO  # type: ignore

    _ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None  # type: ignore
    _ULTRALYTICS_AVAILABLE = False
    logger.warning(
        "ObjectDetector: ultralytics is not installed. "
        "Object detection is disabled — install with: pip install ultralytics"
    )

# ── Frame-position grid ───────────────────────────────────────────────────────
_GRID_COLS = ("left", "center", "right")
_GRID_ROWS = ("upper", "", "lower")  # middle row has no row prefix


def _frame_position(cx_norm: float, cy_norm: float) -> str:
    """Map normalised centre coordinates (0–1) to a grid position label."""
    col_idx = min(int(cx_norm * 3), 2)
    row_idx = min(int(cy_norm * 3), 2)

    row_prefix = _GRID_ROWS[row_idx]
    col_label = _GRID_COLS[col_idx]

    if row_prefix:
        return f"{row_prefix}-{col_label}"
    return col_label  # middle row: "left", "center", "right"


def _depth_zone(bbox_area: float, frame_area: float) -> str:
    """Estimate depth from relative bounding-box area."""
    if frame_area <= 0:
        return "far"
    ratio = bbox_area / frame_area
    if ratio >= 0.15:
        return "near"
    if ratio >= 0.05:
        return "mid"
    return "far"


# ── Data type ─────────────────────────────────────────────────────────────────


@dataclass
class ObjectDetection:
    """A single detected object from a YOLO inference pass."""

    object_id: str                          # uuid4 string
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]    # (x1, y1, x2, y2) pixels
    frame_position: str                     # e.g. "upper-left", "center"
    depth_zone: str                         # "near" | "mid" | "far"
    scene_description: str                  # natural language summary
    timestamp: float


# ── Detector ──────────────────────────────────────────────────────────────────


class ObjectDetector:
    """Wrapper around a YOLOv8 model for single-frame object detection.

    Parameters
    ----------
    model_name:
        YOLOv8 weight file or path (e.g. ``"yolov8n.pt"``).  Downloaded
        automatically by ultralytics on first use if not cached locally.
    confidence_threshold:
        Minimum YOLO confidence to accept a detection (default 0.5).

    Thread safety
    -------------
    ``detect`` is synchronous and thread-safe after the model is loaded.
    The model load itself is protected by a flag so it happens only once.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
    ) -> None:
        self._model_name = model_name
        self._confidence_threshold = confidence_threshold
        self._model: Any = None
        self._model_loaded = False
        self._warned_missing = False

    # ── Lazy model loading ────────────────────────────────────────────────────

    def _ensure_model(self) -> bool:
        """Load the YOLO model if not already loaded.

        Returns True on success, False if ultralytics is unavailable.
        """
        if not _ULTRALYTICS_AVAILABLE:
            if not self._warned_missing:
                logger.warning(
                    "ObjectDetector: ultralytics unavailable — returning empty detections"
                )
                self._warned_missing = True
            return False

        if not self._model_loaded:
            try:
                self._model = YOLO(self._model_name)
                self._model_loaded = True
                logger.info(
                    "ObjectDetector: loaded model %r (conf=%.2f)",
                    self._model_name,
                    self._confidence_threshold,
                )
            except Exception:
                logger.exception(
                    "ObjectDetector: failed to load model %r", self._model_name
                )
                return False

        return True

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[ObjectDetection]:
        """Run YOLOv8 inference on *frame* and return per-object detections.

        Parameters
        ----------
        frame:
            BGR image as returned by OpenCV (H×W×3, uint8).

        Returns
        -------
        list[ObjectDetection]
            One entry per detection above ``confidence_threshold``.
            Empty list when ultralytics is unavailable or no objects found.
        """
        if not self._ensure_model():
            return []

        h, w = frame.shape[:2]
        frame_area = float(h * w)
        ts = time.time()

        try:
            results = self._model(
                frame,
                conf=self._confidence_threshold,
                verbose=False,
            )
        except Exception:
            logger.exception("ObjectDetector: inference error")
            return []

        detections: list[ObjectDetection] = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                # Coordinates
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = (
                    result.names[cls_id]
                    if result.names and cls_id in result.names
                    else str(cls_id)
                )

                # Spatial metadata
                cx_norm = ((x1 + x2) / 2.0) / w
                cy_norm = ((y1 + y2) / 2.0) / h
                position = _frame_position(cx_norm, cy_norm)

                bbox_area = float((x2 - x1) * (y2 - y1))
                zone = _depth_zone(bbox_area, frame_area)

                description = (
                    f"a {class_name} on the {position} of the scene, {zone} distance"
                )

                detections.append(
                    ObjectDetection(
                        object_id=str(uuid.uuid4()),
                        class_name=class_name,
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                        frame_position=position,
                        depth_zone=zone,
                        scene_description=description,
                        timestamp=ts,
                    )
                )

        return detections
