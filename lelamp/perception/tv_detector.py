"""
lelamp/perception/tv_detector.py
──────────────────────────────────
TV / active-screen detection using dual-signal fusion.

Two independent signals are fused to determine whether a TV or monitor is
present and playing video:

1. **YOLO class signal** — any ``ObjectDetection`` whose ``class_name`` is in
   the TV/screen set provides a bounding-box candidate.

2. **Flicker signal** — frame-differencing within the detected screen region
   over a 500 ms rolling window.  If the mean absolute difference exceeds
   ``TV_FLICKER_THRESHOLD`` (from settings) the screen is classified as
   "playing".

State machine
-------------
``TVState.UNKNOWN``  → no screen detected at all.
``TVState.STATIC``   → screen visible but flicker below threshold.
``TVState.PLAYING``  → screen visible and flicker above threshold.

State-change events (``EventType.TV_PLAYING`` / ``EventType.TV_STOPPED``) are
published to the event bus only on transitions, not every frame.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from enum import Enum, auto
from typing import Deque

import numpy as np

from lelamp.core.event_bus import EventBus, EventType, LampEvent
from lelamp.perception.object_detector import ObjectDetection

logger = logging.getLogger(__name__)

# ── YOLO class names considered "a screen" ───────────────────────────────────
_SCREEN_CLASSES: frozenset[str] = frozenset(
    {"tv", "monitor", "laptop", "screen", "television", "computer"}
)

# ── Flicker rolling-window duration ──────────────────────────────────────────
_WINDOW_SECONDS: float = 0.5


class TVState(Enum):
    UNKNOWN = auto()   # no screen region detected
    STATIC = auto()    # screen detected, no significant flicker
    PLAYING = auto()   # screen detected, flicker above threshold


class TVDetector:
    """Per-frame TV/screen state estimator.

    Parameters
    ----------
    flicker_threshold:
        Mean-absolute-difference threshold above which a screen region is
        classified as ``PLAYING``.  Sourced from ``settings.TV_FLICKER_THRESHOLD``
        (default 800.0).  Tune up to reduce false positives in bright scenes.
    event_bus:
        Optional ``EventBus`` for state-change notifications.  If ``None`` the
        detector runs silently (useful in tests or standalone mode).  Can also
        be provided later by passing it to :meth:`set_event_bus`.

    Usage
    -----
        detector = TVDetector(flicker_threshold=settings.TV_FLICKER_THRESHOLD)
        detector.set_event_bus(bus)

        # In the perception loop:
        state = detector.update(frame, yolo_detections)
    """

    def __init__(
        self,
        flicker_threshold: float = 800.0,
        event_bus: EventBus | None = None,
    ) -> None:
        self._flicker_threshold = flicker_threshold
        self._event_bus = event_bus

        # Rolling window: deque of (timestamp, diff_value) pairs
        self._diff_window: Deque[tuple[float, float]] = deque()

        # Previous frame's screen ROI (grayscale, uint8)
        self._prev_roi: np.ndarray | None = None

        # Last known screen bounding box (x1, y1, x2, y2)
        self._screen_bbox: tuple[int, int, int, int] | None = None

        # Current / previous published state for edge-detection
        self._state: TVState = TVState.UNKNOWN
        self._published_playing: bool = False  # True iff last event was TV_PLAYING

    # ── Public API ────────────────────────────────────────────────────────────

    def set_event_bus(self, event_bus: EventBus) -> None:
        """Attach an event bus after construction."""
        self._event_bus = event_bus

    def update(
        self,
        frame: np.ndarray,
        detections: list[ObjectDetection],
    ) -> TVState:
        """Compute and return the current ``TVState``.

        Must be called once per camera frame in the perception loop.

        Parameters
        ----------
        frame:
            Full BGR frame from the camera (H×W×3, uint8).
        detections:
            YOLO detections for this frame from ``ObjectDetector.detect``.

        Returns
        -------
        TVState
            The updated state after fusing both signals.
        """
        now = time.monotonic()

        # ── 1. YOLO screen signal ─────────────────────────────────────────────
        screen_det = self._find_screen_detection(detections)

        if screen_det is not None:
            self._screen_bbox = screen_det.bbox_xyxy
        # Retain the last known bbox even when no detection this frame so the
        # flicker window does not reset on momentary missed detections.

        if self._screen_bbox is None:
            # No screen ever seen — reset everything
            self._prev_roi = None
            self._diff_window.clear()
            self._published_playing = False
            self._state = TVState.UNKNOWN
            return TVState.UNKNOWN

        # ── 2. Flicker signal ─────────────────────────────────────────────────
        diff_val = self._compute_flicker(frame, self._screen_bbox)

        # Add to rolling window
        self._diff_window.append((now, diff_val))

        # Prune entries older than _WINDOW_SECONDS
        cutoff = now - _WINDOW_SECONDS
        while self._diff_window and self._diff_window[0][0] < cutoff:
            self._diff_window.popleft()

        mean_diff = (
            sum(v for _, v in self._diff_window) / len(self._diff_window)
            if self._diff_window
            else 0.0
        )

        is_playing = mean_diff > self._flicker_threshold

        # ── 3. State + event publication ──────────────────────────────────────
        new_state = TVState.PLAYING if is_playing else TVState.STATIC

        if new_state != self._state:
            self._on_state_change(new_state, mean_diff)
            self._state = new_state

        return self._state

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _find_screen_detection(
        detections: list[ObjectDetection],
    ) -> ObjectDetection | None:
        """Return the highest-confidence screen-class detection, or None."""
        candidates = [d for d in detections if d.class_name.lower() in _SCREEN_CLASSES]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.confidence)

    def _compute_flicker(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> float:
        """Mean absolute frame difference within the screen bounding box.

        Returns 0.0 when there is no previous frame to compare against.
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        # Clamp bbox to frame bounds
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            self._prev_roi = None
            return 0.0

        roi_bgr = frame[y1:y2, x1:x2]

        # Convert to grayscale for a faster, single-channel diff
        import cv2  # local import to keep module top-level light
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        if self._prev_roi is None or self._prev_roi.shape != roi_gray.shape:
            self._prev_roi = roi_gray
            return 0.0

        diff = np.mean(np.abs(roi_gray.astype(np.int32) - self._prev_roi.astype(np.int32)))
        self._prev_roi = roi_gray
        return float(diff)

    def _on_state_change(self, new_state: TVState, mean_diff: float) -> None:
        """Handle a state transition and publish the appropriate event."""
        logger.info(
            "TVDetector: %s → %s (mean_diff=%.1f, threshold=%.1f)",
            self._state.name,
            new_state.name,
            mean_diff,
            self._flicker_threshold,
        )

        if self._event_bus is None:
            return

        if new_state is TVState.PLAYING:
            self._event_bus.publish_sync(
                LampEvent(
                    event_type=EventType.TV_PLAYING,
                    payload={"flicker_score": round(mean_diff, 2)},
                )
            )
        elif new_state is TVState.STATIC and self._state is TVState.PLAYING:
            # Only fire TV_STOPPED when transitioning *away from* PLAYING
            self._event_bus.publish_sync(
                LampEvent(event_type=EventType.TV_STOPPED, payload={})
            )
