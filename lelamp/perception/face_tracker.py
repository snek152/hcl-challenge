"""
lelamp/perception/face_tracker.py
──────────────────────────────────
Face detection using MediaPipe FaceMesh.

``FaceTracker.detect`` is a *synchronous* method — it is designed to be
called from an executor thread so the async event loop is never blocked.

Key constant
------------
PNP_LANDMARK_INDICES – the 6 FaceMesh landmark indices consumed by
``GazeEstimator`` for PnP solving:
    1   nose tip
    152 chin
    263 left eye outer corner  (from camera perspective)
    33  right eye outer corner
    287 left mouth corner
    57  right mouth corner
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional import — graceful degradation when mediapipe is not installed
# ---------------------------------------------------------------------------
try:
    import mediapipe as mp  # type: ignore

    _mp_face_mesh = mp.solutions.face_mesh
    _MEDIAPIPE_AVAILABLE = True
except ImportError:
    _mp_face_mesh = None  # type: ignore
    _MEDIAPIPE_AVAILABLE = False
    logger.warning(
        "FaceTracker: mediapipe is not installed. "
        "Face detection is disabled — install with: pip install mediapipe"
    )

# ---------------------------------------------------------------------------
# Landmark indices for PnP solve (used by GazeEstimator)
# ---------------------------------------------------------------------------

PNP_LANDMARK_INDICES: tuple[int, ...] = (
    1,    # nose tip
    152,  # chin
    263,  # left eye outer corner  (subject's left, right from camera)
    33,   # right eye outer corner (subject's right, left from camera)
    287,  # left mouth corner
    57,   # right mouth corner
)


# ---------------------------------------------------------------------------
# Data type
# ---------------------------------------------------------------------------


@dataclass
class FaceDetection:
    """Result of a single FaceMesh inference pass."""

    timestamp: float
    detected: bool
    bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) in pixels
    landmarks: list[Any] | None             # raw mediapipe NormalizedLandmark list
    confidence: float                        # 0.0 if not detected


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class FaceTracker:
    """Stateless wrapper around MediaPipe FaceMesh.

    The FaceMesh solution object is initialised once and reused across calls.
    ``detect`` is synchronous and safe to call from a thread pool executor.

    Parameters
    ----------
    max_faces:
        Maximum number of faces to track simultaneously (defaults to 1 for
        performance — only the primary face is used downstream).
    min_detection_confidence:
        MediaPipe detection confidence threshold.
    min_tracking_confidence:
        MediaPipe tracking confidence threshold.
    """

    def __init__(
        self,
        max_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._available = _MEDIAPIPE_AVAILABLE
        self._face_mesh: Any = None

        if self._available:
            self._face_mesh = _mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=max_faces,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            logger.info(
                "FaceTracker: FaceMesh initialised (max_faces=%d, "
                "det_conf=%.2f, track_conf=%.2f)",
                max_faces,
                min_detection_confidence,
                min_tracking_confidence,
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> FaceDetection:
        """Run FaceMesh on *frame* and return a FaceDetection.

        Parameters
        ----------
        frame:
            BGR image as returned by OpenCV (H×W×3, uint8).

        Returns
        -------
        FaceDetection
            ``detected=False`` when mediapipe is unavailable or no face found.
        """
        ts = time.time()

        if not self._available or self._face_mesh is None:
            return FaceDetection(
                timestamp=ts,
                detected=False,
                bbox=None,
                landmarks=None,
                confidence=0.0,
            )

        # MediaPipe expects RGB
        rgb = frame[:, :, ::-1].copy()
        rgb.flags.writeable = False

        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return FaceDetection(
                timestamp=ts,
                detected=False,
                bbox=None,
                landmarks=None,
                confidence=0.0,
            )

        # Use the first (most confident) face
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]

        # Derive bounding box from landmark extents
        xs = [lm.x * w for lm in face_landmarks.landmark]
        ys = [lm.y * h for lm in face_landmarks.landmark]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))

        # Clamp to frame boundaries
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w - 1), min(y2, h - 1)

        # Confidence: MediaPipe FaceMesh does not expose per-face scores
        # directly; use the z-coordinate spread as a proxy for detection
        # quality (tighter landmark cloud → higher confidence).
        zs = [lm.z for lm in face_landmarks.landmark]
        z_range = max(zs) - min(zs)
        confidence = float(np.clip(1.0 - z_range * 10.0, 0.3, 1.0))

        return FaceDetection(
            timestamp=ts,
            detected=True,
            bbox=(x1, y1, x2, y2),
            landmarks=list(face_landmarks.landmark),
            confidence=confidence,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
            logger.info("FaceTracker: FaceMesh closed")

    def __del__(self) -> None:
        self.close()
