"""
lelamp/perception/gaze_estimator.py
────────────────────────────────────
Head-pose / gaze estimation via OpenCV PnP solve.

The estimator takes a ``FaceDetection`` produced by ``FaceTracker`` and
returns a ``GazeReading`` containing Euler angles (yaw / pitch / roll)
together with a scalar ``engagement_score`` in [0, 1].

Algorithm
---------
1. Select 6 key facial landmarks (nose, chin, eye corners, mouth corners).
2. Build a camera intrinsic matrix from the frame dimensions
   (pinhole assumption: focal length ≈ frame width).
3. Solve the PnP problem (SOLVEPNP_ITERATIVE) against a generic 3-D face model.
4. Decompose the rotation vector into Euler angles via Rodrigues + arctan2.
5. Apply exponential-moving-average smoothing (α = 0.3).
6. Derive an engagement score penalising large |yaw| and |pitch|.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import cv2
import numpy as np

from lelamp.perception.face_tracker import FaceDetection, PNP_LANDMARK_INDICES

logger = logging.getLogger(__name__)

# ── EMA smoothing factor (lower = smoother but more lag) ─────────────────────
_EMA_ALPHA: float = 0.3

# ── Generic 3-D face model in metres (origin = nose tip) ────────────────────
# Points correspond 1-to-1 with PNP_LANDMARK_INDICES (same order).
_FACE_3D_POINTS: np.ndarray = np.array(
    [
        [0.000,  0.000,  0.000],   # nose tip           (landmark 1)
        [0.000, -0.063,  0.000],   # chin               (landmark 152)
        [-0.043,  0.032, -0.026],  # left eye corner    (landmark 263)
        [0.043,  0.032, -0.026],   # right eye corner   (landmark 33)
        [-0.028, -0.028, -0.024],  # left mouth corner  (landmark 287)
        [0.028, -0.028, -0.024],   # right mouth corner (landmark 57)
    ],
    dtype=np.float64,
)

# ── Engagement angle thresholds ───────────────────────────────────────────────
_YAW_THRESHOLD_DEG: float = 45.0   # beyond this → disengaged
_PITCH_THRESHOLD_DEG: float = 30.0  # beyond this → disengaged


# ── Data types ────────────────────────────────────────────────────────────────


@dataclass
class GazeReading:
    """Output of a single GazeEstimator inference pass."""

    timestamp: float
    face_detected: bool
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    engagement_score: float  # 0.0 (fully disengaged) – 1.0 (fully engaged)


class GazeState(Enum):
    """Coarse engagement classification derived from ``GazeReading``."""

    ENGAGED = auto()
    DISENGAGED = auto()

    @classmethod
    def from_reading(cls, reading: GazeReading, threshold: float = 0.5) -> "GazeState":
        if reading.face_detected and reading.engagement_score >= threshold:
            return cls.ENGAGED
        return cls.DISENGAGED


# ── Estimator ─────────────────────────────────────────────────────────────────


class GazeEstimator:
    """Stateful head-pose estimator with EMA smoothing.

    State
    -----
    The estimator maintains a smoothed estimate of (yaw, pitch, roll) across
    frames.  Call :meth:`reset` to discard accumulated history (e.g. after a
    gap in detections).

    Thread safety
    -------------
    Not thread-safe — use one instance per async task / executor thread.
    """

    def __init__(self) -> None:
        # Smoothed Euler angles; None until the first valid detection
        self._smooth_yaw: float | None = None
        self._smooth_pitch: float | None = None
        self._smooth_roll: float | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    def estimate(self, face: FaceDetection, frame_shape: tuple[int, int]) -> GazeReading:
        """Estimate head pose from a ``FaceDetection``.

        Parameters
        ----------
        face:
            Detection result from ``FaceTracker.detect``.  If
            ``face.detected`` is ``False`` a zeroed ``GazeReading`` is
            returned and the EMA state is reset.
        frame_shape:
            ``(height, width)`` of the source frame — used to build the
            camera intrinsic matrix.

        Returns
        -------
        GazeReading
            Euler angles in degrees and an engagement score in [0, 1].
        """
        ts = time.time()

        if not face.detected or face.landmarks is None:
            self.reset()
            return GazeReading(
                timestamp=ts,
                face_detected=False,
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                engagement_score=0.0,
            )

        h, w = frame_shape

        # ── 1. Extract 6 image-space landmark points ──────────────────────────
        image_points = self._extract_image_points(face.landmarks, w, h)

        # ── 2. Camera intrinsic matrix (pinhole approximation) ────────────────
        focal_length = float(w)
        cx, cy = w / 2.0, h / 2.0
        camera_matrix = np.array(
            [
                [focal_length, 0.0,          cx],
                [0.0,          focal_length,  cy],
                [0.0,          0.0,           1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)  # assume no lens distortion

        # ── 3. PnP solve ──────────────────────────────────────────────────────
        success, rvec, tvec = cv2.solvePnP(
            _FACE_3D_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            logger.debug("GazeEstimator: solvePnP failed — returning zeroed reading")
            return GazeReading(
                timestamp=ts,
                face_detected=True,
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                engagement_score=0.0,
            )

        # ── 4. Rotation vector → Euler angles ─────────────────────────────────
        yaw_deg, pitch_deg, roll_deg = self._rvec_to_euler(rvec)

        # ── 5. EMA smoothing ──────────────────────────────────────────────────
        yaw_deg, pitch_deg, roll_deg = self._apply_ema(yaw_deg, pitch_deg, roll_deg)

        # ── 6. Engagement score ───────────────────────────────────────────────
        engagement_score = self._compute_engagement(yaw_deg, pitch_deg)

        return GazeReading(
            timestamp=ts,
            face_detected=True,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            engagement_score=engagement_score,
        )

    def reset(self) -> None:
        """Clear accumulated EMA state."""
        self._smooth_yaw = None
        self._smooth_pitch = None
        self._smooth_roll = None

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_image_points(
        landmarks: list[Any], frame_w: int, frame_h: int
    ) -> np.ndarray:
        """Convert normalised landmark coordinates to pixel-space ndarray."""
        pts = []
        for idx in PNP_LANDMARK_INDICES:
            lm = landmarks[idx]
            pts.append([lm.x * frame_w, lm.y * frame_h])
        return np.array(pts, dtype=np.float64)

    @staticmethod
    def _rvec_to_euler(rvec: np.ndarray) -> tuple[float, float, float]:
        """Convert an OpenCV rotation vector to (yaw, pitch, roll) in degrees.

        Convention
        ----------
        Uses the ZYX (yaw-pitch-roll) decomposition of the rotation matrix
        obtained from Rodrigues, which is standard for head-pose literature.
        """
        rot_mat, _ = cv2.Rodrigues(rvec)

        # Decompose R = Rz * Ry * Rx  (ZYX / yaw-pitch-roll)
        # Using the standard atan2-based extraction
        sy = math.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            roll = math.atan2(rot_mat[1, 0], rot_mat[0, 0])
            pitch = math.atan2(-rot_mat[2, 0], sy)
            yaw = math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        else:
            # Gimbal-lock fallback
            roll = math.atan2(-rot_mat[1, 2], rot_mat[1, 1])
            pitch = math.atan2(-rot_mat[2, 0], sy)
            yaw = 0.0

        return (
            math.degrees(yaw),
            math.degrees(pitch),
            math.degrees(roll),
        )

    def _apply_ema(
        self, yaw: float, pitch: float, roll: float
    ) -> tuple[float, float, float]:
        """Apply exponential moving average smoothing in-place."""
        if self._smooth_yaw is None:
            # First observation — initialise directly
            self._smooth_yaw, self._smooth_pitch, self._smooth_roll = yaw, pitch, roll
        else:
            a = _EMA_ALPHA
            self._smooth_yaw = a * yaw + (1 - a) * self._smooth_yaw
            self._smooth_pitch = a * pitch + (1 - a) * self._smooth_pitch
            self._smooth_roll = a * roll + (1 - a) * self._smooth_roll  # type: ignore[operator]

        return self._smooth_yaw, self._smooth_pitch, self._smooth_roll  # type: ignore[return-value]

    @staticmethod
    def _compute_engagement(yaw_deg: float, pitch_deg: float) -> float:
        """Map (yaw, pitch) to an engagement score in [0, 1].

        Penalty is proportional to how far each angle exceeds its threshold.
        A face looking straight ahead (0°, 0°) yields 1.0.
        """
        yaw_penalty = abs(yaw_deg) / _YAW_THRESHOLD_DEG
        pitch_penalty = abs(pitch_deg) / _PITCH_THRESHOLD_DEG
        score = 1.0 - (yaw_penalty + pitch_penalty) / 2.0
        return float(max(0.0, min(1.0, score)))
