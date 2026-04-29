"""
tests/fixtures/mock_detections.py
──────────────────────────────────
Shared helper factories for building synthetic test objects.

These helpers build realistic but fully in-memory data structures so that
tests never need live hardware, real models, or network access.

All heavy imports (cv2, lelamp.perception, lelamp.memory) are kept *inside*
the functions so that merely importing this module does not pull in cv2,
mediapipe, or any other optional package.  This keeps non-perception unit
tests (e.g. test_prompts.py) importable even when those packages are absent.
"""

from __future__ import annotations

import math
import time
import uuid
from types import SimpleNamespace
from typing import Any


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_landmark(x: float, y: float, z: float = 0.0) -> SimpleNamespace:
    """Return an object that quacks like a MediaPipe NormalizedLandmark."""
    return SimpleNamespace(x=x, y=y, z=z)


def _landmarks_for_pose(
    yaw_deg: float,
    pitch_deg: float,
    frame_w: int = 640,
    frame_h: int = 480,
) -> list[Any]:
    """Build a 468-element landmark list whose 6 PNP entries correspond to a
    synthetic head pose at the supplied yaw / pitch angles.

    Uses cv2 + numpy — must only be called when those packages are available
    (i.e. from test_gaze_estimator.py which already skips if cv2 is absent).
    """
    import numpy as np
    import cv2
    from lelamp.perception.face_tracker import PNP_LANDMARK_INDICES

    face_3d = np.array(
        [
            [0.000,  0.000,  0.000],   # nose tip
            [0.000, -0.063,  0.000],   # chin
            [-0.043,  0.032, -0.026],  # left eye corner
            [0.043,  0.032, -0.026],   # right eye corner
            [-0.028, -0.028, -0.024],  # left mouth corner
            [0.028, -0.028, -0.024],   # right mouth corner
        ],
        dtype=np.float64,
    )

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = 0.0

    Rz = np.array([
        [math.cos(yaw),  -math.sin(yaw), 0],
        [math.sin(yaw),   math.cos(yaw), 0],
        [0,               0,             1],
    ])
    Ry = np.array([
        [ math.cos(pitch), 0, math.sin(pitch)],
        [0,                1, 0              ],
        [-math.sin(pitch), 0, math.cos(pitch)],
    ])
    Rx = np.array([
        [1, 0,              0            ],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll),  math.cos(roll)],
    ])
    R = Rz @ Ry @ Rx

    tvec = np.array([[0.0], [0.0], [0.6]])
    focal = float(frame_w)
    cx, cy = frame_w / 2.0, frame_h / 2.0
    cam_mat = np.array(
        [[focal, 0.0, cx],
         [0.0, focal, cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    rvec, _ = cv2.Rodrigues(R)
    projected, _ = cv2.projectPoints(face_3d, rvec, tvec, cam_mat, dist)
    projected = projected.reshape(-1, 2)

    landmarks = [_make_landmark(0.5, 0.5, 0.0) for _ in range(468)]
    for i, idx in enumerate(PNP_LANDMARK_INDICES):
        px, py = projected[i]
        landmarks[idx] = _make_landmark(
            float(np.clip(px / frame_w, 0.0, 1.0)),
            float(np.clip(py / frame_h, 0.0, 1.0)),
            0.0,
        )

    return landmarks


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def make_face_detection(
    detected: bool = True,
    yaw: float = 0.0,
    pitch: float = 0.0,
    frame_w: int = 640,
    frame_h: int = 480,
) -> Any:
    """Build a synthetic ``FaceDetection``.

    Requires cv2 — only call from tests that already skip if cv2 is absent.

    Parameters
    ----------
    detected:
        When ``False`` the returned detection has ``landmarks=None``.
    yaw / pitch:
        Simulated head angles in degrees.
    frame_w / frame_h:
        Frame dimensions used to project the synthetic landmarks.
    """
    # Lazy import avoids triggering perception/__init__.py at module import time
    from lelamp.perception.face_tracker import FaceDetection

    if not detected:
        return FaceDetection(
            timestamp=time.time(),
            detected=False,
            bbox=None,
            landmarks=None,
            confidence=0.0,
        )

    landmarks = _landmarks_for_pose(yaw, pitch, frame_w, frame_h)
    return FaceDetection(
        timestamp=time.time(),
        detected=True,
        bbox=(100, 80, 540, 400),
        landmarks=landmarks,
        confidence=0.95,
    )


def make_object_detection(
    class_name: str = "cup",
    position: str = "left",
    confidence: float = 0.9,
    depth_zone: str = "mid",
    timestamp: float | None = None,
) -> Any:
    """Build a synthetic ``ObjectDetection`` (scene_indexer variant).

    Uses the dataclass from ``scene_indexer`` because :class:`SceneIndexer`
    consumes that type.
    """
    from lelamp.memory.scene_indexer import ObjectDetection

    return ObjectDetection(
        object_id=str(uuid.uuid4()),
        class_name=class_name,
        confidence=confidence,
        bbox_xyxy=(50, 50, 200, 200),
        frame_position=position,
        depth_zone=depth_zone,
        scene_description=(
            f"a {class_name} on the {position} of the scene, {depth_zone} distance"
        ),
        timestamp=timestamp if timestamp is not None else time.time(),
    )


def make_memory_record(
    object_class: str = "cup",
    session_id: str = "test-session",
    display_name: str | None = None,
    timestamp: float | None = None,
) -> Any:
    """Build a synthetic ``MemoryRecord``."""
    from lelamp.memory.schema import MemoryRecord

    ts = timestamp if timestamp is not None else time.time()
    dn = display_name if display_name is not None else object_class

    return MemoryRecord(
        record_id=str(uuid.uuid4()),
        session_id=session_id,
        object_class=object_class,
        display_name=dn,
        natural_description=(
            f"A {dn} is clearly visible located on the left side of the scene at mid distance."
        ),
        spatial_context="left side, mid distance",
        frame_position="left",
        depth_zone="mid",
        timestamp=ts,
        timestamp_human=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
        confidence=0.9,
        lamp_orientation="pan=0°, tilt=0°",
    )
