"""
lelamp/perception/camera.py
───────────────────────────
Camera abstraction layer for LeLamp.

Hierarchy
---------
AbstractCamera   – ABC defining the async interface
  RealCamera     – cv2.VideoCapture (Mac & Raspberry Pi)
  MockCamera     – cycles sample images or synthesises a test frame

Factory
-------
    from lelamp.perception.camera import create_camera
    camera = create_camera(settings.HARDWARE_MODE, settings)
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Supported image extensions for MockCamera frame cycling
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ──────────────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────────────


class AbstractCamera(ABC):
    """Async interface every camera implementation must satisfy."""

    @abstractmethod
    async def grab_frame(self) -> np.ndarray | None:
        """Return the latest BGR frame as an ndarray, or None on failure."""

    @abstractmethod
    def read_frame(self) -> np.ndarray | None:
        """Blocking frame grab — safe to call from a ThreadPoolExecutor."""

    @abstractmethod
    async def release(self) -> None:
        """Release underlying hardware / file handles."""


# ──────────────────────────────────────────────────────────────────────────────
# Real camera (OpenCV VideoCapture)
# ──────────────────────────────────────────────────────────────────────────────


class RealCamera(AbstractCamera):
    """OpenCV-backed camera that works on macOS and Raspberry Pi.

    On Raspberry Pi with ``picamera2`` installed the caller should set the
    camera index to ``0``; the class stays identical — only the OS driver
    changes underneath ``cv2.VideoCapture``.
    """

    def __init__(self, camera_index: int, width: int, height: int) -> None:
        self._index = camera_index
        self._width = width
        self._height = height
        self._cap: cv2.VideoCapture | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _open(self) -> None:
        """Open the capture device (called lazily on first grab)."""
        cap = cv2.VideoCapture(self._index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {self._index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap = cap
        logger.info(
            "RealCamera: opened device %d at %dx%d",
            self._index,
            self._width,
            self._height,
        )

    def _read_frame(self) -> np.ndarray | None:
        """Blocking read — executed inside an executor thread."""
        if self._cap is None:
            self._open()
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok:
            logger.warning("RealCamera: cap.read() returned False")
            return None
        return frame

    # ── AbstractCamera ────────────────────────────────────────────────────────

    def read_frame(self) -> np.ndarray | None:
        return self._read_frame()

    async def grab_frame(self) -> np.ndarray | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._read_frame)

    async def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("RealCamera: released device %d", self._index)


# ──────────────────────────────────────────────────────────────────────────────
# Mock camera
# ──────────────────────────────────────────────────────────────────────────────


class MockCamera(AbstractCamera):
    """Test/CI camera that cycles sample images or generates synthetic frames.

    Frame pacing
    ------------
    ``grab_frame`` sleeps as needed so that callers receive frames at
    approximately ``fps`` rate, mirroring real hardware behaviour.

    Synthetic frame
    ---------------
    When no sample images are found the camera generates a 640×480 grey
    gradient with a white ellipse (face-like oval) in the centre and a small
    timestamp label so individual frames are distinguishable.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        sample_dir: Path | None = None,
    ) -> None:
        self._width = width
        self._height = height
        self._frame_interval = 1.0 / max(fps, 1)
        self._last_frame_time = 0.0
        self._frame_index = 0

        # Resolve sample image paths
        if sample_dir is None:
            # Walk up from this file to project root → tests/fixtures/sample_frames
            here = Path(__file__).resolve().parent
            sample_dir = here.parent.parent / "tests" / "fixtures" / "sample_frames"

        self._sample_paths = sorted(
            p for p in sample_dir.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
        ) if sample_dir.is_dir() else []

        if self._sample_paths:
            logger.info(
                "MockCamera: found %d sample images in %s",
                len(self._sample_paths),
                sample_dir,
            )
        else:
            logger.info(
                "MockCamera: no sample images found — using synthetic frames"
            )

    # ── Frame generation ──────────────────────────────────────────────────────

    def _next_frame(self) -> np.ndarray:
        if self._sample_paths:
            path = self._sample_paths[self._frame_index % len(self._sample_paths)]
            self._frame_index += 1
            img = cv2.imread(str(path))
            if img is not None:
                return cv2.resize(img, (self._width, self._height))
            logger.warning("MockCamera: could not read %s, using synthetic", path)

        return self._synthetic_frame()

    def _synthetic_frame(self) -> np.ndarray:
        """Gray horizontal gradient + face-like oval + frame counter label."""
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)

        # Gradient background
        gradient = np.linspace(40, 180, self._width, dtype=np.uint8)
        frame[:, :, 0] = gradient
        frame[:, :, 1] = gradient
        frame[:, :, 2] = gradient

        # Face-like oval
        cx, cy = self._width // 2, self._height // 2
        axes = (self._width // 6, self._height // 4)
        cv2.ellipse(frame, (cx, cy), axes, 0, 0, 360, (220, 220, 220), -1)

        # Eye suggestions
        eye_y = cy - self._height // 10
        for ex in (cx - self._width // 12, cx + self._width // 12):
            cv2.circle(frame, (ex, eye_y), self._width // 30, (80, 80, 80), -1)

        # Timestamp overlay
        label = f"frame={self._frame_index} t={time.monotonic():.2f}"
        cv2.putText(
            frame, label, (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
        )
        self._frame_index += 1
        return frame

    # ── Pacing helper ─────────────────────────────────────────────────────────

    def _pace_and_get(self) -> np.ndarray:
        """Rate-limit frame generation to configured FPS (blocking)."""
        elapsed = time.monotonic() - self._last_frame_time
        remaining = self._frame_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_frame_time = time.monotonic()
        return self._next_frame()

    # ── AbstractCamera ────────────────────────────────────────────────────────

    def read_frame(self) -> np.ndarray | None:
        return self._pace_and_get()

    async def grab_frame(self) -> np.ndarray | None:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._pace_and_get)

    async def release(self) -> None:
        logger.info("MockCamera: released")


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────


def create_camera(hardware_mode: str, settings) -> AbstractCamera:
    """Instantiate the correct camera implementation from settings.

    Parameters
    ----------
    hardware_mode:
        ``"real"`` → RealCamera using cv2.VideoCapture.
        ``"mock"`` (or any other value) → MockCamera with synthetic frames.
    settings:
        A ``config.settings.Settings`` instance supplying camera parameters.
    """
    if hardware_mode == "real":
        logger.info("Camera factory: creating RealCamera (index=%d)", settings.CAMERA_INDEX)
        return RealCamera(
            camera_index=settings.CAMERA_INDEX,
            width=settings.CAMERA_WIDTH,
            height=settings.CAMERA_HEIGHT,
        )

    logger.info("Camera factory: creating MockCamera (mode=%r)", hardware_mode)
    return MockCamera(
        width=settings.CAMERA_WIDTH,
        height=settings.CAMERA_HEIGHT,
        fps=settings.CAMERA_FPS,
    )
