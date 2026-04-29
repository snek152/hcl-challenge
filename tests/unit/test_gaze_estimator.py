"""
tests/unit/test_gaze_estimator.py
───────────────────────────────────
Unit tests for :class:`~lelamp.perception.gaze_estimator.GazeEstimator`.

All tests use synthetic :class:`~lelamp.perception.face_tracker.FaceDetection`
objects built by the shared helper ``make_face_detection`` so no real camera or
MediaPipe model is needed.

OpenCV is required (it ships with the standard project deps).  The tests skip
gracefully if cv2 is unavailable.
"""

from __future__ import annotations

import pytest

cv2 = pytest.importorskip("cv2", reason="opencv-python not installed")

from lelamp.perception.gaze_estimator import GazeEstimator, GazeReading, GazeState
from lelamp.perception.face_tracker import FaceDetection, PNP_LANDMARK_INDICES
from tests.fixtures.mock_detections import make_face_detection

# Canonical frame shape used throughout the suite
_FRAME_SHAPE = (480, 640)   # (height, width)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def estimator() -> GazeEstimator:
    return GazeEstimator()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _estimate(estimator: GazeEstimator, **kwargs) -> GazeReading:
    """Convenience: build a FaceDetection and run the estimator on it."""
    face = make_face_detection(**kwargs)
    return estimator.estimate(face, _FRAME_SHAPE)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_no_face_returns_zero_score(estimator: GazeEstimator) -> None:
    """When ``face.detected`` is False the estimator must return score 0."""
    reading = _estimate(estimator, detected=False)

    assert reading.face_detected is False
    assert reading.engagement_score == pytest.approx(0.0)
    assert reading.yaw_deg == pytest.approx(0.0)
    assert reading.pitch_deg == pytest.approx(0.0)


@pytest.mark.unit
def test_no_face_resets_ema_state(estimator: GazeEstimator) -> None:
    """Processing a non-detection should clear any accumulated EMA state."""
    # Seed the EMA with a real detection first
    _estimate(estimator, detected=True, yaw=0.0, pitch=0.0)
    assert estimator._smooth_yaw is not None

    # Then feed a non-detection
    _estimate(estimator, detected=False)

    assert estimator._smooth_yaw is None
    assert estimator._smooth_pitch is None
    assert estimator._smooth_roll is None


@pytest.mark.unit
def test_forward_looking_pose_high_engagement(estimator: GazeEstimator) -> None:
    """A face looking straight ahead (yaw=0, pitch=0) must score > 0.7."""
    reading = _estimate(estimator, detected=True, yaw=0.0, pitch=0.0)

    assert reading.face_detected is True
    assert reading.engagement_score > 0.7, (
        f"Expected score > 0.7 for forward gaze, got {reading.engagement_score:.3f}"
    )


@pytest.mark.unit
def test_extreme_yaw_low_engagement(estimator: GazeEstimator) -> None:
    """A face turned ~90° sideways should score below 0.2."""
    reading = _estimate(estimator, detected=True, yaw=90.0, pitch=0.0)

    assert reading.face_detected is True
    assert reading.engagement_score < 0.2, (
        f"Expected score < 0.2 for 90° yaw, got {reading.engagement_score:.3f}"
    )


@pytest.mark.unit
def test_ema_smoothing_prevents_instant_angle_change(estimator: GazeEstimator) -> None:
    """After seeding the EMA with 0° yaw, a sudden 60° yaw input must not
    immediately push the smoothed yaw to 60° (EMA must lag)."""
    # Warm up the EMA with several forward-looking frames
    for _ in range(5):
        _estimate(estimator, detected=True, yaw=0.0, pitch=0.0)

    yaw_before = estimator._smooth_yaw
    assert yaw_before is not None

    # Single frame at large yaw
    _estimate(estimator, detected=True, yaw=60.0, pitch=0.0)
    yaw_after = estimator._smooth_yaw

    # The smoothed value must not jump straight to 60°; it should be between
    # the prior value and 60° due to EMA.
    assert yaw_after is not None
    assert abs(yaw_after) < 55.0, (
        f"EMA should damp the angle change, but smoothed yaw jumped to {yaw_after:.1f}°"
    )


@pytest.mark.unit
@pytest.mark.parametrize("score,threshold,expected_state", [
    (0.5, 0.5, GazeState.ENGAGED),     # exactly at threshold → engaged
    (0.499, 0.5, GazeState.DISENGAGED),  # just below → disengaged
    (0.8, 0.5, GazeState.ENGAGED),
    (0.0, 0.5, GazeState.DISENGAGED),
])
def test_gaze_state_from_reading_threshold_boundary(
    score: float, threshold: float, expected_state: GazeState
) -> None:
    """GazeState.from_reading must classify scores relative to the threshold."""
    reading = GazeReading(
        timestamp=0.0,
        face_detected=True,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        engagement_score=score,
    )
    assert GazeState.from_reading(reading, threshold=threshold) is expected_state


@pytest.mark.unit
def test_gaze_state_no_face_always_disengaged() -> None:
    """A reading with face_detected=False must always be DISENGAGED."""
    reading = GazeReading(
        timestamp=0.0,
        face_detected=False,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        engagement_score=1.0,  # score is irrelevant when no face
    )
    assert GazeState.from_reading(reading) is GazeState.DISENGAGED


@pytest.mark.unit
def test_reset_clears_ema_state(estimator: GazeEstimator) -> None:
    """``reset()`` must clear the accumulated EMA state."""
    _estimate(estimator, detected=True, yaw=10.0, pitch=5.0)
    assert estimator._smooth_yaw is not None

    estimator.reset()

    assert estimator._smooth_yaw is None
    assert estimator._smooth_pitch is None
    assert estimator._smooth_roll is None


@pytest.mark.unit
def test_first_frame_initialises_ema_directly(estimator: GazeEstimator) -> None:
    """On the very first detection the EMA state is seeded from the raw value."""
    assert estimator._smooth_yaw is None

    reading = _estimate(estimator, detected=True, yaw=0.0, pitch=0.0)

    assert estimator._smooth_yaw is not None
    assert reading.face_detected is True


@pytest.mark.unit
def test_engagement_score_clamped_to_unit_interval(estimator: GazeEstimator) -> None:
    """The engagement score must never exceed [0, 1] regardless of input."""
    # Extreme angles that would push the raw formula below 0
    reading = _estimate(estimator, detected=True, yaw=180.0, pitch=90.0)
    assert 0.0 <= reading.engagement_score <= 1.0
