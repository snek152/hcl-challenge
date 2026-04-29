"""
tests/unit/test_engagement.py
────────────────────────────────
Unit tests for :class:`~lelamp.behavior.engagement.EngagementTracker`.

Strategy
--------
- The ``EventBus`` is replaced with an ``AsyncMock`` so ``publish`` calls
  are captured without a real queue.
- A tiny ``FakeSettings`` dataclass supplies small debounce values so tests
  are not coupled to the production defaults.
- Async tests are driven via ``pytest-asyncio`` (``asyncio_mode = auto`` in
  pytest.ini).  When pytest-asyncio is absent the tests are wrapped with
  ``asyncio.run()`` internally so they remain pure-sync test functions and
  still pass under a plain pytest install.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest

from lelamp.behavior.engagement import EngagementTracker
from lelamp.core.event_bus import EventType, LampEvent


# ---------------------------------------------------------------------------
# Fake settings
# ---------------------------------------------------------------------------

@dataclass
class FakeSettings:
    ENGAGEMENT_THRESHOLD: float = 0.6
    ENGAGEMENT_DEBOUNCE_FRAMES: int = 3    # N frames to trigger engaged
    DISENGAGEMENT_DEBOUNCE_FRAMES: int = 5  # M frames to trigger disengaged


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_bus() -> MagicMock:
    bus = MagicMock()
    bus.publish = AsyncMock()
    return bus


@pytest.fixture()
def settings() -> FakeSettings:
    return FakeSettings()


@pytest.fixture()
def tracker(mock_bus: MagicMock, settings: FakeSettings) -> EngagementTracker:
    return EngagementTracker(event_bus=mock_bus, settings=settings)


# ---------------------------------------------------------------------------
# Internal runner — works with or without pytest-asyncio
# ---------------------------------------------------------------------------

def _run(coro):
    """Run a coroutine synchronously (compatible with Python 3.14+)."""
    return asyncio.run(coro)


async def _send_frames(
    tracker: EngagementTracker, score: float, count: int
) -> None:
    for _ in range(count):
        await tracker.on_gaze_reading({"score": score})


# ---------------------------------------------------------------------------
# Tests (all synchronous — async logic driven via _run())
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_n_minus_1_engaged_frames_no_event(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """N-1 consecutive high-score frames must not publish USER_ENGAGED yet."""
    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES - 1))

    mock_bus.publish.assert_not_called()
    assert tracker.is_engaged() is False


@pytest.mark.unit
def test_n_consecutive_engaged_frames_publishes_user_engaged(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """Exactly N consecutive high-score frames must publish USER_ENGAGED once."""
    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))

    mock_bus.publish.assert_called_once()
    event: LampEvent = mock_bus.publish.call_args[0][0]
    assert event.event_type is EventType.USER_ENGAGED
    assert tracker.is_engaged() is True


@pytest.mark.unit
def test_after_engaged_m_disengaged_frames_publishes_user_disengaged(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """After engagement, M consecutive low-score frames publish USER_DISENGAGED."""
    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))
    mock_bus.publish.reset_mock()

    _run(_send_frames(tracker, score=0.1, count=settings.DISENGAGEMENT_DEBOUNCE_FRAMES))

    mock_bus.publish.assert_called_once()
    event: LampEvent = mock_bus.publish.call_args[0][0]
    assert event.event_type is EventType.USER_DISENGAGED
    assert tracker.is_engaged() is False


@pytest.mark.unit
def test_mixed_frames_reset_debounce_counter(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """A low-score frame interspersed with high-score frames resets the counter."""
    n = settings.ENGAGEMENT_DEBOUNCE_FRAMES

    _run(_send_frames(tracker, score=0.9, count=n - 1))
    _run(tracker.on_gaze_reading({"score": 0.1}))     # breaks the streak
    _run(_send_frames(tracker, score=0.9, count=n - 1))  # not enough yet

    mock_bus.publish.assert_not_called()
    assert tracker.is_engaged() is False

    # One more frame completes the new streak
    _run(tracker.on_gaze_reading({"score": 0.9}))
    mock_bus.publish.assert_called_once()


@pytest.mark.unit
def test_time_since_last_engagement_increases_over_time(
    tracker: EngagementTracker, settings: FakeSettings
) -> None:
    """time_since_last_engagement() must grow as time passes."""
    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))

    t0 = tracker.time_since_last_engagement()
    time.sleep(0.05)
    t1 = tracker.time_since_last_engagement()

    assert t1 > t0


@pytest.mark.unit
def test_is_engaged_reflects_current_state(
    tracker: EngagementTracker, settings: FakeSettings
) -> None:
    """is_engaged() must be False initially, True after engagement."""
    assert tracker.is_engaged() is False

    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))

    assert tracker.is_engaged() is True


@pytest.mark.unit
def test_engaged_event_not_published_twice_without_disengagement(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """USER_ENGAGED must fire only once per engagement cycle."""
    _run(_send_frames(tracker, score=0.9, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))
    _run(_send_frames(tracker, score=0.9, count=20))   # extra engaged frames

    assert mock_bus.publish.call_count == 1


@pytest.mark.unit
def test_score_at_threshold_counts_as_engaged(
    tracker: EngagementTracker, mock_bus: MagicMock, settings: FakeSettings
) -> None:
    """A score equal to ENGAGEMENT_THRESHOLD is treated as engaged (>= check)."""
    threshold = settings.ENGAGEMENT_THRESHOLD
    _run(_send_frames(tracker, score=threshold, count=settings.ENGAGEMENT_DEBOUNCE_FRAMES))

    mock_bus.publish.assert_called_once()
    event = mock_bus.publish.call_args[0][0]
    assert event.event_type is EventType.USER_ENGAGED


@pytest.mark.unit
def test_last_score_property_updates(tracker: EngagementTracker) -> None:
    """last_score must reflect the most recently processed gaze reading."""
    _run(tracker.on_gaze_reading({"score": 0.42}))
    assert tracker.last_score == pytest.approx(0.42)

    _run(tracker.on_gaze_reading({"score": 0.88}))
    assert tracker.last_score == pytest.approx(0.88)
