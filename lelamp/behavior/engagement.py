"""
lelamp/behavior/engagement.py
──────────────────────────────
EngagementTracker — converts raw GazeReading events into debounced,
high-level engagement lifecycle events.

Design
------
- Raw gaze scores arrive at camera frame-rate (typically 30 fps).  A single
  noisy frame crossing the threshold should not trigger a state change, so
  we gate transitions behind a configurable consecutive-frame debounce counter.
- Two independent counters guard the two possible transitions:
    · engage_counter   counts frames with score > ENGAGEMENT_THRESHOLD
    · disengage_counter counts frames with score < ENGAGEMENT_THRESHOLD
  Either counter resets to 0 when the opposite direction fires.
- When a counter reaches its debounce limit we publish the appropriate event
  (USER_ENGAGED / USER_DISENGAGED) and update internal state.
- ``time_since_last_engagement`` gives the attention-seeker a clock to decide
  when to escalate through its tiers.
"""

from __future__ import annotations

import logging
import time

from lelamp.core.event_bus import EventBus, EventType, LampEvent

logger = logging.getLogger(__name__)


class EngagementTracker:
    """Debounced gaze-to-engagement converter.

    Parameters
    ----------
    event_bus:
        Shared event bus; ``USER_ENGAGED`` / ``USER_DISENGAGED`` are published
        here when the debounce thresholds are crossed.
    settings:
        Application settings object (must expose ``ENGAGEMENT_THRESHOLD``,
        ``ENGAGEMENT_DEBOUNCE_FRAMES``, ``DISENGAGEMENT_DEBOUNCE_FRAMES``).
    """

    def __init__(self, event_bus: EventBus, settings) -> None:
        self._bus = event_bus
        self._settings = settings

        # Engagement state
        self._engaged: bool = False
        self._last_engagement_time: float = time.monotonic()

        # Rolling frame counters for debounce
        self._engage_counter: int = 0
        self._disengage_counter: int = 0

        # Latest raw score (for diagnostics / dashboard)
        self._last_score: float = 0.0

        logger.debug(
            "EngagementTracker: threshold=%.2f engage_debounce=%d disengage_debounce=%d",
            settings.ENGAGEMENT_THRESHOLD,
            settings.ENGAGEMENT_DEBOUNCE_FRAMES,
            settings.DISENGAGEMENT_DEBOUNCE_FRAMES,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def on_gaze_reading(self, gaze_reading: dict) -> None:
        """Process one raw gaze reading frame.

        Parameters
        ----------
        gaze_reading:
            Dict with at minimum ``{"score": float}``.  Additional keys
            (e.g. ``"landmarks"``) are forwarded in published event payloads.
        """
        score: float = float(gaze_reading.get("score", 0.0))
        self._last_score = score
        threshold: float = self._settings.ENGAGEMENT_THRESHOLD

        if score >= threshold:
            # Frame indicates engagement
            self._engage_counter += 1
            self._disengage_counter = 0  # reset opposing counter

            if (
                not self._engaged
                and self._engage_counter >= self._settings.ENGAGEMENT_DEBOUNCE_FRAMES
            ):
                await self._fire_engaged(score, gaze_reading)

        else:
            # Frame indicates disengagement
            self._disengage_counter += 1
            self._engage_counter = 0  # reset opposing counter

            if (
                self._engaged
                and self._disengage_counter >= self._settings.DISENGAGEMENT_DEBOUNCE_FRAMES
            ):
                await self._fire_disengaged(score, gaze_reading)

    def time_since_last_engagement(self) -> float:
        """Return seconds elapsed since the most recent USER_ENGAGED event."""
        return time.monotonic() - self._last_engagement_time

    def is_engaged(self) -> bool:
        """Return ``True`` if the tracker believes the user is currently engaged."""
        return self._engaged

    @property
    def last_score(self) -> float:
        """The most recently received raw gaze score."""
        return self._last_score

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _fire_engaged(self, score: float, raw: dict) -> None:
        """Mark engaged and publish USER_ENGAGED event."""
        self._engaged = True
        self._last_engagement_time = time.monotonic()
        self._engage_counter = 0
        self._disengage_counter = 0

        payload: dict = {"score": score}
        if "landmarks" in raw:
            payload["landmarks"] = raw["landmarks"]

        logger.info("EngagementTracker: USER_ENGAGED  (score=%.3f)", score)
        await self._bus.publish(LampEvent(EventType.USER_ENGAGED, payload))

    async def _fire_disengaged(self, score: float, raw: dict) -> None:
        """Mark disengaged and publish USER_DISENGAGED event."""
        self._engaged = False
        self._engage_counter = 0
        self._disengage_counter = 0

        payload: dict = {"score": score}
        if "landmarks" in raw:
            payload["landmarks"] = raw["landmarks"]

        logger.info("EngagementTracker: USER_DISENGAGED  (score=%.3f)", score)
        await self._bus.publish(LampEvent(EventType.USER_DISENGAGED, payload))
