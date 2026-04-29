"""
lelamp/behavior/attention_seeker.py
─────────────────────────────────────
AttentionSeeker — escalating 3-tier re-engagement behaviour sequences.

Design
------
Each tier is an ``async`` coroutine that can be cancelled cleanly via an
``asyncio.Event``.  The seeker moves through tiers in order, pausing between
each to check whether the user re-engaged.  If ``cancel()`` is called at any
point (e.g. because ``EngagementTracker`` fired ``USER_ENGAGED``) the active
coroutine returns early on its next checkpoint.

Tier overview
─────────────
  Tier 1 — Subtle:     gentle pan left/right + warm LED pulse.  No sound.
  Tier 2 — Moderate:   curious tilt + amber colour shift + soft chime.
  Tier 3 — Expressive: wide sweep + full sweeping colour + attention chime.
"""

from __future__ import annotations

import asyncio
import logging

from lelamp.hardware.base import (
    AbstractAudioController,
    AbstractLEDController,
    AbstractServoController,
    LEDEffect,
    ServoPosition,
)
from lelamp.core.event_bus import EventBus

logger = logging.getLogger(__name__)

# ── Pre-defined servo sequences ───────────────────────────────────────────────

#: Gentle left-right pan used in tier 1.
SUBTLE_PAN_SEQUENCE: list[ServoPosition] = [
    ServoPosition(pan=-20),
    ServoPosition(pan=20),
    ServoPosition(pan=0),
]

#: Curious head-tilt used in tier 2.
CURIOUS_TILT: ServoPosition = ServoPosition(pan=15, tilt=-10, roll=5)

#: Wide dramatic sweep used in tier 3.
EXPRESSIVE_SWEEP: list[ServoPosition] = [
    ServoPosition(pan=-45, tilt=10),
    ServoPosition(pan=45, tilt=-10),
    ServoPosition(),  # home
]

# Durations (ms) per movement within each tier
_TIER1_MOVE_MS: int = 600
_TIER2_MOVE_MS: int = 800
_TIER3_MOVE_MS: int = 500   # faster, more dramatic


class AttentionSeeker:
    """Drives escalating re-engagement behaviours when the user looks away.

    Parameters
    ----------
    servo:
        Six-DOF servo controller.
    led:
        LED ring controller.
    audio:
        Audio/TTS controller.
    event_bus:
        Used only for future extensibility (e.g. emitting ATTENTION_SEEK events).
    """

    def __init__(
        self,
        servo: AbstractServoController,
        led: AbstractLEDController,
        audio: AbstractAudioController,
        event_bus: EventBus,
    ) -> None:
        self._servo = servo
        self._led = led
        self._audio = audio
        self._bus = event_bus

        self._cancel_event: asyncio.Event = asyncio.Event()
        self._running: bool = False

    # ── Public API ────────────────────────────────────────────────────────────

    async def start_sequence(self) -> None:
        """Run all three attention-seeking tiers in order.

        Each tier is awaited in sequence.  Between tiers a cancellation check
        ensures we abort immediately if the user re-engaged.  After all tiers
        complete (or the sequence is cancelled), the lamp returns to idle pose.
        """
        if self._running:
            logger.debug("AttentionSeeker: sequence already running; ignoring duplicate call")
            return

        self._running = True
        self._cancel_event.clear()
        logger.info("AttentionSeeker: starting attention sequence")

        try:
            # Tier 1
            await self._tier_1_subtle()
            if self._cancel_event.is_set():
                logger.info("AttentionSeeker: cancelled after tier 1")
                return

            # Tier 2
            await self._tier_2_moderate()
            if self._cancel_event.is_set():
                logger.info("AttentionSeeker: cancelled after tier 2")
                return

            # Tier 3
            await self._tier_3_expressive()
            if self._cancel_event.is_set():
                logger.info("AttentionSeeker: cancelled after tier 3")
                return

            logger.info("AttentionSeeker: all tiers exhausted — returning to idle pose")

        finally:
            self._running = False
            # Always restore home position and idle LED state
            await asyncio.gather(
                self._servo.home(),
                self._led.breathe((255, 200, 100), duration_ms=2000),
                return_exceptions=True,
            )

    def cancel(self) -> None:
        """Signal the active sequence to stop at its next checkpoint."""
        if self._running:
            logger.info("AttentionSeeker: cancel requested")
            self._cancel_event.set()

    def is_running(self) -> bool:
        """Return ``True`` while a sequence is executing."""
        return self._running

    # ── Tier implementations ──────────────────────────────────────────────────

    async def _tier_1_subtle(self) -> None:
        """Gentle pan left-right + warm LED pulse.  No audio."""
        logger.debug("AttentionSeeker: tier 1 — subtle")

        # Start LED pulse in background; it completes on its own schedule
        led_task = asyncio.create_task(
            self._led.pulse(color=(255, 200, 100), period_ms=1200, count=2)
        )

        for position in SUBTLE_PAN_SEQUENCE:
            if self._cancel_event.is_set():
                break
            await self._servo.move_to(position, _TIER1_MOVE_MS)
            # Brief pause between positions to look deliberate
            await self._interruptible_sleep(0.15)

        # Wait for LED task (or abandon it if cancelled)
        if not led_task.done():
            if self._cancel_event.is_set():
                led_task.cancel()
                await asyncio.gather(led_task, return_exceptions=True)
            else:
                await led_task

    async def _tier_2_moderate(self) -> None:
        """Curious tilt + warm-to-amber colour shift + soft chime."""
        logger.debug("AttentionSeeker: tier 2 — moderate")

        if self._cancel_event.is_set():
            return

        # Move to curious tilt and shift colour concurrently
        await asyncio.gather(
            self._servo.move_to(CURIOUS_TILT, _TIER2_MOVE_MS),
            self._led.sweep(
                colors=[(255, 200, 100), (255, 160, 40)],
                bpm=40.0,
            ),
            return_exceptions=True,
        )

        if self._cancel_event.is_set():
            return

        # Play chime after movement settles
        await self._audio.play_clip("chime_soft")

        # Hold curious tilt briefly
        await self._interruptible_sleep(0.5)

        # Settle to a slight lean before tier 3
        if not self._cancel_event.is_set():
            await self._servo.move_to(ServoPosition(tilt=5), _TIER2_MOVE_MS)

    async def _tier_3_expressive(self) -> None:
        """Full expressive sweep + dynamic colour cascade + attention chime."""
        logger.debug("AttentionSeeker: tier 3 — expressive")

        if self._cancel_event.is_set():
            return

        # Play the more prominent chime first to capture attention
        audio_task = asyncio.create_task(self._audio.play_clip("chime_attention"))

        # Sweep through all expressive positions
        for position in EXPRESSIVE_SWEEP:
            if self._cancel_event.is_set():
                break
            led_sweep_task = asyncio.create_task(
                self._led.sweep(
                    colors=[
                        (255, 80, 20),   # vivid orange
                        (200, 40, 180),  # magenta
                        (40, 160, 255),  # sky blue
                    ],
                    bpm=80.0,
                )
            )
            await self._servo.move_to(position, _TIER3_MOVE_MS)
            await self._interruptible_sleep(0.1)
            if not led_sweep_task.done():
                led_sweep_task.cancel()
                await asyncio.gather(led_sweep_task, return_exceptions=True)

        # Ensure audio finishes (or cancel it if we were interrupted)
        if not audio_task.done():
            if self._cancel_event.is_set():
                audio_task.cancel()
                await asyncio.gather(audio_task, return_exceptions=True)
            else:
                await asyncio.gather(audio_task, return_exceptions=True)

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _interruptible_sleep(self, seconds: float) -> None:
        """Sleep for *seconds* but wake early if ``_cancel_event`` is set."""
        try:
            await asyncio.wait_for(
                asyncio.shield(self._cancel_event.wait()),
                timeout=seconds,
            )
        except asyncio.TimeoutError:
            pass  # Normal path — slept the full duration without cancellation
