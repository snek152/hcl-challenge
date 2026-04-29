"""
lelamp/behavior/behavior_scheduler.py
───────────────────────────────────────
BehaviorScheduler — translates high-level intents into concrete hardware
command sequences, respecting the InterruptionGuard and command priorities.

Design
------
- A ``BEHAVIOR_PROFILES`` mapping defines the canonical ``BehaviorCommand``
  for every ``BehaviorIntent``.  New intents only need a new entry here.
- Commands have integer priorities; a new command can only preempt the current
  one if its priority is strictly higher.
- When the InterruptionGuard is active and the incoming command has audio or
  servo movement, the command is queued with a 3-second TTL expiry.  On queue
  drain the scheduler re-evaluates whether suppression has lifted.
- Face tracking maps normalised (0-1) face coordinates to pan/tilt angles
  using a simple linear mapping with clamped output ranges.
- Servo movement and LED effects are issued concurrently via ``asyncio.gather``
  to minimise end-to-end latency.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from lelamp.hardware.base import (
    AbstractAudioController,
    AbstractLEDController,
    AbstractServoController,
    BehaviorCommand,
    BehaviorIntent,
    LEDEffect,
    ServoPosition,
)
from lelamp.behavior.interruption_guard import InterruptionGuard

logger = logging.getLogger(__name__)

# ── Behavior profiles ─────────────────────────────────────────────────────────

BEHAVIOR_PROFILES: dict[BehaviorIntent, BehaviorCommand] = {
    BehaviorIntent.IDLE: BehaviorCommand(
        intent=BehaviorIntent.IDLE,
        priority=0,
        servo_target=ServoPosition(),          # home — neutral upright pose
        led_effect=LEDEffect.BREATHE,
        led_color=(255, 200, 100),              # warm white
        audio_clip=None,
        duration_ms=2000,
    ),
    BehaviorIntent.GREET: BehaviorCommand(
        intent=BehaviorIntent.GREET,
        priority=5,
        servo_target=ServoPosition(tilt=15, roll=10),  # friendly forward tilt
        led_effect=LEDEffect.PULSE,
        led_color=(255, 220, 180),              # brighter warm white
        audio_clip=None,
        duration_ms=1000,
    ),
    BehaviorIntent.TRACK_FACE: BehaviorCommand(
        intent=BehaviorIntent.TRACK_FACE,
        priority=3,
        servo_target=ServoPosition(),           # overridden per-frame in track_face()
        led_effect=LEDEffect.SOLID,
        led_color=(200, 220, 255),              # cool blue-white for active tracking
        audio_clip=None,
        duration_ms=200,
    ),
    BehaviorIntent.SCAN_SCENE: BehaviorCommand(
        intent=BehaviorIntent.SCAN_SCENE,
        priority=2,
        servo_target=ServoPosition(pan=0, tilt=5),
        led_effect=LEDEffect.SWEEP,
        led_color=(100, 200, 255),              # scanning blue
        audio_clip=None,
        duration_ms=4000,
    ),
    BehaviorIntent.CONVERSE: BehaviorCommand(
        intent=BehaviorIntent.CONVERSE,
        priority=6,
        servo_target=ServoPosition(tilt=10),    # attentive forward lean
        led_effect=LEDEffect.PULSE,
        led_color=(180, 255, 180),              # soft green — "listening"
        audio_clip=None,
        duration_ms=500,
    ),
    BehaviorIntent.SEEK_ATTENTION_1: BehaviorCommand(
        intent=BehaviorIntent.SEEK_ATTENTION_1,
        priority=1,
        servo_target=ServoPosition(pan=20),     # slight look-away nudge
        led_effect=LEDEffect.PULSE,
        led_color=(255, 200, 100),              # warm
        audio_clip=None,
        duration_ms=600,
    ),
    BehaviorIntent.SEEK_ATTENTION_2: BehaviorCommand(
        intent=BehaviorIntent.SEEK_ATTENTION_2,
        priority=2,
        servo_target=ServoPosition(pan=15, tilt=-10, roll=5),
        led_effect=LEDEffect.SWEEP,
        led_color=(255, 160, 40),               # amber
        audio_clip="chime_soft",
        duration_ms=800,
    ),
    BehaviorIntent.SEEK_ATTENTION_3: BehaviorCommand(
        intent=BehaviorIntent.SEEK_ATTENTION_3,
        priority=3,
        servo_target=ServoPosition(pan=-45, tilt=10),
        led_effect=LEDEffect.SWEEP,
        led_color=(255, 80, 20),                # vivid orange
        audio_clip="chime_attention",
        duration_ms=500,
    ),
    BehaviorIntent.HOME: BehaviorCommand(
        intent=BehaviorIntent.HOME,
        priority=10,                            # highest — always executes
        servo_target=ServoPosition(),
        led_effect=LEDEffect.SOLID,
        led_color=(80, 80, 80),                 # dim white during home
        audio_clip=None,
        duration_ms=800,
    ),
}


# ── Queued command for deferred execution ─────────────────────────────────────

@dataclass
class _QueuedCommand:
    intent: BehaviorIntent
    queued_at: float
    ttl_s: float = 3.0

    def is_expired(self) -> bool:
        return (time.monotonic() - self.queued_at) > self.ttl_s


# ── Face tracking geometry constants ─────────────────────────────────────────

# Map normalised x (0=left, 1=right) → pan angle degrees
_FACE_PAN_MIN: float = -45.0
_FACE_PAN_MAX: float = 45.0

# Map normalised y (0=top, 1=bottom) → tilt angle degrees
_FACE_TILT_AT_TOP: float = 30.0     # face at top of frame → lamp tilts up
_FACE_TILT_AT_BOTTOM: float = -20.0  # face at bottom → lamp tilts down

# Smoothing: how fast to slew toward the target (0-1; 1 = instant)
_FACE_TRACK_ALPHA: float = 0.4


class BehaviorScheduler:
    """Translates high-level intents into concurrent hardware command sequences.

    Parameters
    ----------
    servo:
        Six-DOF servo controller.
    led:
        LED ring controller.
    audio:
        Audio/TTS controller.
    interruption_guard:
        Guard that reports whether outputs should be suppressed.
    """

    def __init__(
        self,
        servo: AbstractServoController,
        led: AbstractLEDController,
        audio: AbstractAudioController,
        interruption_guard: InterruptionGuard,
    ) -> None:
        self._servo = servo
        self._led = led
        self._audio = audio
        self._guard = interruption_guard

        self._current_priority: int = -1
        self._pending_queue: list[_QueuedCommand] = []

        # For face-tracking smoothing
        self._tracked_pan: float = 0.0
        self._tracked_tilt: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    async def execute(self, intent: BehaviorIntent) -> None:
        """Execute the hardware sequence for *intent*.

        If the guard is suppressed and the command involves audio or movement,
        the command is queued with a 3-second TTL.  Otherwise it executes
        immediately.  Lower-priority commands are silently dropped if a
        higher-priority one is running.
        """
        command = BEHAVIOR_PROFILES.get(intent)
        if command is None:
            logger.warning("BehaviorScheduler: unknown intent %s — skipping", intent.name)
            return

        # Suppression check: commands with audio or non-trivial movement are
        # queued; purely LED commands pass through so the lamp isn't completely
        # dead during suppression.
        has_audio = command.audio_clip is not None
        has_movement = (
            command.servo_target.pan != 0.0
            or command.servo_target.tilt != 0.0
            or command.servo_target.roll != 0.0
        )

        if self._guard.is_suppressed() and (has_audio or has_movement):
            logger.debug(
                "BehaviorScheduler: guard active — queuing %s (TTL=3 s)", intent.name
            )
            self._pending_queue.append(_QueuedCommand(intent=intent, queued_at=time.monotonic()))
            return

        if not self._is_preemptable(command.priority):
            logger.debug(
                "BehaviorScheduler: %s (priority=%d) preempted by current priority=%d — dropped",
                intent.name, command.priority, self._current_priority,
            )
            return

        await self._run_command(command)

        # Drain any non-expired queued commands now that execution finished
        await self._drain_queue()

    async def track_face(self, face_x_norm: float, face_y_norm: float) -> None:
        """Smoothly pan/tilt the lamp to follow a face at normalised coordinates.

        Parameters
        ----------
        face_x_norm:
            Horizontal position in frame: 0.0 = left edge, 1.0 = right edge.
        face_y_norm:
            Vertical position in frame:   0.0 = top edge,  1.0 = bottom edge.
        """
        # Linear mapping with clamping
        target_pan = _FACE_PAN_MIN + (face_x_norm * (_FACE_PAN_MAX - _FACE_PAN_MIN))
        target_tilt = (
            _FACE_TILT_AT_TOP
            + face_y_norm * (_FACE_TILT_AT_BOTTOM - _FACE_TILT_AT_TOP)
        )

        # Exponential smoothing to avoid jerky tracking
        self._tracked_pan += _FACE_TRACK_ALPHA * (target_pan - self._tracked_pan)
        self._tracked_tilt += _FACE_TRACK_ALPHA * (target_tilt - self._tracked_tilt)

        smooth_pos = ServoPosition(
            pan=self._tracked_pan,
            tilt=self._tracked_tilt,
        ).clamped()

        duration_ms = BEHAVIOR_PROFILES[BehaviorIntent.TRACK_FACE].duration_ms
        await self._servo.move_to(smooth_pos, duration_ms)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _is_preemptable(self, new_priority: int) -> bool:
        """Return ``True`` if *new_priority* is high enough to run now."""
        return new_priority >= self._current_priority

    async def _run_command(self, command: BehaviorCommand) -> None:
        """Execute a ``BehaviorCommand`` against the hardware."""
        prev_priority = self._current_priority
        self._current_priority = command.priority

        logger.debug(
            "BehaviorScheduler: executing %s (priority=%d, duration=%d ms)",
            command.intent.name,
            command.priority,
            command.duration_ms,
        )

        try:
            # Move servo and apply LED effect concurrently for minimum latency
            hardware_tasks: list = [
                self._servo.move_to(command.servo_target, command.duration_ms),
                self._apply_led(command),
            ]
            await asyncio.gather(*hardware_tasks, return_exceptions=True)

            # Audio is sequential after movement (avoids talking while still moving)
            if command.audio_clip and not self._guard.is_suppressed():
                await self._audio.play_clip(command.audio_clip)

        finally:
            self._current_priority = prev_priority

    async def _apply_led(self, command: BehaviorCommand) -> None:
        """Dispatch to the correct LED method based on ``command.led_effect``."""
        color = command.led_color
        duration = command.duration_ms

        if command.led_effect is LEDEffect.SOLID:
            await self._led.set_solid(*color)
        elif command.led_effect is LEDEffect.PULSE:
            period_ms = max(300, duration // 2)
            await self._led.pulse(color=color, period_ms=period_ms, count=2)
        elif command.led_effect is LEDEffect.BREATHE:
            await self._led.breathe(color=color, duration_ms=duration)
        elif command.led_effect is LEDEffect.SWEEP:
            await self._led.sweep(colors=[color], bpm=45.0)
        elif command.led_effect is LEDEffect.OFF:
            await self._led.off()
        else:
            logger.warning(
                "BehaviorScheduler: unhandled LED effect %s", command.led_effect
            )

    async def _drain_queue(self) -> None:
        """Execute non-expired queued commands if the guard has cleared."""
        if not self._pending_queue or self._guard.is_suppressed():
            return

        # Prune expired entries first
        self._pending_queue = [c for c in self._pending_queue if not c.is_expired()]

        while self._pending_queue and not self._guard.is_suppressed():
            queued = self._pending_queue.pop(0)
            if not queued.is_expired():
                logger.debug(
                    "BehaviorScheduler: draining queued intent %s", queued.intent.name
                )
                await self.execute(queued.intent)
