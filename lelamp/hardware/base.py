"""
lelamp/hardware/base.py
───────────────────────
Abstract base interfaces for all LeLamp hardware subsystems.

All behavior code depends **only** on these interfaces.  Real (Raspberry Pi)
and mock (Mac/dev) implementations live in sibling modules and are wired
together by the factory in ``lelamp/hardware/__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Enumerations ──────────────────────────────────────────────────────────────


class LEDEffect(Enum):
    SOLID = "solid"
    PULSE = "pulse"
    SWEEP = "sweep"
    BREATHE = "breathe"
    OFF = "off"


class BehaviorIntent(Enum):
    IDLE = "idle"
    GREET = "greet"
    TRACK_FACE = "track_face"
    SCAN_SCENE = "scan_scene"
    CONVERSE = "converse"
    SEEK_ATTENTION_1 = "seek_attention_1"   # subtle
    SEEK_ATTENTION_2 = "seek_attention_2"   # moderate
    SEEK_ATTENTION_3 = "seek_attention_3"   # expressive
    HOME = "home"


# ── Data models ───────────────────────────────────────────────────────────────


@dataclass
class ServoPosition:
    """Desired pose expressed in degrees (or normalized 0-1 for *extend*)."""

    pan: float = 0.0      # degrees, -90 to +90  → channel 0
    tilt: float = 0.0     # degrees, -45 to +45  → channel 1
    extend: float = 0.0   # normalized 0.0-1.0   → channel 2
    lift: float = 0.0     # degrees, -30 to +30  → channel 3
    roll: float = 0.0     # degrees, -45 to +45  → channel 4
    twist: float = 0.0    # degrees, -90 to +90  → channel 5

    # ── Clamping helpers ──────────────────────────────────────────────────────

    def clamped(self) -> "ServoPosition":
        """Return a new :class:`ServoPosition` with all values clamped to
        their legal ranges.
        """
        return ServoPosition(
            pan=max(-90.0, min(90.0, self.pan)),
            tilt=max(-45.0, min(45.0, self.tilt)),
            extend=max(0.0, min(1.0, self.extend)),
            lift=max(-30.0, min(30.0, self.lift)),
            roll=max(-45.0, min(45.0, self.roll)),
            twist=max(-90.0, min(90.0, self.twist)),
        )

    def lerp(self, other: "ServoPosition", t: float) -> "ServoPosition":
        """Linearly interpolate between *self* and *other* by factor *t* ∈ [0, 1]."""
        t = max(0.0, min(1.0, t))
        return ServoPosition(
            pan=self.pan + (other.pan - self.pan) * t,
            tilt=self.tilt + (other.tilt - self.tilt) * t,
            extend=self.extend + (other.extend - self.extend) * t,
            lift=self.lift + (other.lift - self.lift) * t,
            roll=self.roll + (other.roll - self.roll) * t,
            twist=self.twist + (other.twist - self.twist) * t,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "pan": self.pan,
            "tilt": self.tilt,
            "extend": self.extend,
            "lift": self.lift,
            "roll": self.roll,
            "twist": self.twist,
        }


@dataclass
class BehaviorCommand:
    """A fully-specified directive for all hardware subsystems."""

    intent: BehaviorIntent
    priority: int                       # higher value can preempt lower
    servo_target: ServoPosition
    led_effect: LEDEffect
    led_color: tuple[int, int, int]     # RGB 0-255 each
    audio_clip: Optional[str]           # clip name or None
    duration_ms: int                    # overall duration of this command


# ── Abstract servo controller ─────────────────────────────────────────────────


class AbstractServoController(ABC):
    """Drive all six DOFs (pan, tilt, extend, lift, roll, twist)."""

    @abstractmethod
    async def move_to(self, target: ServoPosition, duration_ms: int) -> None:
        """Smoothly interpolate from the current position to *target* over
        *duration_ms* milliseconds.
        """

    @abstractmethod
    def get_position(self) -> ServoPosition:
        """Return the last-known (or current) :class:`ServoPosition`."""

    @abstractmethod
    async def home(self) -> None:
        """Drive all DOFs back to the zero / home position."""


# ── Abstract LED controller ───────────────────────────────────────────────────


class AbstractLEDController(ABC):
    """Control a ring of 24 NeoPixel / WS281x LEDs."""

    @abstractmethod
    async def set_solid(
        self, r: int, g: int, b: int, brightness: float = 1.0
    ) -> None:
        """Set all LEDs to a single colour at the given *brightness* (0–1)."""

    @abstractmethod
    async def pulse(
        self,
        color: tuple[int, int, int],
        period_ms: int,
        count: int,
    ) -> None:
        """Flash *color* on/off *count* times with *period_ms* per cycle."""

    @abstractmethod
    async def sweep(
        self,
        colors: list[tuple[int, int, int]],
        bpm: float,
    ) -> None:
        """Rotate a colour band around the ring at *bpm* beats per minute."""

    @abstractmethod
    async def breathe(
        self,
        color: tuple[int, int, int],
        duration_ms: int,
    ) -> None:
        """Slow sine-wave fade in/out for *duration_ms* milliseconds."""

    @abstractmethod
    async def off(self) -> None:
        """Turn all LEDs off."""


# ── Abstract audio controller ─────────────────────────────────────────────────


class AbstractAudioController(ABC):
    """Text-to-speech, sound playback, and speech recognition."""

    @abstractmethod
    async def speak(self, text: str) -> None:
        """Synthesise *text* to speech and play it through the speaker."""

    @abstractmethod
    async def play_clip(self, clip_name: str) -> None:
        """Play a pre-recorded audio clip identified by *clip_name*."""

    @abstractmethod
    async def listen(self, timeout_s: float) -> Optional[str]:
        """Record microphone input for up to *timeout_s* seconds and return
        the transcribed text, or ``None`` on silence / error.
        """

    @abstractmethod
    def is_speaking(self) -> bool:
        """Return ``True`` while TTS output is active."""
