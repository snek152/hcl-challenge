"""
lelamp/hardware/mock/mock_led.py
────────────────────────────────
Rich terminal mock for the 24-LED NeoPixel ring.

The ring is rendered in the terminal as three arc-rows of coloured Unicode
circle characters (●).  Each effect animates the ring live using asyncio.sleep
between frames so the terminal display updates smoothly.
"""

from __future__ import annotations

import asyncio
import math
from typing import Sequence

from rich.console import Console
from rich.style import Style
from rich.text import Text

from lelamp.hardware.base import AbstractLEDController

# ── Ring geometry ─────────────────────────────────────────────────────────────

LED_COUNT = 24      # total LEDs in the ring

# Indices for each display row (bottom arc → top arc → bottom arc).
# Row 0 is the wide bottom arc, row 1 the narrow middle arcs, row 2 the top.
_ROW_INDICES: list[list[int]] = [
    [23, 0, 1, 2, 3, 4, 5, 6, 7],          # bottom arc  (9 LEDs)
    [22, 8],                                 # left/right sides (2)
    [21, 9],                                 # left/right sides (2)
    [20, 10],                                # left/right sides (2)
    [19, 11],                                # left/right sides (2)
    [18, 17, 16, 15, 14, 13, 12, 11, 10],  # top arc     (9 LEDs)
]

# Re-define rows so they look like a clean ring (6 rows × variable width)
_DISPLAY_ROWS: list[list[int]] = [
    [20, 21, 22, 23, 0, 1, 2, 3],    # bottom arc
    [19, 4],
    [18, 5],
    [17, 6],
    [16, 7],
    [15, 14, 13, 12, 11, 10, 9, 8],  # top arc
]

_LED_CHAR = "●"
_OFF_COLOR = (30, 30, 30)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def _scale(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Scale an RGB colour by *factor* ∈ [0, 1]."""
    f = max(0.0, min(1.0, factor))
    return (round(color[0] * f), round(color[1] * f), round(color[2] * f))


class _Ring:
    """Mutable array of 24 LED colours with a terminal renderer."""

    def __init__(self) -> None:
        self._leds: list[tuple[int, int, int]] = [_OFF_COLOR] * LED_COUNT

    def set_all(self, color: tuple[int, int, int]) -> None:
        self._leds = [color] * LED_COUNT

    def set(self, index: int, color: tuple[int, int, int]) -> None:
        self._leds[index % LED_COUNT] = color

    def get(self, index: int) -> tuple[int, int, int]:
        return self._leds[index % LED_COUNT]

    def render(self, console: Console, label: str = "") -> None:
        """Print the ring to *console*."""
        lines: list[Text] = []
        for row in _DISPLAY_ROWS:
            # calculate indent to centre the row
            indent = " " * ((LED_COUNT // 2 - len(row)) * 2)
            line = Text(indent)
            for i, idx in enumerate(row):
                r, g, b = self._leds[idx]
                hex_col = _rgb_to_hex(r, g, b)
                line.append(_LED_CHAR, style=Style(color=hex_col))
                if i < len(row) - 1:
                    line.append(" ")
            lines.append(line)

        if label:
            console.print(f"[dim]{label}[/dim]")
        for line in lines:
            console.print(line)
        console.print()


# ── Controller ────────────────────────────────────────────────────────────────


class MockLEDController(AbstractLEDController):
    """Terminal-visual mock of the 24-LED NeoPixel ring."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()
        self._ring = _Ring()

    # ── AbstractLEDController ─────────────────────────────────────────────────

    async def set_solid(
        self, r: int, g: int, b: int, brightness: float = 1.0
    ) -> None:
        color = _scale((r, g, b), brightness)
        self._ring.set_all(color)
        self._ring.render(
            self._console,
            label=f"SOLID  rgb({r},{g},{b})  brightness={brightness:.0%}",
        )

    async def pulse(
        self,
        color: tuple[int, int, int],
        period_ms: int,
        count: int,
    ) -> None:
        half_period_s = period_ms / 1000.0 / 2.0
        steps = max(4, period_ms // 50)
        step_delay = half_period_s / steps

        for cycle in range(count):
            # Fade in
            for s in range(steps + 1):
                brightness = s / steps
                self._ring.set_all(_scale(color, brightness))
                self._ring.render(
                    self._console,
                    label=f"PULSE  cycle {cycle + 1}/{count}  ▲ {brightness:.0%}",
                )
                await asyncio.sleep(step_delay)
            # Fade out
            for s in range(steps, -1, -1):
                brightness = s / steps
                self._ring.set_all(_scale(color, brightness))
                self._ring.render(
                    self._console,
                    label=f"PULSE  cycle {cycle + 1}/{count}  ▼ {brightness:.0%}",
                )
                await asyncio.sleep(step_delay)

        self._ring.set_all(_OFF_COLOR)
        self._ring.render(self._console, label="PULSE  done")

    async def sweep(
        self,
        colors: list[tuple[int, int, int]],
        bpm: float,
    ) -> None:
        if not colors:
            return

        beat_s = 60.0 / max(1.0, bpm)
        frames_per_beat = max(4, round(beat_s / 0.05))  # ~50 ms per frame
        frame_delay = beat_s / frames_per_beat
        total_frames = frames_per_beat * len(colors) * 2   # two full sweeps

        band_size = max(1, LED_COUNT // 4)

        for frame in range(total_frames):
            offset = frame % LED_COUNT
            color_idx = (frame // frames_per_beat) % len(colors)
            primary = colors[color_idx]
            secondary = colors[(color_idx + 1) % len(colors)]

            for i in range(LED_COUNT):
                dist = (i - offset) % LED_COUNT
                if dist < band_size:
                    # blend from primary to secondary across band
                    t = dist / band_size
                    r = round(primary[0] * (1 - t) + secondary[0] * t)
                    g = round(primary[1] * (1 - t) + secondary[1] * t)
                    b = round(primary[2] * (1 - t) + secondary[2] * t)
                    self._ring.set(i, (r, g, b))
                else:
                    # dim background
                    self._ring.set(i, _scale(secondary, 0.08))

            self._ring.render(
                self._console,
                label=f"SWEEP  {bpm:.0f} bpm  frame {frame + 1}/{total_frames}",
            )
            await asyncio.sleep(frame_delay)

    async def breathe(
        self,
        color: tuple[int, int, int],
        duration_ms: int,
    ) -> None:
        steps = max(20, duration_ms // 50)
        step_delay = duration_ms / 1000.0 / steps

        for s in range(steps):
            # Full sine wave over duration: 0 → π → 0 maps to 0 → 1 → 0
            theta = math.pi * s / steps
            brightness = (1.0 - math.cos(theta)) / 2.0  # smooth 0→1→0
            self._ring.set_all(_scale(color, brightness))
            self._ring.render(
                self._console,
                label=f"BREATHE  {brightness:.0%}  {'▓' * round(brightness * 10)}{'░' * (10 - round(brightness * 10))}",
            )
            await asyncio.sleep(step_delay)

        self._ring.set_all(_OFF_COLOR)
        self._ring.render(self._console, label="BREATHE  done")

    async def off(self) -> None:
        self._ring.set_all(_OFF_COLOR)
        self._ring.render(self._console, label="OFF")
