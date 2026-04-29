"""
lelamp/hardware/led_controller.py
──────────────────────────────────
Real LED controller for Raspberry Pi NeoPixel (WS281x) ring.

Hardware specifics:
    LED_COUNT  = 24
    LED_PIN    = GPIO 18  (PCM clock — supports hardware PWM on Pi 4/5)
    LED_FREQ   = 800 kHz
    LED_DMA    = 10
    LED_INVERT = False

Import fails gracefully — a clear ImportError is raised when rpi_ws281x is
not installed.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from lelamp.hardware.base import AbstractLEDController

logger = logging.getLogger(__name__)

# ── Hardware constants ────────────────────────────────────────────────────────

LED_COUNT = 24
LED_PIN = 18
LED_FREQ_HZ = 800_000
LED_DMA = 10
LED_INVERT = False
LED_CHANNEL = 0


def _scale(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    f = max(0.0, min(1.0, factor))
    return (round(color[0] * f), round(color[1] * f), round(color[2] * f))


def _ws_color(lib: Any, color: tuple[int, int, int]) -> Any:
    """Convert an RGB tuple to a rpi_ws281x Color value."""
    return lib.Color(color[0], color[1], color[2])


# ── Controller ────────────────────────────────────────────────────────────────


class RealLEDController(AbstractLEDController):
    """Drives a 24-LED WS281x ring on Raspberry Pi via rpi_ws281x.

    Parameters
    ----------
    brightness:
        Global brightness scalar 0-255 applied at strip initialisation.
    """

    def __init__(self, brightness: int = 128) -> None:
        self._lib, self._strip = self._init_strip(brightness)

    # ── AbstractLEDController ─────────────────────────────────────────────────

    async def set_solid(
        self, r: int, g: int, b: int, brightness: float = 1.0
    ) -> None:
        color = _scale((r, g, b), brightness)
        ws_col = _ws_color(self._lib, color)
        for i in range(LED_COUNT):
            self._strip.setPixelColor(i, ws_col)
        self._strip.show()

    async def pulse(
        self,
        color: tuple[int, int, int],
        period_ms: int,
        count: int,
    ) -> None:
        half_period_s = period_ms / 1000.0 / 2.0
        steps = max(4, period_ms // 50)
        step_delay = half_period_s / steps

        for _ in range(count):
            # Fade in
            for s in range(steps + 1):
                self._fill(_scale(color, s / steps))
                await asyncio.sleep(step_delay)
            # Fade out
            for s in range(steps, -1, -1):
                self._fill(_scale(color, s / steps))
                await asyncio.sleep(step_delay)

        self._fill((0, 0, 0))

    async def sweep(
        self,
        colors: list[tuple[int, int, int]],
        bpm: float,
    ) -> None:
        if not colors:
            return

        beat_s = 60.0 / max(1.0, bpm)
        frame_delay = max(0.02, beat_s / max(4, LED_COUNT))
        total_frames = round(beat_s * len(colors) * 2 / frame_delay)
        band_size = max(1, LED_COUNT // 4)

        for frame in range(total_frames):
            offset = frame % LED_COUNT
            color_idx = (frame * len(colors) // total_frames) % len(colors)
            primary = colors[color_idx]
            secondary = colors[(color_idx + 1) % len(colors)]

            for i in range(LED_COUNT):
                dist = (i - offset) % LED_COUNT
                if dist < band_size:
                    t = dist / band_size
                    mixed = (
                        round(primary[0] * (1 - t) + secondary[0] * t),
                        round(primary[1] * (1 - t) + secondary[1] * t),
                        round(primary[2] * (1 - t) + secondary[2] * t),
                    )
                    self._strip.setPixelColor(i, _ws_color(self._lib, mixed))
                else:
                    self._strip.setPixelColor(
                        i, _ws_color(self._lib, _scale(secondary, 0.08))
                    )
            self._strip.show()
            await asyncio.sleep(frame_delay)

    async def breathe(
        self,
        color: tuple[int, int, int],
        duration_ms: int,
    ) -> None:
        steps = max(20, duration_ms // 50)
        step_delay = duration_ms / 1000.0 / steps

        for s in range(steps):
            theta = math.pi * s / steps
            brightness = (1.0 - math.cos(theta)) / 2.0
            self._fill(_scale(color, brightness))
            await asyncio.sleep(step_delay)

        self._fill((0, 0, 0))

    async def off(self) -> None:
        self._fill((0, 0, 0))

    # ── Private helpers ───────────────────────────────────────────────────────

    def _fill(self, color: tuple[int, int, int]) -> None:
        """Set all LEDs to *color* and push to hardware."""
        ws_col = _ws_color(self._lib, color)
        for i in range(LED_COUNT):
            self._strip.setPixelColor(i, ws_col)
        self._strip.show()

    @staticmethod
    def _init_strip(brightness: int) -> tuple[Any, Any]:
        """Initialise and return (rpi_ws281x module, PixelStrip instance).

        Raises
        ------
        ImportError
            When rpi_ws281x is not installed.
        """
        try:
            import rpi_ws281x as ws  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Real LED hardware requires the rpi_ws281x library.\n"
                "Install it with:\n"
                "    pip install rpi_ws281x\n"
                "and make sure you are running on a Raspberry Pi with PWM on GPIO 18.\n"
                f"Original error: {exc}"
            ) from exc

        try:
            strip = ws.PixelStrip(
                LED_COUNT,
                LED_PIN,
                LED_FREQ_HZ,
                LED_DMA,
                LED_INVERT,
                brightness,
                LED_CHANNEL,
            )
            strip.begin()
            logger.info(
                "WS281x strip initialised: %d LEDs on GPIO %d", LED_COUNT, LED_PIN
            )
            return ws, strip
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialise WS281x LED strip: {exc}"
            ) from exc
