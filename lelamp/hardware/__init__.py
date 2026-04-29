"""
lelamp/hardware/__init__.py
────────────────────────────
Hardware factory.

Call :func:`create_hardware` with a mode string (``"mock"`` or ``"real"``) and
an optional settings/profile object to obtain concrete implementations of all
three abstract hardware interfaces.

Usage
-----
    from lelamp.hardware import create_hardware

    servo, led, audio = create_hardware("mock")
    await servo.home()
    await led.set_solid(0, 128, 255)
    await audio.speak("Hello, world!")
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rich.console import Console

from lelamp.hardware.base import (
    AbstractAudioController,
    AbstractLEDController,
    AbstractServoController,
)

logger = logging.getLogger(__name__)

# Type alias for the 3-tuple returned by the factory
HardwareTuple = tuple[
    AbstractServoController,
    AbstractLEDController,
    AbstractAudioController,
]


def create_hardware(
    hardware_mode: str,
    settings: Optional[Any] = None,
    *,
    console: Optional[Console] = None,
) -> HardwareTuple:
    """Instantiate and return concrete hardware implementations.

    Parameters
    ----------
    hardware_mode:
        ``"mock"`` — rich terminal mocks suitable for Mac / CI development.
        ``"real"`` — Raspberry Pi implementations using PCA9685, rpi_ws281x,
                     pyttsx3, and the SpeechRecognition library.
    settings:
        Optional ``config.settings.Settings`` instance.  When provided, its
        attributes are forwarded to implementations that consume them (e.g.
        ``led_brightness``, ``speech_rate``).  Pass ``None`` to use defaults.
    console:
        Optional ``rich.console.Console`` shared by all mock implementations
        so their output is interleaved correctly.  A new Console is created
        when not supplied.

    Returns
    -------
    tuple[AbstractServoController, AbstractLEDController, AbstractAudioController]

    Raises
    ------
    ValueError
        If *hardware_mode* is not ``"mock"`` or ``"real"``.
    ImportError
        If ``hardware_mode="real"`` but the required Pi libraries are absent.
    """
    if hardware_mode == "mock":
        return _create_mock(console=console)
    elif hardware_mode == "real":
        return _create_real(settings=settings)
    else:
        raise ValueError(
            f"Unknown hardware_mode {hardware_mode!r}. "
            "Valid values: 'mock', 'real'."
        )


# ── Private factory helpers ───────────────────────────────────────────────────


def _create_mock(console: Optional[Console]) -> HardwareTuple:
    """Build all three mock implementations sharing a single Console."""
    from lelamp.hardware.mock.mock_servo import MockServoController
    from lelamp.hardware.mock.mock_led import MockLEDController
    from lelamp.hardware.mock.mock_audio import MockAudioController

    shared_console = console or Console()
    logger.info("Hardware mode: MOCK (rich terminal visualisation)")

    servo: AbstractServoController = MockServoController(console=shared_console)
    led: AbstractLEDController = MockLEDController(console=shared_console)
    audio: AbstractAudioController = MockAudioController(console=shared_console)

    return servo, led, audio


def _create_real(settings: Optional[Any]) -> HardwareTuple:
    """Build all three real Pi implementations."""
    from lelamp.hardware.servo_controller import RealServoController
    from lelamp.hardware.led_controller import RealLEDController
    from lelamp.hardware.audio_controller import RealAudioController

    logger.info("Hardware mode: REAL (Raspberry Pi peripherals)")

    # Extract optional overrides from settings
    i2c_address: int = getattr(settings, "SERVO_I2C_ADDRESS", 0x40)
    led_brightness: int = getattr(settings, "LED_BRIGHTNESS", 128)
    speech_rate: int = getattr(settings, "TTS_SPEECH_RATE", 160)

    servo: AbstractServoController = RealServoController(i2c_address=i2c_address)
    led: AbstractLEDController = RealLEDController(brightness=led_brightness)
    audio: AbstractAudioController = RealAudioController(speech_rate=speech_rate)

    return servo, led, audio
