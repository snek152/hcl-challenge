"""
lelamp/hardware/servo_controller.py
────────────────────────────────────
Real servo controller for Raspberry Pi via PCA9685 (I²C PWM driver).

Six DOFs are mapped to PCA9685 channels 0-5:
    0 → pan    (−90° … +90°)
    1 → tilt   (−45° … +45°)
    2 → extend (0.0  … 1.0 normalised)
    3 → lift   (−30° … +30°)
    4 → roll   (−45° … +45°)
    5 → twist  (−90° … +90°)

Pulse widths follow the standard hobby-servo convention:
    500 µs → minimum (mapped to the axis' minimum angle / 0.0)
    2500 µs → maximum (mapped to the axis' maximum angle / 1.0)

Import fails gracefully — a clear ImportError is raised with instructions
when the adafruit-circuitpython-pca9685 package is not installed.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from lelamp.hardware.base import AbstractServoController, ServoPosition

logger = logging.getLogger(__name__)

# ── Hardware constants ────────────────────────────────────────────────────────

_I2C_ADDRESS = 0x40          # default PCA9685 address
_PWM_FREQUENCY = 50          # Hz (standard for hobby servos)
_PULSE_MIN_US = 500          # µs — full-minimum pulse
_PULSE_MAX_US = 2500         # µs — full-maximum pulse

# Smooth-move parameters
_MOVE_STEPS = 20

# Per-channel configuration: (min_value, max_value)
# For angular DOFs min/max are degrees; for extend they are 0.0/1.0.
_CHANNEL_CONFIG: list[tuple[float, float]] = [
    (-90.0,  90.0),   # 0 pan
    (-45.0,  45.0),   # 1 tilt
    (  0.0,   1.0),   # 2 extend
    (-30.0,  30.0),   # 3 lift
    (-45.0,  45.0),   # 4 roll
    (-90.0,  90.0),   # 5 twist
]


def _value_to_pulse_width_us(value: float, lo: float, hi: float) -> int:
    """Map *value* ∈ [lo, hi] to a pulse width in microseconds."""
    span = hi - lo if hi != lo else 1.0
    ratio = max(0.0, min(1.0, (value - lo) / span))
    return round(_PULSE_MIN_US + ratio * (_PULSE_MAX_US - _PULSE_MIN_US))


def _us_to_duty_cycle(pulse_us: int, pwm_freq: int = _PWM_FREQUENCY) -> int:
    """Convert a pulse width in µs to a 16-bit PCA9685 duty-cycle value."""
    period_us = 1_000_000 / pwm_freq
    return round((pulse_us / period_us) * 0xFFFF)


def _position_to_channels(pos: ServoPosition) -> list[int]:
    """Return a list of 16-bit duty-cycle values for channels 0-5."""
    values = [pos.pan, pos.tilt, pos.extend, pos.lift, pos.roll, pos.twist]
    duties: list[int] = []
    for val, (lo, hi) in zip(values, _CHANNEL_CONFIG):
        pw = _value_to_pulse_width_us(val, lo, hi)
        duties.append(_us_to_duty_cycle(pw))
    return duties


# ── Controller ────────────────────────────────────────────────────────────────


class RealServoController(AbstractServoController):
    """Drives the 6-DOF LeLamp servo array via a PCA9685 PWM driver.

    Parameters
    ----------
    i2c_address:
        I²C address of the PCA9685 (default 0x40).
    """

    def __init__(self, i2c_address: int = _I2C_ADDRESS) -> None:
        self._pca = self._init_pca9685(i2c_address)
        self._position = ServoPosition()

    # ── AbstractServoController ───────────────────────────────────────────────

    async def move_to(self, target: ServoPosition, duration_ms: int) -> None:
        target = target.clamped()
        start = self._position
        step_delay = max(0.0, duration_ms / 1000.0 / _MOVE_STEPS)

        for step in range(1, _MOVE_STEPS + 1):
            t = step / _MOVE_STEPS
            # Ease-in-out smoothstep
            t_smooth = t * t * (3.0 - 2.0 * t)
            interp = start.lerp(target, t_smooth)
            self._write_position(interp)
            await asyncio.sleep(step_delay)

        self._position = target
        self._write_position(target)

    def get_position(self) -> ServoPosition:
        return self._position

    async def home(self) -> None:
        await self.move_to(ServoPosition(), duration_ms=1000)
        logger.info("Servos homed — all DOFs at zero")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _write_position(self, pos: ServoPosition) -> None:
        """Push all six channel duty cycles to the PCA9685."""
        duties = _position_to_channels(pos)
        for ch, duty in enumerate(duties):
            self._pca.channels[ch].duty_cycle = duty
        self._position = pos

    @staticmethod
    def _init_pca9685(i2c_address: int) -> Any:
        """Initialise and return a PCA9685 instance.

        Raises
        ------
        ImportError
            When the adafruit-circuitpython-pca9685 package is not installed.
        """
        try:
            import board  # type: ignore
            import busio  # type: ignore
            import adafruit_pca9685  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Real servo hardware requires the Adafruit PCA9685 library.\n"
                "Install it with:\n"
                "    pip install adafruit-circuitpython-pca9685\n"
                "and make sure you are running on a Raspberry Pi with I²C enabled.\n"
                f"Original error: {exc}"
            ) from exc

        try:
            i2c = busio.I2C(board.SCL, board.SDA)
            pca = adafruit_pca9685.PCA9685(i2c, address=i2c_address)
            pca.frequency = _PWM_FREQUENCY
            logger.info(
                "PCA9685 initialised at 0x%02X, %d Hz", i2c_address, _PWM_FREQUENCY
            )
            return pca
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialise PCA9685 at address 0x{i2c_address:02X}: {exc}"
            ) from exc
