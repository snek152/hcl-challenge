"""
lelamp/hardware/mock
─────────────────────
Terminal-visual mock implementations of all hardware interfaces.

These are used in ``hardware_mode="mock"`` (Mac / CI) and produce richly
coloured terminal output instead of driving real hardware.
"""

from lelamp.hardware.mock.mock_servo import MockServoController
from lelamp.hardware.mock.mock_led import MockLEDController
from lelamp.hardware.mock.mock_audio import MockAudioController

__all__ = [
    "MockServoController",
    "MockLEDController",
    "MockAudioController",
]
