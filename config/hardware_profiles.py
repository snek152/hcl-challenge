"""
config/hardware_profiles.py
────────────────────────────
Hardware profile definitions for the LeLamp project.

Two profiles are defined:
  - PI_PROFILE  : Raspberry Pi with real peripherals (picamera2, servos, LEDs).
  - MAC_PROFILE : macOS development machine using cv2 + mock drivers.

Usage
-----
    from config.hardware_profiles import get_profile

    profile = get_profile("mock")   # or "real"
    camera_backend = profile["camera_backend"]
"""

from __future__ import annotations

from typing import Any

# ── Profile definitions ───────────────────────────────────────────────────────

PI_PROFILE: dict[str, Any] = {
    # Camera
    "camera_backend": "picamera2",
    "camera_mock": False,
    # Servo / motor control via PCA9685 I²C PWM driver
    "servo_mock": False,
    "servo_driver": "adafruit_pca9685",
    "servo_channel_pan": 0,   # PCA9685 channel for pan axis
    "servo_channel_tilt": 1,  # PCA9685 channel for tilt axis
    "servo_pan_range_deg": (-90, 90),
    "servo_tilt_range_deg": (-30, 45),
    # NeoPixel / WS281x LED ring
    "led_mock": False,
    "led_driver": "rpi_ws281x",
    "led_pin": 18,            # GPIO pin (PCM/PWM)
    "led_count": 12,
    "led_brightness": 128,    # 0-255
    # Audio
    "audio_mock": False,
    "audio_sample_rate": 16000,
    "audio_chunk_ms": 30,     # VAD frame size — must be 10/20/30 ms
    "tts_engine": "pyttsx3",
    # System
    "platform": "pi",
    "use_gpu": False,         # Pi 4/5 uses CPU for inference
}

MAC_PROFILE: dict[str, Any] = {
    # Camera
    "camera_backend": "cv2",
    "camera_mock": False,     # cv2 talks to the real webcam on Mac
    # Servo — mocked; writes are no-ops logged to console
    "servo_mock": True,
    "servo_driver": None,
    "servo_channel_pan": 0,
    "servo_channel_tilt": 1,
    "servo_pan_range_deg": (-90, 90),
    "servo_tilt_range_deg": (-30, 45),
    # LED — mocked; colour changes are logged, not written to hardware
    "led_mock": True,
    "led_driver": None,
    "led_pin": None,
    "led_count": 12,
    "led_brightness": 128,
    # Audio
    "audio_mock": False,      # PyAudio works on Mac natively
    "audio_sample_rate": 16000,
    "audio_chunk_ms": 30,
    "tts_engine": "pyttsx3",
    # System
    "platform": "mac",
    "use_gpu": False,         # set True if running on Apple Silicon with CoreML support
}

# ── Dispatch ──────────────────────────────────────────────────────────────────

_PROFILES: dict[str, dict[str, Any]] = {
    "real": PI_PROFILE,
    "mock": MAC_PROFILE,
}


def get_profile(hardware_mode: str) -> dict[str, Any]:
    """Return the hardware profile dict for *hardware_mode*.

    Parameters
    ----------
    hardware_mode:
        ``"real"`` for a Raspberry Pi with physical peripherals,
        ``"mock"`` for a macOS / CI development environment.

    Returns
    -------
    dict
        A shallow copy of the matching profile so callers cannot mutate the
        module-level constants.

    Raises
    ------
    ValueError
        If *hardware_mode* is not ``"real"`` or ``"mock"``.
    """
    try:
        return dict(_PROFILES[hardware_mode])
    except KeyError:
        raise ValueError(
            f"Unknown hardware_mode {hardware_mode!r}. "
            f"Valid options: {list(_PROFILES)}"
        ) from None
