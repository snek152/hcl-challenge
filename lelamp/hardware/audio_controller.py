"""
lelamp/hardware/audio_controller.py
─────────────────────────────────────
Real audio controller for Raspberry Pi.

Stack:
    TTS        — pyttsx3 (offline, runs in a thread executor)
    Playback   — pygame.mixer.Sound for WAV files
    STT        — SpeechRecognition with Google Web Speech API as the primary
                 recogniser; falls back to pyttsx3-offline-only silence when
                 there is no network.

All blocking calls run via asyncio.get_event_loop().run_in_executor so the
async event loop is never stalled.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from lelamp.hardware.base import AbstractAudioController

logger = logging.getLogger(__name__)

_SOUNDS_DIR = Path(__file__).resolve().parents[3] / "assets" / "sounds"
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lelamp_audio_real")


class RealAudioController(AbstractAudioController):
    """Drives TTS, clip playback, and STT on Raspberry Pi.

    Parameters
    ----------
    speech_rate:
        Words per minute for the pyttsx3 TTS engine (default 160).
    """

    def __init__(self, speech_rate: int = 160) -> None:
        self._speaking = False
        self._tts_lock = threading.Lock()
        self._speech_rate = speech_rate
        self._tts_engine = self._init_tts()
        self._pygame_ok = self._init_pygame()

    # ── AbstractAudioController ───────────────────────────────────────────────

    async def speak(self, text: str) -> None:
        self._speaking = True
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(_EXECUTOR, self._blocking_speak, text)
        finally:
            self._speaking = False

    async def play_clip(self, clip_name: str) -> None:
        if not self._pygame_ok:
            logger.warning("pygame not available — cannot play clip %r", clip_name)
            return

        candidates = [
            _SOUNDS_DIR / clip_name,
            _SOUNDS_DIR / f"{clip_name}.wav",
            _SOUNDS_DIR / f"{clip_name}.ogg",
        ]
        clip_path: Optional[Path] = None
        for candidate in candidates:
            if candidate.is_file():
                clip_path = candidate
                break

        if clip_path is None:
            logger.warning("Audio clip not found: %r (searched %s)", clip_name, _SOUNDS_DIR)
            return

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_EXECUTOR, self._blocking_play, clip_path)

    async def listen(self, timeout_s: float) -> Optional[str]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_EXECUTOR, self._blocking_listen, timeout_s)

    def is_speaking(self) -> bool:
        return self._speaking

    # ── Blocking helpers ──────────────────────────────────────────────────────

    def _blocking_speak(self, text: str) -> None:
        with self._tts_lock:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception as exc:
                logger.error("TTS speak error: %s", exc)

    def _blocking_play(self, path: Path) -> None:
        try:
            import pygame  # type: ignore

            sound = pygame.mixer.Sound(str(path))
            channel = sound.play()
            if channel:
                import time
                while channel.get_busy():
                    time.sleep(0.05)
        except Exception as exc:
            logger.error("Clip playback error (%s): %s", path, exc)

    def _blocking_listen(self, timeout_s: float) -> Optional[str]:
        try:
            import speech_recognition as sr  # type: ignore
        except ImportError:
            logger.error("speech_recognition not installed — listen() unavailable")
            return None

        recogniser = sr.Recognizer()
        recogniser.energy_threshold = 300
        recogniser.dynamic_energy_threshold = True

        try:
            with sr.Microphone() as source:
                recogniser.adjust_for_ambient_noise(source, duration=0.3)
                try:
                    audio = recogniser.listen(
                        source,
                        timeout=timeout_s,
                        phrase_time_limit=10.0,
                    )
                except sr.WaitTimeoutError:
                    return None

            # Primary: Google Web Speech API
            try:
                return recogniser.recognize_google(audio)
            except sr.UnknownValueError:
                return None
            except sr.RequestError as exc:
                logger.warning("Google STT failed (no internet?): %s", exc)
                # Offline fallback: Sphinx if installed, else None
                try:
                    return recogniser.recognize_sphinx(audio)
                except Exception:
                    return None

        except Exception as exc:
            logger.error("listen() error: %s", exc)
            return None

    # ── Initialisation helpers ────────────────────────────────────────────────

    def _init_tts(self):
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", self._speech_rate)
            engine.setProperty("volume", 0.9)
            return engine
        except Exception as exc:
            raise RuntimeError(
                f"pyttsx3 TTS engine failed to initialise: {exc}\n"
                "Install with: pip install pyttsx3"
            ) from exc

    @staticmethod
    def _init_pygame() -> bool:
        try:
            import pygame  # type: ignore

            if not pygame.mixer.get_init():
                pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
                pygame.mixer.init()
            return True
        except Exception as exc:
            logger.warning("pygame.mixer init failed — clip playback disabled: %s", exc)
            return False
