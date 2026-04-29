"""
lelamp/hardware/mock/mock_audio.py
──────────────────────────────────
Mock audio controller for Mac / dev environments.

TTS is handled by pyttsx3 (run in a thread executor so the async event loop is
never blocked).  Clip playback delegates to pygame.mixer when available.
Speech recognition uses the SpeechRecognition library with the default
microphone.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from lelamp.hardware.base import AbstractAudioController

logger = logging.getLogger(__name__)

# Project-relative sounds directory
_SOUNDS_DIR = Path(__file__).resolve().parents[4] / "assets" / "sounds"

# Thread pool shared across all method calls (single worker avoids overlap)
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lelamp_audio")


def _init_pyttsx3():
    """Return a pyttsx3 engine or None if the library is not available."""
    try:
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        engine.setProperty("rate", 160)   # slightly slower than default for clarity
        engine.setProperty("volume", 0.9)
        return engine
    except Exception as exc:
        logger.warning("pyttsx3 unavailable — TTS will be visual-only: %s", exc)
        return None


def _init_pygame():
    """Return True and initialise pygame.mixer, or return False on failure."""
    try:
        import pygame  # type: ignore

        if not pygame.get_init():
            pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.init()
        return True
    except Exception as exc:
        logger.warning("pygame unavailable — clip playback will be visual-only: %s", exc)
        return False


class MockAudioController(AbstractAudioController):
    """Terminal-visual audio mock with real TTS (pyttsx3) and optional pygame."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()
        self._speaking = False
        self._tts_engine = _init_pyttsx3()
        self._pygame_ok = _init_pygame()
        self._tts_lock = threading.Lock()

    # ── AbstractAudioController ───────────────────────────────────────────────

    async def speak(self, text: str) -> None:
        """Print styled output then synthesise speech via pyttsx3."""
        label = Text()
        label.append("LeLamp", style="bold cyan")
        label.append(": ", style="white")
        label.append(text, style="italic bright_white")

        self._console.print(
            Panel(
                label,
                title="[bold cyan]🔊 TTS[/bold cyan]",
                border_style="cyan",
                expand=False,
            )
        )

        if self._tts_engine is not None:
            self._speaking = True
            loop = asyncio.get_event_loop()
            try:
                await loop.run_in_executor(_EXECUTOR, self._blocking_speak, text)
            finally:
                self._speaking = False
        else:
            # Simulate speech duration so callers that await speak() behave
            # naturally even without a real TTS engine.
            words = len(text.split())
            await asyncio.sleep(max(0.5, words * 0.35))

    async def play_clip(self, clip_name: str) -> None:
        """Display a visual indicator and optionally play the audio file."""
        note = "♩"
        self._console.print(
            f"[bold yellow]{note}[/bold yellow] [dim]AUDIO[/dim] playing [bold]{clip_name!r}[/bold]"
        )

        if not self._pygame_ok:
            return

        # Support both bare names and names with extension
        candidates = [
            _SOUNDS_DIR / clip_name,
            _SOUNDS_DIR / f"{clip_name}.wav",
            _SOUNDS_DIR / f"{clip_name}.ogg",
            _SOUNDS_DIR / f"{clip_name}.mp3",
        ]
        clip_path: Optional[Path] = None
        for candidate in candidates:
            if candidate.is_file():
                clip_path = candidate
                break

        if clip_path is None:
            self._console.print(
                f"  [dim red]⚠  clip not found — searched {_SOUNDS_DIR}[/dim red]"
            )
            return

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(_EXECUTOR, self._blocking_play, clip_path)

    async def listen(self, timeout_s: float) -> Optional[str]:
        """Record from the default microphone and transcribe with Google STT.

        Returns the transcribed text or ``None`` on silence / error.
        """
        self._console.print(
            f"[bold green]🎤 Listening[/bold green] [dim](timeout {timeout_s:.1f}s)[/dim]"
        )
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            _EXECUTOR, self._blocking_listen, timeout_s
        )
        if result:
            self._console.print(
                f"  [bold green]heard:[/bold green] [italic]{result}[/italic]"
            )
        else:
            self._console.print("  [dim]— nothing heard —[/dim]")
        return result

    def is_speaking(self) -> bool:
        return self._speaking

    # ── Blocking helpers (run in thread executor) ─────────────────────────────

    def _blocking_speak(self, text: str) -> None:
        """Run pyttsx3 synchronously — must be called from a worker thread."""
        with self._tts_lock:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception as exc:
                logger.error("TTS error: %s", exc)

    def _blocking_play(self, path: Path) -> None:
        """Play *path* via pygame.mixer synchronously."""
        try:
            import pygame  # type: ignore

            sound = pygame.mixer.Sound(str(path))
            channel = sound.play()
            if channel:
                # Wait until playback finishes
                while channel.get_busy():
                    import time
                    time.sleep(0.05)
        except Exception as exc:
            logger.error("Clip playback error: %s", exc)

    def _blocking_listen(self, timeout_s: float) -> Optional[str]:
        """Record and transcribe a single utterance."""
        try:
            import speech_recognition as sr  # type: ignore

            recogniser = sr.Recognizer()
            recogniser.energy_threshold = 300
            recogniser.dynamic_energy_threshold = True

            with sr.Microphone() as source:
                recogniser.adjust_for_ambient_noise(source, duration=0.3)
                try:
                    audio = recogniser.listen(source, timeout=timeout_s, phrase_time_limit=10.0)
                except sr.WaitTimeoutError:
                    return None

            # Try Google STT; fall back gracefully
            try:
                return recogniser.recognize_google(audio)
            except sr.UnknownValueError:
                return None
            except sr.RequestError as exc:
                logger.warning("Google STT unavailable: %s", exc)
                # Offline fallback — just return None rather than crashing
                return None

        except ImportError:
            logger.warning("speech_recognition not installed — listen() is a no-op")
            return None
        except Exception as exc:
            logger.error("listen() error: %s", exc)
            return None
