"""
lelamp/perception/speech_detector.py
──────────────────────────────────────
Voice-activity detection (VAD) using ``webrtcvad`` + ``pyaudio``.

Design
------
- Runs entirely on a dedicated daemon thread — never blocks the asyncio loop.
- Uses a simple state machine to debounce raw VAD output:
    * SPEECH_START  fires after 3 consecutive "speech" frames
    * SPEECH_END    fires after 15 consecutive "silence" frames
- Publishes ``EventType.SPEECH_START`` / ``EventType.SPEECH_END`` to an
  ``EventBus`` via ``publish_sync`` (thread-safe bridge).

Graceful degradation
--------------------
If ``webrtcvad`` or ``pyaudio`` is not installed the class is a no-op:
``start()`` logs a warning and returns immediately without starting any thread.

Audio format (fixed)
--------------------
Sample rate : 16 000 Hz
Bit depth   : 16-bit signed PCM
Channels    : 1 (mono)
Frame size  : 30 ms  →  960 samples  →  1 920 bytes
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum, auto

from lelamp.core.event_bus import EventBus, EventType, LampEvent

logger = logging.getLogger(__name__)

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import webrtcvad  # type: ignore
    _WEBRTCVAD_AVAILABLE = True
except ImportError:
    webrtcvad = None  # type: ignore
    _WEBRTCVAD_AVAILABLE = False
    logger.warning(
        "SpeechDetector: webrtcvad is not installed — VAD disabled. "
        "Install with: pip install webrtcvad"
    )

try:
    import pyaudio  # type: ignore
    _PYAUDIO_AVAILABLE = True
except ImportError:
    pyaudio = None  # type: ignore
    _PYAUDIO_AVAILABLE = False
    logger.warning(
        "SpeechDetector: pyaudio is not installed — VAD disabled. "
        "Install with: pip install pyaudio"
    )

# ── Audio constants ───────────────────────────────────────────────────────────
_SAMPLE_RATE: int = 16_000
_FRAME_DURATION_MS: int = 30
_CHANNELS: int = 1
_SAMPLE_WIDTH_BYTES: int = 2  # 16-bit

# Derived
_FRAME_SAMPLES: int = _SAMPLE_RATE * _FRAME_DURATION_MS // 1000   # 480
_FRAME_BYTES: int = _FRAME_SAMPLES * _SAMPLE_WIDTH_BYTES           # 960

# ── State-machine thresholds ──────────────────────────────────────────────────
_SPEECH_START_FRAMES: int = 3    # consecutive speech frames → SPEECH_START
_SPEECH_END_FRAMES: int = 15     # consecutive silence frames → SPEECH_END


class _VADState(Enum):
    IDLE = auto()       # waiting for speech onset
    SPEAKING = auto()   # speech is active


class SpeechDetector:
    """Background-thread voice-activity detector.

    Parameters
    ----------
    aggressiveness:
        webrtcvad aggressiveness level (0–3).  Higher values filter out
        more background noise but may miss soft speech.  Default 2.

    Example
    -------
        detector = SpeechDetector(aggressiveness=2)
        detector.start(event_bus)
        # … later …
        detector.stop()
    """

    def __init__(self, aggressiveness: int = 2) -> None:
        self._aggressiveness = aggressiveness
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._available = _WEBRTCVAD_AVAILABLE and _PYAUDIO_AVAILABLE

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, event_bus: EventBus) -> None:
        """Start the background VAD thread.

        If required packages are missing the method logs a warning and returns
        without starting any thread.

        Parameters
        ----------
        event_bus:
            Live ``EventBus`` instance; events are published via
            ``publish_sync`` (thread-safe).
        """
        if not self._available:
            logger.warning(
                "SpeechDetector.start: required packages missing — VAD not started"
            )
            return

        if self._thread is not None and self._thread.is_alive():
            logger.warning("SpeechDetector.start: thread already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(event_bus,),
            daemon=True,
            name="speech-detector",
        )
        self._thread.start()
        logger.info(
            "SpeechDetector: started (aggressiveness=%d, frame=%dms)",
            self._aggressiveness,
            _FRAME_DURATION_MS,
        )

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it to join."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                logger.warning("SpeechDetector: thread did not stop within timeout")
            self._thread = None
        logger.info("SpeechDetector: stopped")

    # ── Background thread ─────────────────────────────────────────────────────

    def _run(self, event_bus: EventBus) -> None:
        """Main loop: capture PCM frames and run VAD state machine."""
        vad = webrtcvad.Vad(self._aggressiveness)
        pa = pyaudio.PyAudio()
        stream = None

        try:
            stream = pa.open(
                rate=_SAMPLE_RATE,
                channels=_CHANNELS,
                format=pyaudio.paInt16,
                input=True,
                frames_per_buffer=_FRAME_SAMPLES,
            )
            logger.debug("SpeechDetector: audio stream opened")

            state = _VADState.IDLE
            consec_speech = 0
            consec_silence = 0

            while not self._stop_event.is_set():
                try:
                    pcm = stream.read(_FRAME_SAMPLES, exception_on_overflow=False)
                except OSError as exc:
                    logger.warning("SpeechDetector: audio read error: %s", exc)
                    time.sleep(0.01)
                    continue

                if len(pcm) != _FRAME_BYTES:
                    # Incomplete frame — skip silently
                    continue

                try:
                    is_speech = vad.is_speech(pcm, _SAMPLE_RATE)
                except Exception as exc:
                    logger.debug("SpeechDetector: VAD error: %s", exc)
                    continue

                if state is _VADState.IDLE:
                    if is_speech:
                        consec_speech += 1
                        consec_silence = 0
                    else:
                        consec_speech = 0

                    if consec_speech >= _SPEECH_START_FRAMES:
                        state = _VADState.SPEAKING
                        consec_speech = 0
                        logger.debug("SpeechDetector: SPEECH_START")
                        event_bus.publish_sync(
                            LampEvent(event_type=EventType.SPEECH_START, payload={})
                        )

                else:  # SPEAKING
                    if not is_speech:
                        consec_silence += 1
                        consec_speech = 0
                    else:
                        consec_silence = 0

                    if consec_silence >= _SPEECH_END_FRAMES:
                        state = _VADState.IDLE
                        consec_silence = 0
                        logger.debug("SpeechDetector: SPEECH_END")
                        event_bus.publish_sync(
                            LampEvent(event_type=EventType.SPEECH_END, payload={})
                        )

        except Exception:
            logger.exception("SpeechDetector: fatal error in background thread")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()
            logger.debug("SpeechDetector: audio resources released")
