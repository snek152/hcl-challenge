"""
lelamp/main.py
──────────────
Entry point for the LeLamp robot lamp system.

Usage
-----
    python -m lelamp.main                  # mock hardware, INFO logging
    python -m lelamp.main --real           # real Raspberry Pi hardware
    python -m lelamp.main --dashboard      # enable live Rich dashboard
    python -m lelamp.main --no-audio       # silence all TTS / clips
    python -m lelamp.main --seed-memory    # pre-populate demo objects
    python -m lelamp.main --log-level DEBUG
    python -m lelamp.main --session-id my-session-001

The module is also installed as a console-script entry point (see setup.py):

    lelamp --mock --dashboard
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
import uuid
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.text import Text

# ── Project imports ───────────────────────────────────────────────────────────

from config.settings import get_settings
from lelamp.core.event_bus import EventBus, EventType, LampEvent
from lelamp.core.state_machine import LampState, LampStateMachine
from lelamp.core.system_loop import SystemLoop
from lelamp.hardware import create_hardware
from lelamp.hardware.base import BehaviorIntent
from lelamp.metrics.collector import get_metrics
from lelamp.metrics.reporters import MetricsReporter

logger = logging.getLogger(__name__)

# ── Welcome banner ────────────────────────────────────────────────────────────

_BANNER_TEXT = (
    "[bold cyan]LeLamp[/bold cyan] [white]v1.0[/white]  "
    "[dim]|[/dim]  [bold]Human Computer Lab Challenge[/bold]"
)
_BANNER_SUBTITLE = (
    "[dim]Robot lamp with gaze-tracking, semantic memory, and LLM conversation[/dim]"
)


# ── Behavior engine: wires EventBus events to the right handlers ─────────────

class LeLampBehaviorEngine:
    """Implements :class:`~lelamp.core.system_loop.BehaviorEngineInterface`.

    Constructed in ``main()`` after all modules are created so it can hold
    references to the full dependency graph via closures.

    Parameters
    ----------
    scheduler:
        Executes hardware command sequences.
    state_machine:
        Drives state transitions.
    conversation:
        Handles utterance-to-response round-trips.
    audio:
        Speaks assistant responses aloud.
    engagement_tracker:
        Debounces raw gaze scores into lifecycle events.
    interruption_guard:
        Suppresses outputs during speech / TV playback.
    attention_seeker:
        Runs escalating re-engagement sequences.
    scene_indexer:
        Indexes YOLO detections into ChromaDB.
    metrics:
        Collects system-wide metrics.
    dashboard:
        Optional live Rich dashboard; ``None`` if ``--dashboard`` not set.
    settings:
        Application settings (needed for ``ATTENTION_SEEK_TIMEOUT_S``).
    """

    def __init__(
        self,
        scheduler,
        state_machine: LampStateMachine,
        conversation,
        audio,
        engagement_tracker,
        interruption_guard,
        attention_seeker,
        scene_indexer,
        metrics,
        dashboard,
        settings,
    ) -> None:
        self._scheduler = scheduler
        self._sm = state_machine
        self._conversation = conversation
        self._audio = audio
        self._engagement = engagement_tracker
        self._guard = interruption_guard
        self._seeker = attention_seeker
        self._scene_indexer = scene_indexer
        self._metrics = metrics
        self._dashboard = dashboard
        self._settings = settings

        # Track when attention-seeking mode was entered so we can time out
        self._attention_seek_started: Optional[float] = None

    # ── BehaviorEngineInterface ───────────────────────────────────────────────

    async def on_event(self, event: LampEvent, state: LampState) -> None:
        """Route each ``LampEvent`` to the appropriate async handler."""
        et = event.event_type

        if et == EventType.GAZE_READING:
            await self._on_gaze_reading(event, state)

        elif et == EventType.USER_ENGAGED:
            await self._on_user_engaged(event, state)

        elif et == EventType.USER_DISENGAGED:
            await self._on_user_disengaged(event, state)

        elif et == EventType.UTTERANCE_READY:
            await self._on_utterance_ready(event, state)

        elif et == EventType.SPEECH_START:
            self._on_speech_start(event)

        elif et == EventType.SPEECH_END:
            self._on_speech_end(event)

        elif et == EventType.OBJECT_DETECTED:
            await self._on_object_detected(event, state)

        elif et == EventType.SCENE_SCAN_COMPLETE:
            self._on_scene_scan_complete(event)

        elif et == EventType.TV_PLAYING:
            self._on_tv_playing(event)

        elif et == EventType.TV_STOPPED:
            self._on_tv_stopped(event)

        elif et == EventType.STATE_CHANGED:
            self._on_state_changed(event)

        # FACE_DETECTED / FACE_LOST / GAZE_READING are high-frequency;
        # STATE_CHANGED is already handled above — remaining types are no-ops.

    # ── Gaze reading ──────────────────────────────────────────────────────────

    async def _on_gaze_reading(self, event: LampEvent, state: LampState) -> None:
        """Forward raw gaze data to the EngagementTracker for debouncing."""
        await self._engagement.on_gaze_reading(event.payload)

        # If in ATTENTION_SEEKING mode, check whether the timeout has expired
        # and escalate if needed.
        if state == LampState.ATTENTION_SEEKING:
            elapsed = (
                time.monotonic() - self._attention_seek_started
                if self._attention_seek_started is not None
                else 0.0
            )
            if elapsed > self._settings.ATTENTION_SEEK_TIMEOUT_S:
                if not self._seeker.is_running():
                    logger.info(
                        "BehaviorEngine: attention-seek timeout (%.1f s) — running sequence",
                        elapsed,
                    )
                    asyncio.create_task(
                        self._seeker.start_sequence(), name="attention-seek"
                    )

    # ── Engagement lifecycle ──────────────────────────────────────────────────

    async def _on_user_engaged(self, event: LampEvent, state: LampState) -> None:
        """User made eye contact: greet, switch to ENGAGED/TRACK_FACE mode."""
        score: float = event.payload.get("score", 0.0)
        logger.info("BehaviorEngine: USER_ENGAGED (score=%.3f, state=%s)", score, state.name)

        # Cancel any running attention-seeking sequence
        if self._seeker.is_running():
            self._seeker.cancel()

        self._attention_seek_started = None

        # Greet only when transitioning from non-engaged states
        if state in (LampState.IDLE, LampState.ATTENTION_SEEKING):
            asyncio.create_task(
                self._scheduler.execute(BehaviorIntent.GREET), name="greet"
            )

        # Move into TRACK_FACE mode (ENGAGED is set by SystemLoop perception task)
        asyncio.create_task(
            self._scheduler.execute(BehaviorIntent.TRACK_FACE), name="track-face"
        )

        self._metrics.increment("gaze_state_changes")
        if self._dashboard is not None:
            self._dashboard.push_event(f"USER_ENGAGED  score={score:.2f}")

    async def _on_user_disengaged(self, event: LampEvent, state: LampState) -> None:
        """User looked away: start idle / attention-seeking after timeout."""
        score: float = event.payload.get("score", 0.0)
        logger.info(
            "BehaviorEngine: USER_DISENGAGED (score=%.3f, state=%s)", score, state.name
        )

        # Transition back toward IDLE or ATTENTION_SEEKING
        if state == LampState.ENGAGED:
            # SystemLoop already transitioned to IDLE; we kick off attention-seek
            self._sm.transition(
                LampState.ATTENTION_SEEKING, reason="user disengaged"
            )
            self._attention_seek_started = time.monotonic()
            asyncio.create_task(
                self._scheduler.execute(BehaviorIntent.IDLE), name="idle-led"
            )

        self._metrics.increment("gaze_state_changes")
        if self._dashboard is not None:
            self._dashboard.push_event(f"USER_DISENGAGED  score={score:.2f}")

    # ── Utterance / conversation ──────────────────────────────────────────────

    async def _on_utterance_ready(self, event: LampEvent, state: LampState) -> None:
        """Process a transcribed utterance through ConversationManager → TTS."""
        text: str = event.payload.get("text", "").strip()
        if not text:
            return

        logger.info("BehaviorEngine: UTTERANCE_READY — %r", text)

        # Enter CONVERSING state if possible
        if self._sm.current_state in (LampState.ENGAGED, LampState.IDLE):
            self._sm.transition(LampState.CONVERSING, reason="utterance ready")

        asyncio.create_task(
            self._scheduler.execute(BehaviorIntent.CONVERSE), name="converse-led"
        )

        try:
            with self._metrics.timed("llm_response_latency_ms"):
                response = await self._conversation.process_utterance(text)
        except Exception:
            logger.exception("BehaviorEngine: conversation error")
            response = "Sorry, I ran into a problem. Could you try again?"

        if self._dashboard is not None:
            preview = response[:60] + ("…" if len(response) > 60 else "")
            self._dashboard.push_event(f"REPLY  {preview!r}")

        # Speak the response (non-blocking — creates a task)
        asyncio.create_task(self._audio.speak(response), name="tts-speak")

        # Return to ENGAGED after conversation if user is still present
        if self._sm.current_state == LampState.CONVERSING:
            if self._engagement.is_engaged():
                self._sm.transition(LampState.ENGAGED, reason="conversation complete")
            else:
                self._sm.transition(LampState.IDLE, reason="conversation complete, user away")

    # ── Speech VAD callbacks ──────────────────────────────────────────────────

    def _on_speech_start(self, event: LampEvent) -> None:
        """User started speaking: suppress lamp outputs."""
        self._guard.on_speech_start()
        if self._dashboard is not None:
            self._dashboard.push_event("SPEECH_START")

    def _on_speech_end(self, event: LampEvent) -> None:
        """User stopped speaking: restore outputs."""
        self._guard.on_speech_end()
        if self._dashboard is not None:
            self._dashboard.push_event("SPEECH_END")

    # ── Object detection / scene memory ──────────────────────────────────────

    async def _on_object_detected(self, event: LampEvent, state: LampState) -> None:
        """Forward YOLO detections to SceneIndexer for ChromaDB storage."""
        labels: list[str] = event.payload.get("labels", [])
        confidences: list[float] = event.payload.get("confidences", [])

        if not labels:
            return

        logger.debug(
            "BehaviorEngine: OBJECT_DETECTED — %s", labels
        )

        # Build minimal detection dicts and pass to scene indexer
        detections = [
            {
                "label": label,
                "confidence": conf,
                "bbox": [0.0, 0.0, 0.0, 0.0],  # bbox not carried in this event
            }
            for label, conf in zip(labels, confidences)
        ]
        try:
            await self._scene_indexer.index_detections(detections)
        except Exception:
            logger.exception("BehaviorEngine: scene indexing failed")

    def _on_scene_scan_complete(self, event: LampEvent) -> None:
        """Log memory count after each indexing pass."""
        description: str = event.payload.get("description", "")
        objects: list[str] = event.payload.get("objects", [])
        count: int = event.payload.get("count", len(objects))
        logger.info(
            "BehaviorEngine: SCENE_SCAN_COMPLETE — %d objects indexed.  %s",
            count,
            description,
        )
        self._metrics.increment("memory_queries")
        if self._dashboard is not None:
            self._dashboard.push_event(f"SCENE_SCAN  {count} objects")

    # ── TV detection ──────────────────────────────────────────────────────────

    def _on_tv_playing(self, event: LampEvent) -> None:
        """TV started playing: suppress lamp output."""
        logger.info("BehaviorEngine: TV_PLAYING — suppressing outputs")
        self._guard.on_tv_playing()
        self._metrics.increment("suppression_events")
        if self._dashboard is not None:
            self._dashboard.push_event("TV_PLAYING — suppressed")

    def _on_tv_stopped(self, event: LampEvent) -> None:
        """TV stopped: restore lamp output."""
        logger.info("BehaviorEngine: TV_STOPPED — restoring outputs")
        self._guard.on_tv_stopped()
        if self._dashboard is not None:
            self._dashboard.push_event("TV_STOPPED — restored")

    # ── State changes ─────────────────────────────────────────────────────────

    def _on_state_changed(self, event: LampEvent) -> None:
        """Log every state transition; push to dashboard."""
        from_state: str = event.payload.get("from", "?")
        to_state: str = event.payload.get("to", "?")
        reason: str = event.payload.get("reason", "")
        logger.debug(
            "BehaviorEngine: STATE_CHANGED %s → %s  [%s]",
            from_state,
            to_state,
            reason,
        )
        if self._dashboard is not None:
            self._dashboard.push_event(
                f"STATE  {from_state} → [bold]{to_state}[/bold]"
                + (f"  ({reason})" if reason else "")
            )


# ── Demo memory seeding ───────────────────────────────────────────────────────

def _seed_demo_memory(memory_store, session_id: str) -> None:
    """Pre-populate ChromaDB with a handful of demo objects.

    This makes memory queries immediately useful during demos without needing
    to wait for the camera to detect objects organically.
    """
    import time as _time
    from lelamp.memory.schema import MemoryRecord

    demo_objects = [
        {
            "object_class": "cup",
            "display_name": "coffee mug",
            "natural_description": (
                "A coffee mug is on the desk to the left, in the near zone."
            ),
            "spatial_context": "left side, near distance",
            "frame_position": "left",
            "depth_zone": "near",
            "lamp_orientation": "pan=0°, tilt=0°",
            "confidence": 0.92,
        },
        {
            "object_class": "laptop",
            "display_name": "laptop computer",
            "natural_description": (
                "A laptop computer is open at the center of the desk, at mid distance."
            ),
            "spatial_context": "center, mid distance",
            "frame_position": "center",
            "depth_zone": "mid",
            "lamp_orientation": "pan=0°, tilt=0°",
            "confidence": 0.97,
        },
        {
            "object_class": "book",
            "display_name": "book",
            "natural_description": (
                "A book is on the right side of the desk, in the near zone."
            ),
            "spatial_context": "right side, near distance",
            "frame_position": "right",
            "depth_zone": "near",
            "lamp_orientation": "pan=10°, tilt=0°",
            "confidence": 0.85,
        },
        {
            "object_class": "cell phone",
            "display_name": "phone",
            "natural_description": (
                "A phone is lying flat near the center of the desk, very close."
            ),
            "spatial_context": "center, near distance",
            "frame_position": "center",
            "depth_zone": "near",
            "lamp_orientation": "pan=5°, tilt=-5°",
            "confidence": 0.88,
        },
        {
            "object_class": "bottle",
            "display_name": "water bottle",
            "natural_description": (
                "A water bottle is standing upright on the left side of the desk."
            ),
            "spatial_context": "left side, near distance",
            "frame_position": "left",
            "depth_zone": "near",
            "lamp_orientation": "pan=-5°, tilt=0°",
            "confidence": 0.91,
        },
        {
            "object_class": "keyboard",
            "display_name": "keyboard",
            "natural_description": (
                "A keyboard is positioned in front of the laptop at the center."
            ),
            "spatial_context": "center, near distance",
            "frame_position": "center",
            "depth_zone": "near",
            "lamp_orientation": "pan=0°, tilt=-3°",
            "confidence": 0.94,
        },
    ]

    now = _time.time()
    for obj in demo_objects:
        record = MemoryRecord(
            session_id=session_id,
            object_class=obj["object_class"],
            display_name=obj["display_name"],
            natural_description=obj["natural_description"],
            spatial_context=obj["spatial_context"],
            frame_position=obj["frame_position"],
            depth_zone=obj["depth_zone"],
            timestamp=now,
            timestamp_human=_time.strftime("%Y-%m-%dT%H:%M:%S", _time.localtime(now)),
            confidence=obj["confidence"],
            lamp_orientation=obj["lamp_orientation"],
        )
        try:
            memory_store.add_record(record)
        except Exception as exc:
            logger.warning("Seed memory: could not add %r — %s", obj["display_name"], exc)

    logger.info("Seed memory: inserted %d demo objects into ChromaDB", len(demo_objects))


# ── Argument parsing ──────────────────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lelamp",
        description="LeLamp robot lamp — HCI research platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Hardware mode (mutually exclusive flags)
    hw_group = parser.add_mutually_exclusive_group()
    hw_group.add_argument(
        "--mock",
        dest="hardware_mode",
        action="store_const",
        const="mock",
        help="Use mock hardware (Rich terminal output). [default]",
    )
    hw_group.add_argument(
        "--real",
        dest="hardware_mode",
        action="store_const",
        const="real",
        help="Use real Raspberry Pi hardware.",
    )
    parser.set_defaults(hardware_mode="mock")

    # Optional feature flags
    parser.add_argument(
        "--dashboard",
        action="store_true",
        default=False,
        help="Enable the Rich live dashboard.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        default=False,
        help="Disable all TTS and audio clip playback (useful for silent demos).",
    )
    parser.add_argument(
        "--seed-memory",
        action="store_true",
        default=False,
        help="Seed ChromaDB with demo objects before starting.",
    )
    parser.add_argument(
        "--session-id",
        metavar="STR",
        default=None,
        help="Override the auto-generated session UUID.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING"],
        default="INFO",
        help="Logging verbosity. [default: INFO]",
    )

    return parser.parse_args(argv)


# ── Logging setup ─────────────────────────────────────────────────────────────

def _setup_logging(level_str: str, console: Console) -> None:
    """Configure root logger to use Rich's colourised handler."""
    level = getattr(logging, level_str.upper(), logging.INFO)

    # Remove any default handlers added by libraries during import
    root = logging.getLogger()
    root.handlers.clear()

    handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        markup=True,
        show_path=False,
        log_time_format="[%X]",
    )
    handler.setLevel(level)
    root.addHandler(handler)
    root.setLevel(level)

    # Quiet noisy third-party libraries
    for noisy in ("chromadb", "httpx", "httpcore", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    """Entry point — parse args, wire all modules, run the asyncio loop."""
    args = _parse_args(argv)

    # Shared console used by rich handler, hardware mocks, and dashboard
    console = Console()

    _setup_logging(args.log_level, console)

    # ── Welcome banner ────────────────────────────────────────────────────────
    console.print()
    console.print(
        Panel(
            Text.from_markup(f"{_BANNER_TEXT}\n{_BANNER_SUBTITLE}"),
            border_style="cyan",
            padding=(1, 4),
            expand=False,
        )
    )
    console.print()

    # ── Settings ──────────────────────────────────────────────────────────────
    # Apply CLI overrides before the cached singleton is created.
    os.environ["HARDWARE_MODE"] = args.hardware_mode
    if args.session_id:
        os.environ["SESSION_ID"] = args.session_id
    os.environ["LOG_LEVEL"] = args.log_level

    # Clear the lru_cache so the above env overrides are picked up.
    get_settings.cache_clear()
    settings = get_settings()

    # Honour --no-audio by monkey-patching the session-level flag in settings.
    # The audio controllers check this flag via the settings object.
    if args.no_audio:
        object.__setattr__(settings, "_no_audio", True)  # best-effort; not enforced by ABC

    hardware_mode: str = settings.HARDWARE_MODE
    session_id: str = settings.SESSION_ID

    logger.info(
        "LeLamp starting — mode=%s session=%s log=%s",
        hardware_mode,
        session_id,
        args.log_level,
    )

    # ── Core infrastructure ───────────────────────────────────────────────────
    metrics = get_metrics()
    event_bus = EventBus()
    state_machine = LampStateMachine(event_bus)

    # ── Perception ────────────────────────────────────────────────────────────
    from lelamp.perception.camera import create_camera
    from lelamp.perception.face_tracker import FaceTracker
    from lelamp.perception.gaze_estimator import GazeEstimator
    from lelamp.perception.object_detector import ObjectDetector
    from lelamp.perception.speech_detector import SpeechDetector
    from lelamp.perception.tv_detector import TVDetector

    camera = create_camera(hardware_mode, settings)
    face_tracker = FaceTracker()
    gaze_estimator = GazeEstimator()
    object_detector = ObjectDetector(settings.YOLO_MODEL, settings.YOLO_CONFIDENCE)
    speech_detector = SpeechDetector(aggressiveness=settings.VAD_AGGRESSIVENESS)
    tv_detector = TVDetector(event_bus, settings)

    # ── Memory ────────────────────────────────────────────────────────────────
    from lelamp.memory.embedder import Embedder
    from lelamp.memory.memory_store import MemoryStore
    from lelamp.memory.scene_indexer import SceneIndexer

    embedder = Embedder(settings.EMBED_MODEL)
    memory_store = MemoryStore(
        settings.CHROMA_PERSIST_DIR,
        settings.CHROMA_COLLECTION,
        embedder,
    )

    # ── LLM / Conversation ────────────────────────────────────────────────────
    from lelamp.llm.claude_client import ClaudeClient
    from lelamp.llm.memory_agent import MemoryAgent
    from lelamp.llm.conversation import ConversationManager

    claude_client = ClaudeClient(
        settings.ANTHROPIC_API_KEY,
        settings.LLM_MODEL,
        metrics,
    )
    memory_agent = MemoryAgent(memory_store, claude_client, session_id)
    conversation = ConversationManager(
        claude_client, memory_agent, settings.CONVERSATION_WINDOW
    )

    # ── Hardware ──────────────────────────────────────────────────────────────
    servo, led, audio = create_hardware(hardware_mode, settings, console=console)

    # ── Behavior ──────────────────────────────────────────────────────────────
    from lelamp.behavior.engagement import EngagementTracker
    from lelamp.behavior.interruption_guard import InterruptionGuard
    from lelamp.behavior.attention_seeker import AttentionSeeker
    from lelamp.behavior.behavior_scheduler import BehaviorScheduler

    engagement_tracker = EngagementTracker(event_bus, settings)
    interruption_guard = InterruptionGuard(state_machine, event_bus)
    attention_seeker = AttentionSeeker(servo, led, audio, event_bus)
    scheduler = BehaviorScheduler(servo, led, audio, interruption_guard)

    # SceneIndexer needs a callable for current lamp orientation.
    scene_indexer = SceneIndexer(
        memory_store,
        session_id,
        lambda: (
            f"pan={servo.get_position().pan:.0f}°, "
            f"tilt={servo.get_position().tilt:.0f}°"
        ),
    )

    # ── Metrics reporter ──────────────────────────────────────────────────────
    reporter = MetricsReporter(
        metrics,
        output_file=os.path.join("data", f"metrics-{session_id}.jsonl"),
        flush_interval_s=settings.METRICS_FLUSH_INTERVAL_S,
        session_id=session_id,
        console=console,
    )

    # ── Optional live dashboard ───────────────────────────────────────────────
    dashboard = None
    if args.dashboard:
        from lelamp.metrics.dashboard import LiveDashboard

        dashboard = LiveDashboard(metrics, state_machine, console=console)

    # ── Seed demo memory ──────────────────────────────────────────────────────
    if args.seed_memory:
        console.log("[bold yellow]Seeding demo memory objects into ChromaDB…[/bold yellow]")
        _seed_demo_memory(memory_store, session_id)
        console.log(
            f"[green]Memory seeded — {memory_store.get_stats()['total_records']} total records[/green]"
        )

    # ── Behavior engine (wires events to handlers) ────────────────────────────
    behavior_engine = LeLampBehaviorEngine(
        scheduler=scheduler,
        state_machine=state_machine,
        conversation=conversation,
        audio=audio,
        engagement_tracker=engagement_tracker,
        interruption_guard=interruption_guard,
        attention_seeker=attention_seeker,
        scene_indexer=scene_indexer,
        metrics=metrics,
        dashboard=dashboard,
        settings=settings,
    )

    # ── System loop ───────────────────────────────────────────────────────────
    system_loop = SystemLoop(
        config=settings,
        event_bus=event_bus,
        state_machine=state_machine,
        camera=camera,
        face_tracker=face_tracker,
        gaze_estimator=gaze_estimator,
        object_detector=object_detector,
        behavior_engine=behavior_engine,
    )

    # ── Start background threads (non-asyncio) ────────────────────────────────
    speech_detector.start(event_bus)
    logger.info("SpeechDetector background thread started")

    # ── Async entry point ─────────────────────────────────────────────────────
    async def _run() -> None:
        # Start periodic metrics reporter
        await reporter.start()

        # Start dashboard if requested
        if dashboard is not None:
            await dashboard.start()

        console.log(
            f"[bold green]LeLamp running[/bold green]  "
            f"[dim]session={session_id}  mode={hardware_mode}[/dim]"
        )
        console.log("[dim]Press Ctrl-C to stop.[/dim]")

        try:
            await system_loop.run()
        finally:
            # Graceful teardown in reverse-dependency order
            if dashboard is not None:
                await dashboard.stop()

            speech_detector.stop()

            await reporter.stop()

            # Home the servo and dim LEDs on exit
            try:
                await asyncio.gather(
                    servo.home(),
                    led.off(),
                    return_exceptions=True,
                )
            except Exception:
                pass

            console.print()
            console.print(
                Panel(
                    "[bold]Final metrics summary[/bold]",
                    border_style="dim",
                    expand=False,
                )
            )
            reporter.flush()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Interrupted — shutting down.[/bold yellow]")
    except Exception:
        logger.exception("LeLamp: fatal error in main loop")
        sys.exit(1)

    console.print("[dim]LeLamp stopped. Goodbye.[/dim]\n")


if __name__ == "__main__":
    main()
