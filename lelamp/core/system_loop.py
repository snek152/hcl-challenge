"""
lelamp/core/system_loop.py
──────────────────────────
Central orchestration loop for the LeLamp robot lamp.

The ``SystemLoop`` owns the three concurrent asyncio tasks that make the lamp
run, and wires them together via the ``EventBus``:

1. ``_perception_task`` (≈30 fps)
   Grabs camera frames and runs face-tracking + gaze estimation in a thread
   executor (CPU-bound).  Publishes ``GAZE_READING``, ``FACE_DETECTED``, and
   ``FACE_LOST`` events.

2. ``_behavior_task`` (event-driven)
   Drains the ``EventBus`` via ``subscribe_all`` and dispatches each event to
   the appropriate behavior handler based on the current state.  This is the
   only task that calls ``state_machine.transition()``.

3. ``_memory_task`` (throttled)
   Runs YOLO object detection only when the state is ``ENGAGED`` or
   ``SCANNING``, at most once every ``config.OBJECT_DETECT_INTERVAL_S`` seconds.
   Publishes ``OBJECT_DETECTED`` events.

All concrete module dependencies are injected at construction time through
abstract interfaces defined in ``lelamp/hardware/base.py``, so the loop is
fully testable with mock implementations.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, runtime_checkable

from config.settings import Settings
from lelamp.core.event_bus import EventBus, EventType, LampEvent
from lelamp.core.state_machine import LampState, LampStateMachine
from lelamp.perception.face_tracker import FaceDetection
from lelamp.perception.gaze_estimator import GazeReading

logger = logging.getLogger(__name__)


# ── Abstract interfaces (structural subtyping via Protocol) ───────────────────

@runtime_checkable
class CameraInterface(Protocol):
    def read_frame(self) -> object:
        """Capture and return the next frame (implementation-specific type)."""
        ...

    def release(self) -> None:
        """Free camera resources."""
        ...


@runtime_checkable
class FaceTrackerInterface(Protocol):
    def detect(self, frame: object) -> FaceDetection:
        """Return a FaceDetection from the given frame."""
        ...


@runtime_checkable
class GazeEstimatorInterface(Protocol):
    def estimate(self, face: FaceDetection, frame_shape: tuple) -> GazeReading:
        """Return a GazeReading from a FaceDetection and frame dimensions."""
        ...


@runtime_checkable
class ObjectDetectorInterface(Protocol):
    def detect(self, frame: object) -> list[dict]:
        """Return a list of detection dicts with keys: label, confidence, bbox."""
        ...


@runtime_checkable
class BehaviorEngineInterface(Protocol):
    async def on_event(self, event: LampEvent, state: LampState) -> None:
        """React to an event given the current lamp state."""
        ...


# ── System loop ───────────────────────────────────────────────────────────────

class SystemLoop:
    """Owns all module instances and runs the three concurrent asyncio tasks.

    Parameters
    ----------
    config:
        Populated :class:`~config.settings.Settings` instance.
    event_bus:
        Shared :class:`~lelamp.core.event_bus.EventBus`.
    state_machine:
        Shared :class:`~lelamp.core.state_machine.LampStateMachine`.
    camera:
        Any object that satisfies :class:`CameraInterface`.
    face_tracker:
        Any object that satisfies :class:`FaceTrackerInterface`.
    gaze_estimator:
        Any object that satisfies :class:`GazeEstimatorInterface`.
    object_detector:
        Any object that satisfies :class:`ObjectDetectorInterface`.
    behavior_engine:
        Any object that satisfies :class:`BehaviorEngineInterface`.
    executor_workers:
        Thread pool size for CPU-bound perception work (default 2).
    """

    def __init__(
        self,
        config: Settings,
        event_bus: EventBus,
        state_machine: LampStateMachine,
        camera: CameraInterface,
        face_tracker: FaceTrackerInterface,
        gaze_estimator: GazeEstimatorInterface,
        object_detector: ObjectDetectorInterface,
        behavior_engine: BehaviorEngineInterface,
        executor_workers: int = 2,
    ) -> None:
        self._config = config
        self._bus = event_bus
        self._sm = state_machine
        self._camera = camera
        self._face_tracker = face_tracker
        self._gaze_estimator = gaze_estimator
        self._object_detector = object_detector
        self._behavior_engine = behavior_engine

        self._executor = ThreadPoolExecutor(
            max_workers=executor_workers,
            thread_name_prefix="lelamp-perception",
        )

        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

        # Debounce counters for engagement state changes
        self._engage_counter: int = 0
        self._disengage_counter: int = 0

        # Track faces between frames to emit FACE_DETECTED / FACE_LOST correctly
        self._active_face_ids: set[int] = set()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Spawn all three background tasks."""
        logger.info("SystemLoop: starting")
        self._tasks = [
            asyncio.create_task(self._perception_task(), name="perception"),
            asyncio.create_task(self._behavior_task(), name="behavior"),
            asyncio.create_task(self._memory_task(), name="memory"),
        ]
        for task in self._tasks:
            task.add_done_callback(self._task_done_callback)

    async def stop(self) -> None:
        """Request a graceful shutdown and await all tasks."""
        logger.info("SystemLoop: stopping")
        self._shutdown_event.set()
        await self._bus.publish(
            LampEvent(event_type=EventType.SHUTDOWN, payload={})
        )
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._executor.shutdown(wait=False)
        await self._camera.release()
        logger.info("SystemLoop: stopped")

    async def run(self) -> None:
        """Start the loop and block until a SHUTDOWN event is received."""
        await self.start()
        await self._shutdown_event.wait()
        await self.stop()

    # ── Task 1: perception (≈ 30 fps) ─────────────────────────────────────────

    async def _perception_task(self) -> None:
        """Capture frames, run face tracking + gaze estimation, publish events."""
        loop = asyncio.get_event_loop()
        target_interval = 1.0 / max(self._config.CAMERA_FPS, 1)

        logger.info("Perception task started at %d fps", self._config.CAMERA_FPS)

        while not self._shutdown_event.is_set():
            frame_start = time.monotonic()

            try:
                # CPU-bound work runs in the thread executor so it doesn't
                # block the event loop.
                frame, face, gaze = await loop.run_in_executor(
                    self._executor,
                    self._capture_and_process,
                )
            except Exception:
                logger.exception("Perception task: frame processing failed")
                await asyncio.sleep(target_interval)
                continue

            await self._emit_perception_events(face, gaze)

            # Throttle to target FPS
            elapsed = time.monotonic() - frame_start
            sleep_for = target_interval - elapsed
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

        logger.info("Perception task exiting")

    def _capture_and_process(self) -> tuple[object, FaceDetection, GazeReading]:
        """Blocking helper executed inside the thread pool.

        Returns (frame, face_detection, gaze_reading).
        """
        frame = self._camera.read_frame()
        face = self._face_tracker.detect(frame)
        gaze = self._gaze_estimator.estimate(face, frame.shape[:2])
        return frame, face, gaze

    async def _emit_perception_events(
        self, face: FaceDetection, gaze: GazeReading
    ) -> None:
        """Publish GAZE_READING, FACE_DETECTED, FACE_LOST, and debounced engagement events."""

        # Always emit the raw gaze reading
        await self._bus.publish(
            LampEvent(
                event_type=EventType.GAZE_READING,
                payload={"score": gaze.engagement_score, "face_count": int(face.detected)},
            )
        )

        # Use a stable face_id=0 for the single tracked face
        FACE_ID = 0
        current_ids: set[int] = {FACE_ID} if face.detected else set()

        if face.detected and FACE_ID not in self._active_face_ids:
            await self._bus.publish(
                LampEvent(
                    event_type=EventType.FACE_DETECTED,
                    payload={"face_id": FACE_ID, "bbox": list(face.bbox) if face.bbox else []},
                )
            )

        if not face.detected and FACE_ID in self._active_face_ids:
            await self._bus.publish(
                LampEvent(
                    event_type=EventType.FACE_LOST,
                    payload={"face_id": FACE_ID},
                )
            )

        self._active_face_ids = current_ids

        gaze_score = gaze.engagement_score

        # Debounce engagement / disengagement state changes
        if gaze_score >= self._config.ENGAGEMENT_THRESHOLD:
            self._engage_counter += 1
            self._disengage_counter = 0
            if self._engage_counter >= self._config.ENGAGEMENT_DEBOUNCE_FRAMES:
                if self._sm.current_state == LampState.IDLE:
                    self._sm.transition(LampState.ENGAGED, "gaze threshold met")
                self._engage_counter = 0
                await self._bus.publish(
                    LampEvent(
                        event_type=EventType.USER_ENGAGED,
                        payload={"score": gaze_score},
                    )
                )
        else:
            self._disengage_counter += 1
            self._engage_counter = 0
            if self._disengage_counter >= self._config.DISENGAGEMENT_DEBOUNCE_FRAMES:
                if self._sm.current_state == LampState.ENGAGED:
                    self._sm.transition(LampState.IDLE, "gaze dropped below threshold")
                self._disengage_counter = 0
                await self._bus.publish(
                    LampEvent(
                        event_type=EventType.USER_DISENGAGED,
                        payload={"score": gaze_score},
                    )
                )

    # ── Task 2: behavior (event-driven) ───────────────────────────────────────

    async def _behavior_task(self) -> None:
        """Drain the event bus and route each event to the behavior engine."""
        logger.info("Behavior task started")

        async for event in self._bus.subscribe_all():
            if event.event_type == EventType.SHUTDOWN:
                break
            try:
                await self._behavior_engine.on_event(event, self._sm.current_state)
            except Exception:
                logger.exception(
                    "Behavior task: unhandled exception for event %s",
                    event.event_type.name,
                )

        logger.info("Behavior task exiting")

    # ── Task 3: memory / object detection (throttled) ─────────────────────────

    async def _memory_task(self) -> None:
        """Run YOLO object detection when in ENGAGED or SCANNING state."""
        loop = asyncio.get_event_loop()
        interval = self._config.OBJECT_DETECT_INTERVAL_S
        active_states = {LampState.ENGAGED, LampState.SCANNING}

        logger.info(
            "Memory task started (interval=%.1fs, active_states=%s)",
            interval,
            [s.name for s in active_states],
        )

        while not self._shutdown_event.is_set():
            await asyncio.sleep(interval)

            if self._sm.current_state not in active_states:
                continue

            try:
                frame = await loop.run_in_executor(
                    self._executor, self._camera.read_frame
                )
                detections: list[dict] = await loop.run_in_executor(
                    self._executor, self._object_detector.detect, frame
                )
            except Exception:
                logger.exception("Memory task: object detection failed")
                continue

            if not detections:
                continue

            labels = [d["label"] for d in detections if "label" in d]
            confidences = [d["confidence"] for d in detections if "confidence" in d]

            await self._bus.publish(
                LampEvent(
                    event_type=EventType.OBJECT_DETECTED,
                    payload={"labels": labels, "confidences": confidences},
                )
            )
            logger.debug(
                "Memory task: detected %d object(s): %s",
                len(labels),
                labels,
            )

        logger.info("Memory task exiting")

    # ── Error handling ────────────────────────────────────────────────────────

    def _task_done_callback(self, task: asyncio.Task) -> None:
        """Log unexpected task termination and trigger shutdown."""
        exc = task.exception() if not task.cancelled() else None
        if exc is not None:
            logger.critical(
                "SystemLoop: task %r raised an unhandled exception — initiating shutdown",
                task.get_name(),
                exc_info=exc,
            )
            self._shutdown_event.set()
        elif task.cancelled():
            logger.warning("SystemLoop: task %r was cancelled", task.get_name())
