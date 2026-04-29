"""
lelamp/core/event_bus.py
────────────────────────
Typed, async event bus for inter-module communication in LeLamp.

Design
------
- Every subscriber gets its own ``asyncio.Queue`` so slow consumers never block
  fast producers.
- ``publish_sync`` lets threads outside the asyncio event loop fire events via
  ``loop.call_soon_threadsafe``.
- ``subscribe`` and ``subscribe_all`` are async generators; callers ``async for``
  over them and receive ``LampEvent`` objects as they arrive.
- The bus is thread-safe: internal subscriber registration is protected by an
  ``asyncio.Lock`` and the sync path uses the loop's thread-safe scheduler.

Usage
-----
    bus = EventBus()

    # producer (async context)
    await bus.publish(LampEvent(EventType.FACE_DETECTED, {"face_id": 1}))

    # consumer (async context)
    async for event in bus.subscribe(EventType.FACE_DETECTED):
        await handle(event)

    # producer from an executor thread
    bus.publish_sync(LampEvent(EventType.FACE_LOST, {}))
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import AsyncGenerator

logger = logging.getLogger(__name__)


# ── Event taxonomy ────────────────────────────────────────────────────────────

class EventType(Enum):
    # Perception
    GAZE_READING = auto()         # payload: {"score": float, "landmarks": list | None}
    FACE_DETECTED = auto()        # payload: {"face_id": int, "bbox": list[float]}
    FACE_LOST = auto()            # payload: {"face_id": int}

    # Engagement
    USER_ENGAGED = auto()         # payload: {"score": float}
    USER_DISENGAGED = auto()      # payload: {"score": float}

    # Object / scene
    OBJECT_DETECTED = auto()      # payload: {"labels": list[str], "confidences": list[float]}
    SCENE_SCAN_COMPLETE = auto()  # payload: {"description": str, "objects": list[str]}

    # Speech
    SPEECH_START = auto()         # payload: {}
    SPEECH_END = auto()           # payload: {}
    UTTERANCE_READY = auto()      # payload: {"text": str, "confidence": float}

    # Environment
    TV_PLAYING = auto()           # payload: {"flicker_score": float}
    TV_STOPPED = auto()           # payload: {}

    # Control / lifecycle
    BEHAVIOR_COMMAND = auto()     # payload: {"command": str, "args": dict}
    STATE_CHANGED = auto()        # payload: {"from": str, "to": str, "reason": str}
    SHUTDOWN = auto()             # payload: {}


# ── Event dataclass ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LampEvent:
    """Immutable event object propagated through the bus."""

    event_type: EventType
    payload: dict
    timestamp: float = field(default_factory=time.monotonic)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"LampEvent({self.event_type.name}, "
            f"ts={self.timestamp:.3f}, payload={self.payload!r})"
        )


# ── Internal subscriber record ────────────────────────────────────────────────

@dataclass
class _Subscriber:
    queue: asyncio.Queue[LampEvent]
    event_type: EventType | None  # None → receive every event type


# ── Event bus ─────────────────────────────────────────────────────────────────

class EventBus:
    """Thread-safe, async-first event bus with per-subscriber queues.

    Parameters
    ----------
    queue_maxsize:
        Maximum number of events buffered per subscriber before the oldest
        incoming event is dropped (default 256).  Raising this value trades
        memory for resilience against bursty traffic.
    """

    def __init__(self, queue_maxsize: int = 256) -> None:
        self._queue_maxsize = queue_maxsize
        self._subscribers: list[_Subscriber] = []
        self._lock = asyncio.Lock()

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _add_subscriber(self, event_type: EventType | None) -> _Subscriber:
        sub = _Subscriber(
            queue=asyncio.Queue(maxsize=self._queue_maxsize),
            event_type=event_type,
        )
        async with self._lock:
            self._subscribers.append(sub)
        logger.debug(
            "EventBus: subscriber registered for %s (total=%d)",
            event_type.name if event_type else "ALL",
            len(self._subscribers),
        )
        return sub

    async def _remove_subscriber(self, sub: _Subscriber) -> None:
        async with self._lock:
            try:
                self._subscribers.remove(sub)
            except ValueError:
                pass  # already removed — harmless
        logger.debug(
            "EventBus: subscriber removed (remaining=%d)",
            len(self._subscribers),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    async def publish(self, event: LampEvent) -> None:
        """Deliver *event* to all matching subscribers.

        Subscribers whose queues are full receive a warning and the event is
        dropped for that subscriber rather than blocking the producer.
        """
        async with self._lock:
            targets = list(self._subscribers)

        dropped = 0
        for sub in targets:
            if sub.event_type is None or sub.event_type == event.event_type:
                try:
                    sub.queue.put_nowait(event)
                except asyncio.QueueFull:
                    dropped += 1

        if dropped:
            logger.warning(
                "EventBus: %d subscriber(s) had full queues — dropped %s",
                dropped,
                event.event_type.name,
            )

    def publish_sync(self, event: LampEvent) -> None:
        """Publish *event* from a non-async thread or executor callback.

        Schedules :meth:`publish` on the running event loop via
        ``call_soon_threadsafe``; safe to call from ``concurrent.futures``
        worker threads.
        """
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            logger.error(
                "EventBus.publish_sync: no running event loop — event %s lost",
                event.event_type.name,
            )
            return
        loop.call_soon_threadsafe(
            lambda: asyncio.ensure_future(self.publish(event), loop=loop)
        )

    async def subscribe(self, event_type: EventType) -> AsyncGenerator[LampEvent, None]:
        """Yield events of a specific *event_type* as an async generator.

        The subscriber is automatically unregistered when the caller breaks out
        of the loop or an exception propagates.

        Example
        -------
            async for event in bus.subscribe(EventType.FACE_DETECTED):
                await handle(event)
        """
        sub = await self._add_subscriber(event_type)
        try:
            while True:
                event = await sub.queue.get()
                yield event
                if event.event_type == EventType.SHUTDOWN:
                    break
        finally:
            await self._remove_subscriber(sub)

    async def subscribe_all(self) -> AsyncGenerator[LampEvent, None]:
        """Yield every event regardless of type.

        Useful for system-level logging, metrics collection, or the central
        orchestration loop.

        Example
        -------
            async for event in bus.subscribe_all():
                await log_event(event)
        """
        sub = await self._add_subscriber(None)
        try:
            while True:
                event = await sub.queue.get()
                yield event
                if event.event_type == EventType.SHUTDOWN:
                    break
        finally:
            await self._remove_subscriber(sub)
