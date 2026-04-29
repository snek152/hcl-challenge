"""
lelamp/memory/scene_indexer.py
───────────────────────────────
Converts raw YOLO ``ObjectDetection`` results into ``MemoryRecord`` objects
and stores them in the ``MemoryStore``.

After every batch of detections is indexed an ``EventType.SCENE_SCAN_COMPLETE``
event is published on the ``EventBus`` with a payload dict that includes the
count of newly stored records.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

from lelamp.core.event_bus import EventBus, EventType, LampEvent
from lelamp.memory.memory_store import MemoryStore
from lelamp.memory.schema import MemoryRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ObjectDetection dataclass (mirrors perception/object_detector.py)
# ---------------------------------------------------------------------------

@dataclass
class ObjectDetection:
    """Single YOLO detection result as produced by the perception layer."""

    object_id: str
    class_name: str
    confidence: float
    bbox_xyxy: tuple
    frame_position: str   # e.g. "left", "center", "right"
    depth_zone: str       # e.g. "near", "mid", "far"
    scene_description: str
    timestamp: float


# ---------------------------------------------------------------------------
# Display-name mapping
# ---------------------------------------------------------------------------

YOLO_TO_DISPLAY_NAME: dict[str, str] = {
    # Kitchen / desk
    "cup": "coffee mug",
    "bottle": "water bottle",
    "bowl": "bowl",
    "fork": "fork",
    "knife": "knife",
    "spoon": "spoon",
    "wine glass": "glass",
    # Electronics
    "cell phone": "phone",
    "laptop": "laptop computer",
    "keyboard": "keyboard",
    "mouse": "computer mouse",
    "remote": "remote control",
    "tv": "television",
    "monitor": "monitor",
    # Furniture & stationery
    "book": "book",
    "chair": "chair",
    "couch": "couch",
    "potted plant": "plant",
    "vase": "vase",
    "clock": "clock",
    # Bags & accessories
    "backpack": "backpack",
    "handbag": "handbag",
    "suitcase": "suitcase",
    "umbrella": "umbrella",
    # People & animals (scene context)
    "person": "person",
    "cat": "cat",
    "dog": "dog",
}


def _humanise(class_name: str) -> str:
    """Return a friendly display name for a YOLO class label."""
    return YOLO_TO_DISPLAY_NAME.get(class_name.lower(), class_name.lower())


# ---------------------------------------------------------------------------
# SceneIndexer
# ---------------------------------------------------------------------------

class SceneIndexer:
    """Converts YOLO detections to ``MemoryRecord`` objects and persists them.

    Parameters
    ----------
    memory_store:
        The ``MemoryStore`` instance to write records into.
    session_id:
        Unique identifier for the current observation session.
    lamp_orientation_getter:
        Zero-argument callable that returns a string describing the current
        lamp orientation, e.g. ``"pan=15°, tilt=-5°"``.
    event_bus:
        Optional ``EventBus`` to publish ``SCENE_SCAN_COMPLETE`` events on.
        If *None*, no events are published.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        session_id: str,
        lamp_orientation_getter: Callable[[], str],
        event_bus: Optional[EventBus] = None,
    ) -> None:
        self._store = memory_store
        self._session_id = session_id
        self._get_orientation = lamp_orientation_getter
        self._event_bus = event_bus

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_detections(self, detections: list[ObjectDetection]) -> list[MemoryRecord]:
        """Convert *detections* to ``MemoryRecord`` objects and store them.

        Parameters
        ----------
        detections:
            List of ``ObjectDetection`` instances from the YOLO pipeline.

        Returns
        -------
        list[MemoryRecord]
            The newly created and stored records, one per detection.
        """
        stored: list[MemoryRecord] = []
        orientation = self._get_orientation()

        for detection in detections:
            try:
                record = self._build_record(detection, orientation)
                self._store.add_record(record)
                stored.append(record)
                logger.debug(
                    "SceneIndexer: indexed '%s' at %s / %s",
                    record.display_name,
                    record.frame_position,
                    record.depth_zone,
                )
            except Exception:
                logger.warning(
                    "SceneIndexer: failed to index detection '%s'",
                    detection.class_name,
                    exc_info=True,
                )

        # Publish completion event (fire-and-forget into the running loop if
        # one exists; otherwise skip — we are likely in a synchronous context).
        if self._event_bus is not None:
            self._publish_complete(len(stored))

        logger.info(
            "SceneIndexer: indexed %d / %d detections for session '%s'",
            len(stored),
            len(detections),
            self._session_id,
        )
        return stored

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_record(
        self, detection: ObjectDetection, orientation: str
    ) -> MemoryRecord:
        """Assemble a ``MemoryRecord`` from a single ``ObjectDetection``."""
        display_name = _humanise(detection.class_name)
        description = self._build_description(detection, display_name)
        spatial_context = f"{detection.frame_position} side, {detection.depth_zone} distance"
        timestamp_human = time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(detection.timestamp)
        )

        return MemoryRecord(
            session_id=self._session_id,
            object_class=detection.class_name,
            display_name=display_name,
            natural_description=description,
            spatial_context=spatial_context,
            frame_position=detection.frame_position,
            depth_zone=detection.depth_zone,
            timestamp=detection.timestamp,
            timestamp_human=timestamp_human,
            confidence=detection.confidence,
            lamp_orientation=orientation,
        )

    def _build_description(
        self, detection: ObjectDetection, display_name: str
    ) -> str:
        """Build a rich natural-language description for embedding.

        The description is intentionally verbose so that semantic search can
        match a wide variety of natural-language queries about the object.
        """
        confidence_qualifier = (
            "clearly visible"
            if detection.confidence >= 0.85
            else "visible"
            if detection.confidence >= 0.65
            else "faintly visible"
        )

        depth_label = {
            "near": "close",
            "mid": "middle",
            "far": "far",
        }.get(detection.depth_zone, detection.depth_zone)

        parts = [
            f"A {display_name} is {confidence_qualifier} located on the "
            f"{detection.frame_position} side of the scene at {depth_label} distance.",
        ]

        if detection.scene_description:
            parts.append(detection.scene_description)

        return " ".join(parts)

    def _publish_complete(self, record_count: int) -> None:
        """Schedule a SCENE_SCAN_COMPLETE event on the event bus."""
        payload = {
            "session_id": self._session_id,
            "record_count": record_count,
        }
        event = LampEvent(
            event_type=EventType.SCENE_SCAN_COMPLETE,
            payload=payload,
        )
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._event_bus.publish(event))
        except RuntimeError:
            # No running event loop — best-effort only.
            logger.debug(
                "SceneIndexer: no running event loop; SCENE_SCAN_COMPLETE not published"
            )
