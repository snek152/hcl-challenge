"""
lelamp/memory/schema.py
───────────────────────
Pydantic models for the LeLamp memory layer.

MemoryRecord is the canonical in-memory representation of a single observed
object.  It round-trips cleanly to/from ChromaDB's (document, metadata) pair.
"""

from __future__ import annotations

import time
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _time_ago(ts: float) -> str:
    """Return a human-friendly relative time string for *ts* (UNIX epoch)."""
    delta = max(0.0, time.time() - ts)
    if delta < 60:
        return "just now"
    if delta < 3600:
        minutes = int(delta / 60)
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    if delta < 86400:
        hours = int(delta / 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = int(delta / 86400)
    return f"{days} day{'s' if days != 1 else ''} ago"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class MemoryRecord(BaseModel):
    """A single observation stored in (and retrieved from) ChromaDB."""

    record_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    object_class: str          # raw YOLO class label
    display_name: str          # humanised label, e.g. "coffee mug"
    natural_description: str   # full sentence used as the embedding document
    spatial_context: str       # e.g. "left side, near distance"
    frame_position: str        # e.g. "left", "center", "right"
    depth_zone: str            # e.g. "near", "mid", "far"
    timestamp: float           # UNIX epoch when the object was observed
    timestamp_human: str       # ISO-style wall-clock string, stored for display
    confidence: float          # detection confidence in [0, 1]
    lamp_orientation: str      # e.g. "pan=15°, tilt=-5°"

    # ------------------------------------------------------------------
    # Computed property
    # ------------------------------------------------------------------

    @property
    def time_ago(self) -> str:
        """Human-friendly relative timestamp, e.g. '2 minutes ago'."""
        return _time_ago(self.timestamp)

    # ------------------------------------------------------------------
    # ChromaDB serialisation
    # ------------------------------------------------------------------

    def to_chroma_document(self) -> str:
        """Return the text that will be embedded and stored as the document."""
        return self.natural_description

    def to_chroma_metadata(self) -> dict:
        """Return a flat dict of scalars suitable for ChromaDB metadata."""
        return {
            "record_id": self.record_id,
            "session_id": self.session_id,
            "object_class": self.object_class,
            "display_name": self.display_name,
            "spatial_context": self.spatial_context,
            "frame_position": self.frame_position,
            "depth_zone": self.depth_zone,
            "timestamp": self.timestamp,
            "timestamp_human": self.timestamp_human,
            "confidence": self.confidence,
            "lamp_orientation": self.lamp_orientation,
        }

    @classmethod
    def from_chroma(cls, document: str, metadata: dict) -> "MemoryRecord":
        """Reconstruct a MemoryRecord from a ChromaDB query result row."""
        return cls(
            record_id=metadata["record_id"],
            session_id=metadata["session_id"],
            object_class=metadata["object_class"],
            display_name=metadata["display_name"],
            natural_description=document,
            spatial_context=metadata["spatial_context"],
            frame_position=metadata["frame_position"],
            depth_zone=metadata["depth_zone"],
            timestamp=float(metadata["timestamp"]),
            timestamp_human=metadata["timestamp_human"],
            confidence=float(metadata["confidence"]),
            lamp_orientation=metadata["lamp_orientation"],
        )


class SessionInfo(BaseModel):
    """Lightweight metadata for an observation session."""

    session_id: str
    start_time: float
    object_count: int = 0
