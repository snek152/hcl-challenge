"""
tests/unit/test_memory_store.py
──────────────────────────────────
Unit tests for :class:`~lelamp.memory.memory_store.MemoryStore` and
:class:`~lelamp.memory.schema.MemoryRecord`.

All tests use an in-memory (temporary directory) ChromaDB instance and a
mocked :class:`~lelamp.memory.embedder.Embedder` that returns deterministic
dummy vectors — no model download occurs.
"""

from __future__ import annotations

import time
import uuid
from typing import Generator
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")

from lelamp.memory.schema import MemoryRecord
from lelamp.memory.memory_store import MemoryStore
from lelamp.memory.embedder import Embedder
from tests.fixtures.mock_detections import make_memory_record


# ---------------------------------------------------------------------------
# Embedder mock
# ---------------------------------------------------------------------------

def _make_mock_embedder(dim: int = 16) -> MagicMock:
    """Return a mock Embedder that produces random-but-deterministic vectors.

    We use a consistent RNG seeded from the text so that semantically distinct
    strings yield different vectors, while the same string always yields the
    same vector.  This lets the similarity search behave predictably in tests.
    """
    embedder = MagicMock(spec=Embedder)

    def _embed(text: str) -> list[float]:
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        return rng.random(dim).tolist()

    embedder.embed.side_effect = _embed
    return embedder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_embedder() -> MagicMock:
    return _make_mock_embedder()


@pytest.fixture()
def store(tmp_path, mock_embedder) -> MemoryStore:
    """A fresh MemoryStore backed by a temporary ChromaDB directory."""
    return MemoryStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_collection",
        embedder=mock_embedder,
    )


# ---------------------------------------------------------------------------
# Helper that produces a record with a known embedding key
# ---------------------------------------------------------------------------

def _record_with_description(
    description: str,
    session_id: str = "sess-1",
    object_class: str = "cup",
    timestamp: float | None = None,
) -> MemoryRecord:
    ts = timestamp if timestamp is not None else time.time()
    return MemoryRecord(
        record_id=str(uuid.uuid4()),
        session_id=session_id,
        object_class=object_class,
        display_name=object_class,
        natural_description=description,
        spatial_context="left side, mid distance",
        frame_position="left",
        depth_zone="mid",
        timestamp=ts,
        timestamp_human=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
        confidence=0.9,
        lamp_orientation="pan=0°, tilt=0°",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_add_and_query_record(store: MemoryStore) -> None:
    """Adding one record and querying with matching text returns it."""
    description = "A coffee mug is clearly visible on the left side of the scene."
    record = _record_with_description(description)
    store.add_record(record)

    results = store.query(query_text=description, n_results=1)

    assert len(results) == 1
    assert results[0].record_id == record.record_id
    assert results[0].natural_description == description


@pytest.mark.unit
def test_query_returns_closest_match(store: MemoryStore) -> None:
    """Among 3 records the query returns the one with the highest similarity.

    Because our mock embedder hashes the document text deterministically, we
    can ensure the 'coffee mug' description is closest to the 'coffee mug'
    query by embedding them identically (same text used for both).
    """
    target_text = "A coffee mug is visible on the left."
    records = [
        _record_with_description(target_text, object_class="cup"),
        _record_with_description("A laptop computer is on the desk.", object_class="laptop"),
        _record_with_description("A water bottle is on the right.", object_class="bottle"),
    ]
    for r in records:
        store.add_record(r)

    results = store.query(query_text=target_text, n_results=3)

    assert len(results) >= 1
    # The record whose description exactly matches the query must rank first
    assert results[0].object_class == "cup"


@pytest.mark.unit
def test_session_filter_returns_only_matching_session(store: MemoryStore) -> None:
    """Passing ``session_id`` to query() restricts results to that session."""
    r_a1 = _record_with_description("Cup on left.", session_id="session-A")
    r_a2 = _record_with_description("Laptop on desk.", session_id="session-A")
    r_b1 = _record_with_description("Phone on right.", session_id="session-B")

    for r in (r_a1, r_a2, r_b1):
        store.add_record(r)

    results = store.query(
        query_text="object in scene",
        n_results=5,
        session_id="session-A",
    )

    returned_sessions = {r.session_id for r in results}
    assert returned_sessions == {"session-A"}
    assert len(results) == 2


@pytest.mark.unit
def test_get_session_records_sorted_by_timestamp(store: MemoryStore) -> None:
    """get_session_records() must return records in ascending timestamp order."""
    base_ts = time.time()
    records = [
        _record_with_description("First object", session_id="s1", timestamp=base_ts + 2.0),
        _record_with_description("Second object", session_id="s1", timestamp=base_ts + 0.5),
        _record_with_description("Third object", session_id="s1", timestamp=base_ts + 1.0),
    ]
    for r in records:
        store.add_record(r)

    results = store.get_session_records("s1")

    assert len(results) == 3
    timestamps = [r.timestamp for r in results]
    assert timestamps == sorted(timestamps)


@pytest.mark.unit
def test_clear_session_removes_only_that_session(store: MemoryStore) -> None:
    """clear_session() must delete records for the named session only."""
    r_keep = _record_with_description("Keep me", session_id="keep")
    r_del1 = _record_with_description("Delete A", session_id="delete")
    r_del2 = _record_with_description("Delete B", session_id="delete")

    for r in (r_keep, r_del1, r_del2):
        store.add_record(r)

    store.clear_session("delete")

    remaining = store.get_session_records("keep")
    deleted = store.get_session_records("delete")

    assert len(remaining) == 1
    assert remaining[0].record_id == r_keep.record_id
    assert len(deleted) == 0


@pytest.mark.unit
def test_get_stats_correct_counts(store: MemoryStore) -> None:
    """get_stats() must report accurate total_records and session_count."""
    for i in range(3):
        store.add_record(
            _record_with_description(f"Object {i}", session_id="sess-1")
        )
    for i in range(2):
        store.add_record(
            _record_with_description(f"Object {i}", session_id="sess-2")
        )

    stats = store.get_stats()

    assert stats["total_records"] == 5
    assert stats["session_count"] == 2
    assert stats["collection_name"] == "test_collection"


@pytest.mark.unit
def test_get_stats_empty_store(store: MemoryStore) -> None:
    """get_stats() on an empty store must return zero counts."""
    stats = store.get_stats()
    assert stats["total_records"] == 0
    assert stats["session_count"] == 0


@pytest.mark.unit
def test_memory_record_round_trip_through_chroma_serialisation() -> None:
    """to_chroma_metadata() + from_chroma() must preserve every field."""
    ts = 1_700_000_000.0
    original = MemoryRecord(
        record_id="abc-123",
        session_id="sess-rt",
        object_class="laptop",
        display_name="laptop computer",
        natural_description="A laptop computer is clearly visible on the center.",
        spatial_context="center side, near distance",
        frame_position="center",
        depth_zone="near",
        timestamp=ts,
        timestamp_human="2023-11-14 22:13:20",
        confidence=0.87,
        lamp_orientation="pan=5°, tilt=-3°",
    )

    document = original.to_chroma_document()
    metadata = original.to_chroma_metadata()
    restored = MemoryRecord.from_chroma(document, metadata)

    assert restored.record_id == original.record_id
    assert restored.session_id == original.session_id
    assert restored.object_class == original.object_class
    assert restored.display_name == original.display_name
    assert restored.natural_description == original.natural_description
    assert restored.spatial_context == original.spatial_context
    assert restored.frame_position == original.frame_position
    assert restored.depth_zone == original.depth_zone
    assert restored.timestamp == pytest.approx(original.timestamp)
    assert restored.timestamp_human == original.timestamp_human
    assert restored.confidence == pytest.approx(original.confidence)
    assert restored.lamp_orientation == original.lamp_orientation


@pytest.mark.unit
def test_query_empty_store_returns_empty_list(store: MemoryStore) -> None:
    """Querying an empty store must return an empty list without error."""
    results = store.query("anything", n_results=5)
    assert results == []


@pytest.mark.unit
def test_add_record_upsert_overwrites_duplicate(
    store: MemoryStore, mock_embedder: MagicMock
) -> None:
    """Adding the same record_id twice must update, not duplicate."""
    record = make_memory_record(session_id="sess-upsert")
    store.add_record(record)

    # Modify the description and re-add with the same record_id
    updated = record.model_copy(
        update={"natural_description": "Updated description for the same record."}
    )
    store.add_record(updated)

    stats = store.get_stats()
    assert stats["total_records"] == 1  # still only one record
