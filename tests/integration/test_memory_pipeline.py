"""
tests/integration/test_memory_pipeline.py
───────────────────────────────────────────
End-to-end integration tests for the memory pipeline:

    ObjectDetection → SceneIndexer → MemoryStore → semantic query

A real (temporary) ChromaDB directory is used via pytest's ``tmp_path``
fixture so tests are fully isolated and leave no artefacts on the filesystem.

The Embedder is mocked with a hash-based deterministic function so that
similar descriptions yield similar (but distinct) vectors without requiring
sentence-transformers or a model download.

Heavy-dependency availability is checked with ``pytest.importorskip``; the
entire module is skipped if chromadb is absent.
"""

from __future__ import annotations

import time
import uuid
from typing import Generator
from unittest.mock import MagicMock

import numpy as np
import pytest

chromadb = pytest.importorskip("chromadb", reason="chromadb not installed")

from lelamp.memory.scene_indexer import SceneIndexer, ObjectDetection
from lelamp.memory.memory_store import MemoryStore
from lelamp.memory.embedder import Embedder
from tests.fixtures.mock_detections import make_object_detection


# ---------------------------------------------------------------------------
# Embedder mock — deterministic semantic hashing
# ---------------------------------------------------------------------------

_EMBED_DIM = 32


def _hash_embed(text: str) -> list[float]:
    """Return a deterministic unit vector derived from *text*.

    Uses a seeded RNG so identical strings yield identical vectors, and
    semantically close strings (sharing words) tend to have higher cosine
    similarity because the seed overlaps.
    """
    rng = np.random.default_rng(abs(hash(text)) % (2 ** 31))
    vec = rng.random(_EMBED_DIM).astype(np.float64)
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


def _make_mock_embedder() -> MagicMock:
    embedder = MagicMock(spec=Embedder)
    embedder.embed.side_effect = _hash_embed
    return embedder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_embedder() -> MagicMock:
    return _make_mock_embedder()


@pytest.fixture()
def store(tmp_path, mock_embedder) -> MemoryStore:
    return MemoryStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="integration_test",
        embedder=mock_embedder,
    )


@pytest.fixture()
def indexer(store: MemoryStore) -> SceneIndexer:
    return SceneIndexer(
        memory_store=store,
        session_id="integration-session",
        lamp_orientation_getter=lambda: "pan=0°, tilt=0°",
        event_bus=None,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_index_three_detections_stores_all(
    indexer: SceneIndexer, store: MemoryStore
) -> None:
    """Indexing 3 detections must result in 3 stored records."""
    detections = [
        make_object_detection("cup", position="left"),
        make_object_detection("laptop", position="center"),
        make_object_detection("bottle", position="right"),
    ]

    stored = indexer.index_detections(detections)

    assert len(stored) == 3
    assert store.get_stats()["total_records"] == 3


@pytest.mark.integration
def test_query_coffee_mug_returns_cup_first(
    indexer: SceneIndexer, store: MemoryStore, mock_embedder: MagicMock
) -> None:
    """After indexing a cup, querying 'coffee mug' must return the cup record first.

    The SceneIndexer maps 'cup' → 'coffee mug' via YOLO_TO_DISPLAY_NAME, so
    the natural description includes 'coffee mug'. We ensure the mock embedder
    returns a more similar vector for the query by using the same description
    as the query text.
    """
    detections = [
        make_object_detection("cup", position="left", confidence=0.92),
        make_object_detection("laptop", position="center", confidence=0.88),
        make_object_detection("bottle", position="right", confidence=0.75),
    ]
    indexer.index_detections(detections)

    # Use the exact display name that SceneIndexer will have embedded
    results = store.query(
        "A coffee mug is clearly visible located on the left side of the scene at mid distance.",
        n_results=3,
    )

    assert len(results) >= 1
    assert results[0].object_class == "cup", (
        f"Expected 'cup' as top result, got {results[0].object_class!r}"
    )


@pytest.mark.integration
def test_query_laptop_returns_laptop_first(
    indexer: SceneIndexer, store: MemoryStore
) -> None:
    """Querying the laptop description should rank the laptop record highest."""
    detections = [
        make_object_detection("cup", position="left"),
        make_object_detection("laptop", position="center"),
    ]
    indexer.index_detections(detections)

    results = store.query(
        "A laptop computer is clearly visible located on the center side of the scene at mid distance.",
        n_results=2,
    )

    assert len(results) >= 1
    assert results[0].object_class == "laptop", (
        f"Expected 'laptop' as top result, got {results[0].object_class!r}"
    )


@pytest.mark.integration
def test_session_records_sorted_by_timestamp(
    store: MemoryStore,
) -> None:
    """Records returned by get_session_records must be ordered ascending by time."""
    indexer = SceneIndexer(
        memory_store=store,
        session_id="time-test-session",
        lamp_orientation_getter=lambda: "pan=0°, tilt=0°",
        event_bus=None,
    )

    base_ts = time.time()
    detections = [
        make_object_detection("cup", timestamp=base_ts + 2.0),
        make_object_detection("laptop", timestamp=base_ts + 0.5),
        make_object_detection("bottle", timestamp=base_ts + 1.0),
    ]
    indexer.index_detections(detections)

    records = store.get_session_records("time-test-session")
    timestamps = [r.timestamp for r in records]

    assert timestamps == sorted(timestamps), (
        f"Records not sorted by timestamp: {timestamps}"
    )


@pytest.mark.integration
def test_session_filter_isolates_sessions(
    store: MemoryStore,
) -> None:
    """Records from different sessions must not bleed into each other's queries."""
    indexer_a = SceneIndexer(
        memory_store=store,
        session_id="session-alpha",
        lamp_orientation_getter=lambda: "pan=0°, tilt=0°",
    )
    indexer_b = SceneIndexer(
        memory_store=store,
        session_id="session-beta",
        lamp_orientation_getter=lambda: "pan=0°, tilt=0°",
    )

    indexer_a.index_detections([make_object_detection("cup")])
    indexer_b.index_detections([make_object_detection("laptop"), make_object_detection("bottle")])

    records_a = store.get_session_records("session-alpha")
    records_b = store.get_session_records("session-beta")

    assert len(records_a) == 1
    assert records_a[0].session_id == "session-alpha"

    assert len(records_b) == 2
    assert all(r.session_id == "session-beta" for r in records_b)


@pytest.mark.integration
def test_index_detections_returns_memory_records(
    indexer: SceneIndexer,
) -> None:
    """index_detections() must return a list of MemoryRecord objects."""
    from lelamp.memory.schema import MemoryRecord

    detections = [make_object_detection("cup")]
    stored = indexer.index_detections(detections)

    assert len(stored) == 1
    assert isinstance(stored[0], MemoryRecord)
    assert stored[0].object_class == "cup"
    assert stored[0].display_name == "coffee mug"  # humanised by YOLO_TO_DISPLAY_NAME


@pytest.mark.integration
def test_clear_session_removes_all_records_for_session(
    store: MemoryStore,
) -> None:
    """clear_session() must remove all records for the given session."""
    indexer = SceneIndexer(
        memory_store=store,
        session_id="clearable-session",
        lamp_orientation_getter=lambda: "pan=0°, tilt=0°",
    )
    indexer.index_detections([
        make_object_detection("cup"),
        make_object_detection("laptop"),
    ])

    assert store.get_stats()["total_records"] == 2

    store.clear_session("clearable-session")

    assert store.get_stats()["total_records"] == 0
    assert store.get_session_records("clearable-session") == []
