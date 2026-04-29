"""
lelamp/memory/memory_store.py
──────────────────────────────
ChromaDB-backed persistent vector store for LeLamp scene memories.

Design notes
------------
- Uses ``PersistentClient`` so observations survive process restarts.
- Embeddings are computed externally by ``Embedder`` and passed to Chroma
  via the ``embeddings`` parameter — this keeps the embedding model
  swappable without touching storage code.
- Filtering by ``session_id`` uses ChromaDB's ``where`` clause on metadata.
- All ChromaDB exceptions bubble up as-is; callers should handle them.
"""

from __future__ import annotations

import logging
from typing import Optional

from lelamp.memory.embedder import Embedder
from lelamp.memory.schema import MemoryRecord

logger = logging.getLogger(__name__)

try:
    import chromadb
    from chromadb import PersistentClient
    from chromadb.api.models.Collection import Collection

    _CHROMADB_AVAILABLE = True
except ImportError:
    chromadb = None  # type: ignore[assignment]
    PersistentClient = None  # type: ignore[assignment,misc]
    Collection = None  # type: ignore[assignment]
    _CHROMADB_AVAILABLE = False


class MemoryStore:
    """Persistent semantic memory backed by ChromaDB.

    Parameters
    ----------
    persist_dir:
        Directory where ChromaDB will store its SQLite database and any
        vector index artefacts.  Created automatically if absent.
    collection_name:
        Name of the ChromaDB collection.  A new collection is created on
        first use; existing collections are re-opened transparently.
    embedder:
        ``Embedder`` instance used to convert text to vectors before
        storage and at query time.
    """

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedder: Embedder,
    ) -> None:
        if not _CHROMADB_AVAILABLE:
            raise ImportError(
                "chromadb is required for MemoryStore but is not installed. "
                "Install it with:\n\n"
                "    pip install chromadb\n\n"
                "or run:  pip install -r requirements.txt"
            )

        self._embedder = embedder
        self._collection_name = collection_name

        logger.info(
            "MemoryStore: opening PersistentClient at '%s', collection='%s'",
            persist_dir,
            collection_name,
        )
        self._client = PersistentClient(path=persist_dir)
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "MemoryStore: ready — %d existing records",
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_record(self, record: MemoryRecord) -> None:
        """Upsert *record* into the collection.

        Using upsert (rather than add) means re-indexing the same
        ``record_id`` is safe — it simply overwrites the previous entry.
        """
        document = record.to_chroma_document()
        metadata = record.to_chroma_metadata()
        embedding = self._embedder.embed(document)

        self._collection.upsert(
            ids=[record.record_id],
            documents=[document],
            metadatas=[metadata],
            embeddings=[embedding],
        )
        logger.debug(
            "MemoryStore: upserted record '%s' (%s)",
            record.record_id,
            record.display_name,
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        session_id: Optional[str] = None,
    ) -> list[MemoryRecord]:
        """Semantic nearest-neighbour search.

        Parameters
        ----------
        query_text:
            Natural-language query string.
        n_results:
            Maximum number of results to return.
        session_id:
            When provided, restrict results to records belonging to this
            session (via a ChromaDB ``where`` metadata filter).

        Returns
        -------
        list[MemoryRecord]
            Records ordered by descending relevance (closest embedding first).
        """
        total = self._collection.count()
        if total == 0:
            return []

        # Clamp n_results to available records to avoid ChromaDB errors.
        effective_n = min(n_results, total)

        query_embedding = self._embedder.embed(query_text)

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": effective_n,
            "include": ["documents", "metadatas", "distances"],
        }
        if session_id is not None:
            kwargs["where"] = {"session_id": session_id}

        results = self._collection.query(**kwargs)

        records: list[MemoryRecord] = []
        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]

        for doc, meta in zip(documents[0], metadatas[0]):
            try:
                records.append(MemoryRecord.from_chroma(doc, meta))
            except Exception:
                logger.warning(
                    "MemoryStore: could not deserialise record from metadata %r",
                    meta,
                    exc_info=True,
                )

        return records

    def get_session_records(self, session_id: str) -> list[MemoryRecord]:
        """Return all records for *session_id*, ordered by ascending timestamp."""
        results = self._collection.get(
            where={"session_id": session_id},
            include=["documents", "metadatas"],
        )

        records: list[MemoryRecord] = []
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []

        for doc, meta in zip(documents, metadatas):
            try:
                records.append(MemoryRecord.from_chroma(doc, meta))
            except Exception:
                logger.warning(
                    "MemoryStore: could not deserialise session record %r",
                    meta,
                    exc_info=True,
                )

        records.sort(key=lambda r: r.timestamp)
        return records

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def clear_session(self, session_id: str) -> None:
        """Delete all records belonging to *session_id* from the collection."""
        existing = self._collection.get(
            where={"session_id": session_id},
            include=[],
        )
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
            logger.info(
                "MemoryStore: cleared %d records for session '%s'",
                len(ids),
                session_id,
            )
        else:
            logger.debug(
                "MemoryStore: clear_session called but no records found for '%s'",
                session_id,
            )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return basic statistics about the collection."""
        total_records = self._collection.count()

        # Determine distinct session count by fetching all session_id metadata.
        # For very large collections a dedicate index would be better, but for
        # a desk-lamp workload this is perfectly adequate.
        all_meta = self._collection.get(include=["metadatas"])
        metadatas = all_meta.get("metadatas") or []
        session_ids = {m.get("session_id") for m in metadatas if m.get("session_id")}

        return {
            "total_records": total_records,
            "session_count": len(session_ids),
            "collection_name": self._collection_name,
        }
