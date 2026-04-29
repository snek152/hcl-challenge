"""
lelamp/memory/embedder.py
─────────────────────────
Thin wrapper around sentence-transformers for producing dense embeddings.

Design notes
------------
- Lazy initialisation: the heavy model download only happens on the first
  call to ``embed()`` or ``embed_batch()``, not at construction time.
- Thread safety: a ``threading.Lock`` guards the one-time model load so
  that concurrent first-callers don't race to download / initialise.
- Graceful degradation: if sentence-transformers is not installed the
  ``ImportError`` is caught at load time and re-raised with clear
  installation instructions when the model is actually needed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Attempt import at module level so we can detect absence early, but we do
# NOT fail loudly here — the error is surfaced only when embed() is called.
try:
    from sentence_transformers import SentenceTransformer as _SentenceTransformer

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SentenceTransformer = None  # type: ignore[assignment,misc]
    _SENTENCE_TRANSFORMERS_AVAILABLE = False


class Embedder:
    """Lazily-initialised, thread-safe sentence embedding wrapper.

    Parameters
    ----------
    model_name:
        Any model identifier accepted by ``sentence-transformers``
        (HuggingFace Hub name or local path).  Defaults to the compact
        ``all-MiniLM-L6-v2`` which gives a good quality/speed trade-off.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model: Optional[object] = None  # _SentenceTransformer instance
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single *text* string."""
        model = self._get_model()
        vector = model.encode(text, convert_to_numpy=True)
        return vector.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a list of *texts* in one pass.

        Batch encoding is significantly faster than calling :meth:`embed`
        in a loop because it fully utilises the underlying model's batched
        inference.
        """
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, convert_to_numpy=True)
        return [v.tolist() for v in vectors]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self) -> object:
        """Return the underlying ``SentenceTransformer``, loading it once."""
        if self._model is not None:
            return self._model

        with self._lock:
            # Double-checked locking: another thread may have loaded between
            # the outer check and acquiring the lock.
            if self._model is not None:
                return self._model

            if not _SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError(
                    "sentence-transformers is required for embedding but is not installed. "
                    "Install it with:\n\n"
                    "    pip install sentence-transformers\n\n"
                    "or run:  pip install -r requirements.txt"
                )

            logger.info("Embedder: loading model '%s' …", self._model_name)
            t0 = time.perf_counter()
            self._model = _SentenceTransformer(self._model_name)
            elapsed = time.perf_counter() - t0
            logger.info(
                "Embedder: model '%s' loaded in %.2f s", self._model_name, elapsed
            )

        return self._model
