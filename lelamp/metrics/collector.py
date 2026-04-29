"""
lelamp/metrics/collector.py
─────────────────────────────
MetricsCollector — thread-safe, in-process time-series metrics store.

Design
------
- Three internal stores: latency samples (``deque[float]``), counters
  (``int``), and raw event payloads (``deque[dict]``).
- Every store is protected by a single ``threading.Lock`` so both asyncio
  tasks and executor threads can record safely without races.
- Latency percentiles are computed on-demand using ``statistics.quantiles``
  (Python 3.10+) to avoid storing sorted copies.
- A ``timed`` context manager wraps any block of code and records the
  elapsed wall-clock time in milliseconds.
- ``get_summary`` returns a serialisable dict suitable for JSON export.
- A module-level singleton ``_collector`` is exposed via ``get_metrics()``
  so all modules share one instance without explicit dependency injection.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Generator

# ── Metric name constants ─────────────────────────────────────────────────────

ENGAGEMENT_LATENCY_MS: str = "engagement_latency_ms"
LLM_RESPONSE_LATENCY_MS: str = "llm_response_latency_ms"
OBJECT_DETECT_LATENCY_MS: str = "object_detect_latency_ms"
END_TO_END_LATENCY_MS: str = "end_to_end_latency_ms"
FACE_TRACK_LATENCY_MS: str = "face_track_latency_ms"

GAZE_STATE_CHANGES: str = "gaze_state_changes"
ATTENTION_SEEKS: str = "attention_seeks"
SUCCESSFUL_REENGAGEMENTS: str = "successful_reengagements"
MEMORY_QUERIES: str = "memory_queries"
SUPPRESSION_EVENTS: str = "suppression_events"


# ── Collector ─────────────────────────────────────────────────────────────────

class MetricsCollector:
    """Thread-safe, in-process time-series metrics store.

    Parameters
    ----------
    maxlen:
        Maximum number of samples retained per latency metric (oldest are
        silently discarded as new ones arrive).  Default 1000.
    """

    def __init__(self, maxlen: int = 1000) -> None:
        self._maxlen = maxlen
        self._lock = threading.Lock()

        # metric_name → deque of float (milliseconds)
        self._latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._maxlen)
        )
        # metric_name → int
        self._counters: dict[str, int] = defaultdict(int)
        # metric_name → deque of dict payloads
        self._events: dict[str, deque[dict]] = defaultdict(
            lambda: deque(maxlen=self._maxlen)
        )

    # ── Recording API ─────────────────────────────────────────────────────────

    def record_latency(self, metric: str, value_ms: float) -> None:
        """Append *value_ms* to the latency sample buffer for *metric*."""
        with self._lock:
            self._latencies[metric].append(value_ms)

    def increment(self, metric: str, by: int = 1) -> None:
        """Increment the counter *metric* by *by* (default 1)."""
        with self._lock:
            self._counters[metric] += by

    def record_event(self, metric: str, payload: dict) -> None:
        """Store an arbitrary *payload* dict under *metric* for event logging."""
        with self._lock:
            self._events[metric].append(
                {"ts": time.time(), **payload}
            )

    @contextmanager
    def timed(self, metric: str) -> Generator[None, None, None]:
        """Context manager that records wall-clock elapsed time in milliseconds.

        Example
        -------
            with metrics.timed(FACE_TRACK_LATENCY_MS):
                result = do_expensive_work()
        """
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.record_latency(metric, elapsed_ms)

    # ── Summary ───────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        """Return a snapshot of all metrics as a serialisable dict.

        Structure::

            {
              "latencies": {
                "engagement_latency_ms": {
                  "mean": 12.3, "p50": 11.0, "p95": 18.5, "p99": 24.1, "count": 450
                },
                ...
              },
              "counters": {
                "gaze_state_changes": 27,
                ...
              },
              "events": {
                "some_event_metric": [{"ts": 1714237610.0, ...}, ...]
              }
            }
        """
        with self._lock:
            # Deep-copy the live structures so the caller sees a consistent snapshot
            lat_snapshot = {k: list(v) for k, v in self._latencies.items()}
            ctr_snapshot = dict(self._counters)
            evt_snapshot = {k: list(v) for k, v in self._events.items()}

        latency_summary: dict[str, dict] = {}
        for name, samples in lat_snapshot.items():
            if not samples:
                latency_summary[name] = {
                    "mean": None, "p50": None, "p95": None, "p99": None, "count": 0
                }
                continue

            count = len(samples)
            mean = statistics.mean(samples)

            if count >= 2:
                # quantiles(data, n=100) returns 99 cut points
                qs = statistics.quantiles(samples, n=100)
                p50 = qs[49]   # 50th percentile (index 49 in 0-based list)
                p95 = qs[94]
                p99 = qs[98]
            else:
                # Single sample — all percentiles equal the value
                single = samples[0]
                p50 = p95 = p99 = single

            latency_summary[name] = {
                "mean": round(mean, 3),
                "p50": round(p50, 3),
                "p95": round(p95, 3),
                "p99": round(p99, 3),
                "count": count,
            }

        return {
            "latencies": latency_summary,
            "counters": ctr_snapshot,
            "events": evt_snapshot,
        }

    def reset(self) -> None:
        """Clear all recorded metrics (useful between test runs)."""
        with self._lock:
            self._latencies.clear()
            self._counters.clear()
            self._events.clear()

    # ── Convenience read helpers ──────────────────────────────────────────────

    def get_counter(self, metric: str) -> int:
        """Return the current value of counter *metric* (0 if not yet recorded)."""
        with self._lock:
            return self._counters.get(metric, 0)

    def get_recent_latencies(self, metric: str, n: int = 20) -> list[float]:
        """Return the last *n* latency samples for *metric*, newest last."""
        with self._lock:
            samples = list(self._latencies.get(metric, []))
        return samples[-n:]


# ── Module-level singleton ────────────────────────────────────────────────────

_collector: MetricsCollector | None = None
_singleton_lock = threading.Lock()


def get_metrics() -> MetricsCollector:
    """Return (or create) the process-wide ``MetricsCollector`` singleton.

    Thread-safe.  Call ``get_metrics().reset()`` in tests to flush state
    between runs without re-creating the singleton.
    """
    global _collector
    if _collector is None:
        with _singleton_lock:
            if _collector is None:   # double-checked locking
                _collector = MetricsCollector()
    return _collector
