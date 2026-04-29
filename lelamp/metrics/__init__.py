"""
lelamp/metrics
──────────────
Metrics layer: latency collection, periodic reporting, and live dashboard.
"""

from lelamp.metrics.collector import (
    MetricsCollector,
    get_metrics,
    ENGAGEMENT_LATENCY_MS,
    LLM_RESPONSE_LATENCY_MS,
    OBJECT_DETECT_LATENCY_MS,
    END_TO_END_LATENCY_MS,
    FACE_TRACK_LATENCY_MS,
    GAZE_STATE_CHANGES,
    ATTENTION_SEEKS,
    SUCCESSFUL_REENGAGEMENTS,
    MEMORY_QUERIES,
    SUPPRESSION_EVENTS,
)
from lelamp.metrics.reporters import MetricsReporter
from lelamp.metrics.dashboard import LiveDashboard

__all__ = [
    "MetricsCollector",
    "get_metrics",
    "MetricsReporter",
    "LiveDashboard",
    # Metric name constants
    "ENGAGEMENT_LATENCY_MS",
    "LLM_RESPONSE_LATENCY_MS",
    "OBJECT_DETECT_LATENCY_MS",
    "END_TO_END_LATENCY_MS",
    "FACE_TRACK_LATENCY_MS",
    "GAZE_STATE_CHANGES",
    "ATTENTION_SEEKS",
    "SUCCESSFUL_REENGAGEMENTS",
    "MEMORY_QUERIES",
    "SUPPRESSION_EVENTS",
]
