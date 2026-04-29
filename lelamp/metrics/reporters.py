"""
lelamp/metrics/reporters.py
─────────────────────────────
MetricsReporter — periodically flushes metrics to a JSONL file and prints a
formatted summary table to the console using Rich.

Design
------
- ``start()`` launches a background ``asyncio`` loop that calls ``flush()``
  every ``flush_interval_s`` seconds.
- ``flush()`` is synchronous and safe to call manually at any time (e.g. on
  clean shutdown).
- Each flush appends a single JSON line to ``output_file`` containing the full
  summary dict plus an ISO timestamp.
- The Rich table highlights latency cells that exceed configured thresholds
  (defined in ``LATENCY_THRESHOLDS_MS``) in bold red.

JSONL record format::

    {"ts": "2024-04-27T12:00:00.000Z", "session_id": "…", "latencies": {…}, "counters": {…}}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.text import Text

from lelamp.metrics.collector import MetricsCollector

logger = logging.getLogger(__name__)

# ── Per-metric warning thresholds (ms) ───────────────────────────────────────
# P95 above these values is highlighted red in the console table.

LATENCY_THRESHOLDS_MS: dict[str, float] = {
    "engagement_latency_ms": 50.0,
    "llm_response_latency_ms": 2000.0,
    "object_detect_latency_ms": 150.0,
    "end_to_end_latency_ms": 2500.0,
    "face_track_latency_ms": 30.0,
}

_DEFAULT_THRESHOLD_MS: float = 500.0   # fallback for unlisted metrics


class MetricsReporter:
    """Periodically flushes metrics to a JSONL file and the console.

    Parameters
    ----------
    collector:
        The ``MetricsCollector`` instance to read from.
    output_file:
        Path to the JSONL file.  Appended to, not overwritten.
    flush_interval_s:
        Seconds between automatic flushes in the background loop.
    session_id:
        Optional session identifier stamped on every JSONL record.
    console:
        Rich ``Console`` for table output (defaults to stdout).
    """

    def __init__(
        self,
        collector: MetricsCollector,
        output_file: str = "metrics.jsonl",
        flush_interval_s: float = 30.0,
        session_id: str = "",
        console: Console | None = None,
    ) -> None:
        self._collector = collector
        self._output_file = output_file
        self._flush_interval_s = flush_interval_s
        self._session_id = session_id
        self._console = console or Console(highlight=False)
        self._running: bool = False
        self._task: asyncio.Task | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the background flush loop.

        Safe to call multiple times — subsequent calls are no-ops.
        """
        if self._running:
            logger.debug("MetricsReporter: already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._loop(), name="metrics-reporter")
        logger.info(
            "MetricsReporter: started (interval=%.1f s, file=%s)",
            self._flush_interval_s,
            self._output_file,
        )

    async def stop(self) -> None:
        """Stop the background loop and perform a final flush."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.flush()
        logger.info("MetricsReporter: stopped")

    # ── Core flush ────────────────────────────────────────────────────────────

    def flush(self) -> None:
        """Collect a summary snapshot, write it to the JSONL file, and print
        a formatted table to the console.

        This method is synchronous and thread-safe.
        """
        summary = self._collector.get_summary()
        ts_iso = datetime.now(timezone.utc).isoformat()

        record: dict[str, Any] = {
            "ts": ts_iso,
            "session_id": self._session_id,
            **summary,
        }

        self._append_jsonl(record)
        self._print_summary_table(summary)

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _loop(self) -> None:
        """Background loop: sleep then flush, until stopped."""
        try:
            while self._running:
                await asyncio.sleep(self._flush_interval_s)
                if self._running:
                    try:
                        self.flush()
                    except Exception:
                        logger.exception("MetricsReporter: error during flush")
        except asyncio.CancelledError:
            pass

    def _append_jsonl(self, record: dict) -> None:
        """Append one JSON line to the output file.

        Creates parent directories if they don't exist.  IO errors are logged
        as warnings rather than propagated, so metrics never crash the lamp.
        """
        try:
            parent = os.path.dirname(self._output_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self._output_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            logger.warning("MetricsReporter: could not write to %s: %s", self._output_file, exc)

    def _print_summary_table(self, summary: dict) -> None:
        """Render a Rich table of latency and counter metrics to the console.

        Columns: Metric | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Count

        Cells are coloured red when their P95 value exceeds the threshold
        defined in ``LATENCY_THRESHOLDS_MS``.
        """
        ts_str = datetime.now().strftime("%H:%M:%S")

        # ── Latency table ─────────────────────────────────────────────────────
        lat_table = Table(
            title=f"[bold cyan]LeLamp Latency Metrics[/bold cyan]  [dim]{ts_str}[/dim]",
            title_justify="left",
            border_style="bright_blue",
            header_style="bold white",
            show_lines=False,
            expand=False,
        )
        lat_table.add_column("Metric", style="cyan", min_width=28)
        lat_table.add_column("Mean ms",  justify="right", min_width=9)
        lat_table.add_column("P50 ms",   justify="right", min_width=9)
        lat_table.add_column("P95 ms",   justify="right", min_width=9)
        lat_table.add_column("P99 ms",   justify="right", min_width=9)
        lat_table.add_column("Count",    justify="right", min_width=7)

        latencies: dict = summary.get("latencies", {})
        for metric_name, stats in sorted(latencies.items()):
            threshold = LATENCY_THRESHOLDS_MS.get(metric_name, _DEFAULT_THRESHOLD_MS)
            p95_val: float | None = stats.get("p95")
            over_threshold = p95_val is not None and p95_val > threshold

            def _cell(value: float | None, highlight: bool = False) -> Text:
                if value is None:
                    return Text("—", style="dim")
                text = Text(f"{value:.1f}")
                if highlight:
                    text.stylize("bold red")
                return text

            lat_table.add_row(
                metric_name,
                _cell(stats.get("mean")),
                _cell(stats.get("p50")),
                _cell(p95_val, highlight=over_threshold),
                _cell(stats.get("p99"), highlight=over_threshold),
                Text(str(stats.get("count", 0))),
            )

        # ── Counter table ─────────────────────────────────────────────────────
        ctr_table = Table(
            title="[bold yellow]Event Counters[/bold yellow]",
            title_justify="left",
            border_style="yellow",
            header_style="bold white",
            show_lines=False,
            expand=False,
        )
        ctr_table.add_column("Metric", style="yellow", min_width=28)
        ctr_table.add_column("Total", justify="right", min_width=8)

        counters: dict = summary.get("counters", {})
        for metric_name, total in sorted(counters.items()):
            ctr_table.add_row(metric_name, str(total))

        if not counters:
            ctr_table.add_row("[dim]no counters recorded[/dim]", "")

        self._console.print()
        self._console.print(lat_table)
        self._console.print(ctr_table)
        self._console.print()
