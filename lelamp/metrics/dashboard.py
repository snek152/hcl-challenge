"""
lelamp/metrics/dashboard.py
─────────────────────────────
LiveDashboard — an optional full-screen Rich Live terminal dashboard that
updates every 500 ms while the lamp is running.

Layout
------

  ┌─────────────────────────────────────────────────────────────┐
  │  ██  LeLamp            Current State: ENGAGED               │  ← header
  ├──────────────────────────┬──────────────────────────────────┤
  │  Latency Metrics         │  Event Counters                  │  ← middle
  │  (table)                 │  (table)                         │
  ├──────────────────────────┴──────────────────────────────────┤
  │  Recent Events (last 5)                                     │  ← footer
  └─────────────────────────────────────────────────────────────┘

State colours
─────────────
  IDLE             → dim white
  GREETING         → green
  ENGAGED          → bright cyan
  SCANNING         → yellow
  CONVERSING       → bright magenta
  SEEKING_ATTENTION→ orange / bold yellow
  SUPPRESSED       → red
  HOMING           → blue
  SHUTDOWN         → dim red
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from datetime import datetime

import rich.layout
import rich.live
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from lelamp.core.state_machine import LampState, LampStateMachine
from lelamp.metrics.collector import MetricsCollector

logger = logging.getLogger(__name__)

# ── State → display style mapping ────────────────────────────────────────────

_STATE_STYLES: dict[LampState, tuple[str, str]] = {
    LampState.IDLE:              ("dim white",         "IDLE"),
    LampState.ENGAGED:           ("bold bright_cyan",  "ENGAGED"),
    LampState.SCANNING:          ("bold yellow",       "SCANNING"),
    LampState.CONVERSING:        ("bold bright_magenta", "CONVERSING"),
    LampState.ATTENTION_SEEKING: ("bold dark_orange",  "SEEKING ATTENTION"),
    LampState.SUPPRESSED:        ("bold red",          "SUPPRESSED"),
    LampState.CALIBRATING:       ("blue",              "CALIBRATING"),
    LampState.SHUTDOWN:          ("dim red",           "SHUTDOWN"),
}

_LELAMP_LOGO = "[bold cyan]Le[/bold cyan][bold white]Lamp[/bold white] [dim]v0.1[/dim]"

_REFRESH_INTERVAL: float = 0.5    # seconds between dashboard redraws
_MAX_RECENT_EVENTS: int = 5


class LiveDashboard:
    """Full-screen Rich Live terminal dashboard.

    Parameters
    ----------
    collector:
        ``MetricsCollector`` to read latency and counter data from.
    state_machine:
        ``LampStateMachine`` whose current state is displayed prominently.
    console:
        Rich ``Console`` (defaults to a new stdout console).  Disable Rich's
        built-in highlight so metric numbers aren't auto-coloured.
    """

    def __init__(
        self,
        collector: MetricsCollector,
        state_machine: LampStateMachine,
        console: Console | None = None,
    ) -> None:
        self._collector = collector
        self._sm = state_machine
        self._console = console or Console(highlight=False)

        self._running: bool = False
        self._task: asyncio.Task | None = None
        self._live: rich.live.Live | None = None

        # Rolling log of recent events for the footer panel
        self._recent_events: deque[str] = deque(maxlen=_MAX_RECENT_EVENTS)

    # ── Public API ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the live dashboard in the background.

        Creates an ``asyncio.Task`` that updates the display every
        ``_REFRESH_INTERVAL`` seconds.  The dashboard captures the terminal
        until ``stop()`` is called.
        """
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._run(), name="live-dashboard")
        logger.info("LiveDashboard: started")

    async def stop(self) -> None:
        """Gracefully stop the live dashboard and restore the terminal."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("LiveDashboard: stopped")

    def push_event(self, description: str) -> None:
        """Add an event string to the recent-events footer (thread-safe).

        Parameters
        ----------
        description:
            Human-readable one-liner, e.g. ``"USER_ENGAGED score=0.82"``.
        """
        ts = datetime.now().strftime("%H:%M:%S")
        self._recent_events.append(f"[dim]{ts}[/dim]  {description}")

    # ── Layout builders ───────────────────────────────────────────────────────

    def _build_layout(self) -> rich.layout.Layout:
        """Construct the full-screen layout with header, middle, and footer."""
        layout = rich.layout.Layout(name="root")
        layout.split_column(
            rich.layout.Layout(name="header", size=5),
            rich.layout.Layout(name="middle", ratio=1),
            rich.layout.Layout(name="footer", size=7),
        )
        layout["middle"].split_row(
            rich.layout.Layout(name="latency", ratio=3),
            rich.layout.Layout(name="counters", ratio=2),
        )
        return layout

    def _render_header(self) -> Panel:
        """Big coloured panel showing the logo and current lamp state."""
        state = self._sm.current_state
        style, label = _STATE_STYLES.get(state, ("white", state.name))
        elapsed = self._sm.time_in_state

        state_text = Text()
        state_text.append("  Current State: ")
        state_text.append(label, style=style)
        state_text.append(f"   ({elapsed:.1f} s in state)", style="dim")

        content = Text()
        content.append(_LELAMP_LOGO + "\n", end="")
        content.append_text(state_text)

        return Panel(
            content,
            title="[bold]LeLamp Dashboard[/bold]",
            border_style=style,
            expand=True,
        )

    def _render_latency_table(self) -> Table:
        """Latency metrics table: Metric | Mean | P50 | P95 | P99 | Count."""
        summary = self._collector.get_summary()
        latencies: dict = summary.get("latencies", {})

        table = Table(
            title="[bold cyan]Latency Metrics[/bold cyan]",
            title_justify="left",
            border_style="bright_blue",
            header_style="bold white",
            show_lines=False,
            expand=True,
        )
        table.add_column("Metric",   style="cyan",    min_width=24)
        table.add_column("Mean",     justify="right", min_width=8)
        table.add_column("P50",      justify="right", min_width=8)
        table.add_column("P95",      justify="right", min_width=8)
        table.add_column("P99",      justify="right", min_width=8)
        table.add_column("N",        justify="right", min_width=6)

        if not latencies:
            table.add_row("[dim]no samples yet[/dim]", "", "", "", "", "")
            return table

        from lelamp.metrics.reporters import LATENCY_THRESHOLDS_MS, _DEFAULT_THRESHOLD_MS

        for name, stats in sorted(latencies.items()):
            threshold = LATENCY_THRESHOLDS_MS.get(name, _DEFAULT_THRESHOLD_MS)
            p95: float | None = stats.get("p95")
            warn = p95 is not None and p95 > threshold

            def _fmt(val: float | None, highlight: bool = False) -> Text:
                if val is None:
                    return Text("—", style="dim")
                t = Text(f"{val:.1f}")
                if highlight:
                    t.stylize("bold red")
                return t

            table.add_row(
                name,
                _fmt(stats.get("mean")),
                _fmt(stats.get("p50")),
                _fmt(p95, highlight=warn),
                _fmt(stats.get("p99"), highlight=warn),
                Text(str(stats.get("count", 0))),
            )

        return table

    def _render_counters_table(self) -> Table:
        """Event counter table: Metric | Total."""
        summary = self._collector.get_summary()
        counters: dict = summary.get("counters", {})

        table = Table(
            title="[bold yellow]Event Counters[/bold yellow]",
            title_justify="left",
            border_style="yellow",
            header_style="bold white",
            show_lines=False,
            expand=True,
        )
        table.add_column("Metric", style="yellow", min_width=26)
        table.add_column("Total",  justify="right", min_width=8)

        if not counters:
            table.add_row("[dim]no counters yet[/dim]", "")
            return table

        for name, total in sorted(counters.items()):
            table.add_row(name, str(total))

        return table

    def _render_footer(self) -> Panel:
        """Panel showing the most recent events."""
        lines = list(self._recent_events)
        if not lines:
            content: Text | str = Text("No events yet.", style="dim")
        else:
            content = Text("\n".join(reversed(lines)))  # newest first

        return Panel(
            content,
            title="[bold]Recent Events[/bold]",
            border_style="dim",
            expand=True,
        )

    # ── Background task ───────────────────────────────────────────────────────

    async def _run(self) -> None:
        """Main loop: create a ``rich.live.Live`` context and refresh it."""
        layout = self._build_layout()

        try:
            with rich.live.Live(
                layout,
                console=self._console,
                refresh_per_second=int(1.0 / _REFRESH_INTERVAL),
                screen=True,
            ) as live:
                self._live = live
                while self._running:
                    self._refresh(layout)
                    await asyncio.sleep(_REFRESH_INTERVAL)
        except asyncio.CancelledError:
            pass
        finally:
            self._live = None

    def _refresh(self, layout: rich.layout.Layout) -> None:
        """Rebuild all renderable cells in-place."""
        layout["header"].update(self._render_header())
        layout["latency"].update(self._render_latency_table())
        layout["counters"].update(self._render_counters_table())
        layout["footer"].update(self._render_footer())
