"""
lelamp/hardware/mock/mock_servo.py
──────────────────────────────────
Rich terminal mock for the servo controller.

Simulates all six DOFs with smooth interpolation and renders a visually
impressive coloured table to the terminal after every move — no real hardware
required.
"""

from __future__ import annotations

import asyncio
import math
from typing import ClassVar

from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from lelamp.hardware.base import AbstractServoController, ServoPosition

# ── Constants ─────────────────────────────────────────────────────────────────

_MOVE_STEPS = 10          # interpolation steps per move
_BAR_WIDTH = 20           # character width of each gauge bar

# (label, min_val, max_val, unit)
_DOF_META: ClassVar[list[tuple[str, float, float, str]]] = [
    ("Pan",    -90.0,  90.0, "°"),
    ("Tilt",   -45.0,  45.0, "°"),
    ("Extend",   0.0,   1.0, ""),
    ("Lift",   -30.0,  30.0, "°"),
    ("Roll",   -45.0,  45.0, "°"),
    ("Twist",  -90.0,  90.0, "°"),
]

# Gradient palette: cool → warm as position goes from min → max
_GRADIENT: list[str] = [
    "#4fc3f7",  # cyan-blue
    "#29b6f6",
    "#26c6da",
    "#66bb6a",  # green midpoint
    "#ffca28",
    "#ffa726",
    "#ef5350",  # red-hot
]


def _bar(value: float, lo: float, hi: float, width: int = _BAR_WIDTH) -> Text:
    """Render a Unicode block-character gauge bar for *value* ∈ [lo, hi]."""
    span = hi - lo if hi != lo else 1.0
    ratio = max(0.0, min(1.0, (value - lo) / span))
    filled = round(ratio * width)
    empty = width - filled

    # Pick gradient colour based on ratio
    colour_idx = min(len(_GRADIENT) - 1, round(ratio * (len(_GRADIENT) - 1)))
    colour = _GRADIENT[colour_idx]

    bar = Text()
    bar.append("█" * filled, style=colour)
    bar.append("░" * empty, style="grey30")
    return bar


def _make_table(pos: ServoPosition) -> Table:
    """Build a Rich Table showing all 6 DOF gauges."""
    table = Table(
        title="[bold cyan]LeLamp Servo State[/bold cyan]",
        title_justify="center",
        border_style="bright_blue",
        header_style="bold magenta",
        show_lines=True,
        expand=False,
        min_width=70,
    )
    table.add_column("DOF", style="bold white", width=8)
    table.add_column("Value", justify="right", width=10)
    table.add_column("Gauge", width=_BAR_WIDTH + 2)
    table.add_column("Channel", justify="center", width=9)

    values = [pos.pan, pos.tilt, pos.extend, pos.lift, pos.roll, pos.twist]
    for ch, ((label, lo, hi, unit), val) in enumerate(zip(_DOF_META, values)):
        fmt_val = f"{val:+.1f}{unit}" if unit else f"{val:.2f}"
        table.add_row(
            label,
            fmt_val,
            _bar(val, lo, hi),
            f"[dim]ch {ch}[/dim]",
        )

    return table


# ── Controller ────────────────────────────────────────────────────────────────


class MockServoController(AbstractServoController):
    """Terminal-visual mock of the 6-DOF servo controller."""

    def __init__(self, console: Console | None = None) -> None:
        self._position = ServoPosition()
        self._console = console or Console()

    # ── AbstractServoController ───────────────────────────────────────────────

    async def move_to(self, target: ServoPosition, duration_ms: int) -> None:
        """Interpolate from current position to *target* over *duration_ms* ms
        and render the final pose in the terminal.
        """
        target = target.clamped()
        start = self._position
        step_delay = max(0.0, duration_ms / 1000.0 / _MOVE_STEPS)

        for step in range(1, _MOVE_STEPS + 1):
            t = step / _MOVE_STEPS
            # Ease-in-out via smoothstep
            t_smooth = t * t * (3.0 - 2.0 * t)
            self._position = start.lerp(target, t_smooth)
            await asyncio.sleep(step_delay)

        self._position = target
        self._render()

    def get_position(self) -> ServoPosition:
        return self._position

    async def home(self) -> None:
        """Return all DOFs to zero and announce it."""
        await self.move_to(ServoPosition(), duration_ms=800)
        self._console.print(
            Panel(
                "[bold green]Homed[/bold green] — all DOFs at zero",
                title="[bold yellow]🏠 HOME[/bold yellow]",
                border_style="green",
                expand=False,
            )
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _render(self) -> None:
        self._console.print(_make_table(self._position))
