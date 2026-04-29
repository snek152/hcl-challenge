#!/usr/bin/env python3
"""
scripts/calibrate_servos.py
────────────────────────────
Interactive servo calibration utility for LeLamp.

Run this script on the real Raspberry Pi to trim individual servo angles,
sweep the full range of each DOF, and save calibration offsets to a JSON
file that the servo controller loads at start-up.

Usage
-----
    python scripts/calibrate_servos.py

Requirements
------------
HARDWARE_MODE=real (warns but continues in mock mode for dry-run testing).
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from lelamp.hardware import create_hardware
from lelamp.hardware.base import ServoPosition
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, FloatPrompt, Prompt
from rich.rule import Rule
from rich.table import Table
from rich import box

console = Console()

# ── DOF metadata ──────────────────────────────────────────────────────────────

@dataclass
class DOFMeta:
    name: str
    field: str          # attribute name on ServoPosition
    min_val: float
    max_val: float
    unit: str
    description: str
    safety_note: str


DOF_LIST: list[DOFMeta] = [
    DOFMeta(
        name="Pan",
        field="pan",
        min_val=-90.0,
        max_val=90.0,
        unit="°",
        description="Horizontal rotation (left/right)",
        safety_note="Keep clear of cables on full pan — check at ±45° before ±90°",
    ),
    DOFMeta(
        name="Tilt",
        field="tilt",
        min_val=-45.0,
        max_val=45.0,
        unit="°",
        description="Vertical head tilt (up/down)",
        safety_note="Positive = tilt up; lamp shade must clear desk surface",
    ),
    DOFMeta(
        name="Extend",
        field="extend",
        min_val=0.0,
        max_val=1.0,
        unit="",
        description="Arm extension (0.0 = retracted, 1.0 = fully extended)",
        safety_note="Test at 0.5 before going to 1.0 — ensure no cable tension",
    ),
    DOFMeta(
        name="Lift",
        field="lift",
        min_val=-30.0,
        max_val=30.0,
        unit="°",
        description="Vertical arm lift",
        safety_note="Lift to max slowly; counterbalance spring must be tensioned first",
    ),
    DOFMeta(
        name="Roll",
        field="roll",
        min_val=-45.0,
        max_val=45.0,
        unit="°",
        description="Roll around arm axis",
        safety_note="Watch for LED wiring twist; limit to ±30° until wired professionally",
    ),
    DOFMeta(
        name="Twist",
        field="twist",
        min_val=-90.0,
        max_val=90.0,
        unit="°",
        description="Base twist rotation",
        safety_note="Ensure base plate is fastened before twisting beyond ±45°",
    ),
]

_DOF_BY_NAME = {d.name.lower(): d for d in DOF_LIST}

# ── Calibration data ──────────────────────────────────────────────────────────

CalibrationOffsets = dict  # {dof_name_lower: float offset}


def _default_offsets() -> CalibrationOffsets:
    return {d.field: 0.0 for d in DOF_LIST}


def _load_offsets(path: Path) -> CalibrationOffsets:
    if path.exists():
        try:
            data = json.loads(path.read_text())
            offsets = _default_offsets()
            for key in offsets:
                if key in data:
                    offsets[key] = float(data[key])
            return offsets
        except Exception as exc:
            console.print(f"[yellow]Could not load existing calibration: {exc}[/yellow]")
    return _default_offsets()


def _save_offsets(offsets: CalibrationOffsets, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(offsets, indent=2))


# ── Position display ──────────────────────────────────────────────────────────


def _position_table(servo, offsets: CalibrationOffsets, title: str = "Current Position") -> Table:
    pos = servo.get_position()
    table = Table(
        title=f"[bold]{title}[/bold]",
        box=box.ROUNDED,
        header_style="bold white on dark_blue",
        border_style="bright_cyan",
        show_lines=False,
    )
    table.add_column("DOF", min_width=8, style="bold")
    table.add_column("Value", min_width=10, justify="right")
    table.add_column("Offset", min_width=10, justify="right")
    table.add_column("Effective", min_width=12, justify="right")
    table.add_column("Range", min_width=16, style="dim", justify="center")
    table.add_column("Description", style="dim")

    for dof in DOF_LIST:
        raw_val = getattr(pos, dof.field)
        offset = offsets.get(dof.field, 0.0)
        effective = raw_val + offset
        span = dof.max_val - dof.min_val
        bar_w = 14
        ratio = max(0.0, min(1.0, (raw_val - dof.min_val) / (span if span else 1.0)))
        filled = round(ratio * bar_w)
        bar = f"[bright_cyan]{'█' * filled}[/bright_cyan][dim]{'░' * (bar_w - filled)}[/dim]"

        table.add_row(
            dof.name,
            f"{raw_val:+.1f}{dof.unit}",
            f"[yellow]{offset:+.1f}{dof.unit}[/yellow]",
            f"[bold]{effective:+.1f}{dof.unit}[/bold]",
            bar,
            dof.description,
        )
    return table


# ── Menu actions ──────────────────────────────────────────────────────────────


async def action_test_individual(servo, offsets: CalibrationOffsets) -> None:
    """Prompt for a DOF and angle, then move to it."""
    console.print("\n[bold]Available DOFs:[/bold]")
    for i, dof in enumerate(DOF_LIST, 1):
        console.print(
            f"  [cyan]{i}.[/cyan] {dof.name:8s} "
            f"[dim](range: {dof.min_val:+.0f} to {dof.max_val:+.0f}{dof.unit})[/dim]"
        )

    idx = IntPrompt.ask(
        "\nSelect DOF (1–6)",
        choices=[str(i) for i in range(1, 7)],
        console=console,
    )
    dof = DOF_LIST[idx - 1]

    console.print(
        Panel(
            f"[yellow]Safety:[/yellow] {dof.safety_note}",
            border_style="yellow",
            padding=(0, 2),
        )
    )

    angle = FloatPrompt.ask(
        f"Enter target angle/value [{dof.min_val:+.0f} to {dof.max_val:+.0f}{dof.unit}]",
        console=console,
    )
    angle = max(dof.min_val, min(dof.max_val, float(angle)))

    speed_ms = IntPrompt.ask(
        "Movement duration (ms)",
        default=800,
        console=console,
    )

    # Build target position from current + override selected DOF
    current = servo.get_position()
    target_kwargs = {d.field: getattr(current, d.field) for d in DOF_LIST}
    target_kwargs[dof.field] = angle
    target = ServoPosition(**target_kwargs)

    console.print(f"\n  Moving [bold]{dof.name}[/bold] to [bold]{angle:+.1f}{dof.unit}[/bold]…")
    await servo.move_to(target, duration_ms=speed_ms)
    console.print(f"  [green]✓[/green] Move complete")
    console.print()
    console.print(_position_table(servo, offsets, "Position after move"))


async def action_home(servo, offsets: CalibrationOffsets) -> None:
    """Move all DOFs to the home position."""
    console.print("\n[bold]Moving to home position (all zeros)…[/bold]")
    await servo.home()
    console.print("[green]✓[/green] Home position reached")
    console.print()
    console.print(_position_table(servo, offsets, "Home Position"))


async def action_full_sweep(servo, offsets: CalibrationOffsets) -> None:
    """Sweep each DOF through its full range one at a time."""
    console.print("\n[bold]Full range sweep — each DOF in turn.[/bold]")
    console.print("[dim]Press Ctrl-C at any time to abort the sweep.[/dim]\n")

    for dof in DOF_LIST:
        console.print(
            Panel(
                f"[bold]{dof.name}[/bold]  {dof.description}\n"
                f"[yellow]Safety:[/yellow] {dof.safety_note}",
                border_style="bright_cyan",
                padding=(0, 2),
            )
        )

        if not Confirm.ask(f"  Sweep {dof.name}?", default=True, console=console):
            console.print(f"  [dim]Skipping {dof.name}[/dim]")
            continue

        speed_ms = IntPrompt.ask(
            "  Movement speed per step (ms)",
            default=1200,
            console=console,
        )

        current = servo.get_position()
        base_kwargs = {d.field: getattr(current, d.field) for d in DOF_LIST}

        waypoints = [
            (0.0, "center"),
            (dof.min_val, "minimum"),
            (0.0, "center"),
            (dof.max_val, "maximum"),
            (0.0, "center"),
        ]

        for angle, label in waypoints:
            kw = dict(base_kwargs)
            kw[dof.field] = angle
            target = ServoPosition(**kw)
            console.print(f"    → {label}: [bold]{angle:+.1f}{dof.unit}[/bold]")
            await servo.move_to(target, duration_ms=speed_ms)

        console.print(f"  [green]✓[/green] {dof.name} sweep complete\n")
        console.print(_position_table(servo, offsets))

    console.print("[bold green]✓ Full sweep finished.[/bold green]")


async def action_set_offset(offsets: CalibrationOffsets) -> None:
    """Let the user adjust the calibration offset for a DOF."""
    console.print("\n[bold]Calibration offsets[/bold]  "
                  "[dim](added to commanded angle to compensate for mechanical trim)[/dim]\n")

    for i, dof in enumerate(DOF_LIST, 1):
        current_offset = offsets.get(dof.field, 0.0)
        console.print(
            f"  [cyan]{i}.[/cyan] {dof.name:8s}  current offset: "
            f"[yellow]{current_offset:+.1f}{dof.unit}[/yellow]"
        )

    idx = IntPrompt.ask(
        "\nSelect DOF to adjust (1–6)",
        choices=[str(i) for i in range(1, 7)],
        console=console,
    )
    dof = DOF_LIST[idx - 1]

    current_val = offsets.get(dof.field, 0.0)
    new_offset = FloatPrompt.ask(
        f"New offset for {dof.name} (current: {current_val:+.1f}{dof.unit})",
        default=current_val,
        console=console,
    )
    offsets[dof.field] = float(new_offset)
    console.print(
        f"  [green]✓[/green] {dof.name} offset set to [yellow]{new_offset:+.1f}{dof.unit}[/yellow]"
    )


def action_view_offsets(offsets: CalibrationOffsets) -> None:
    """Display the current calibration offsets."""
    table = Table(
        title="[bold]Current Calibration Offsets[/bold]",
        box=box.ROUNDED,
        header_style="bold white on dark_green",
        border_style="bright_green",
    )
    table.add_column("DOF", style="bold", min_width=8)
    table.add_column("Offset", justify="right", min_width=12)
    table.add_column("Note", style="dim", min_width=30)

    for dof in DOF_LIST:
        offset = offsets.get(dof.field, 0.0)
        style = "green" if offset == 0.0 else "yellow"
        table.add_row(
            dof.name,
            f"[{style}]{offset:+.2f}{dof.unit}[/{style}]",
            "factory default (no trim needed)" if offset == 0.0 else "trimmed",
        )
    console.print()
    console.print(table)


def action_save_offsets(offsets: CalibrationOffsets, cal_path: Path) -> None:
    """Persist calibration offsets to JSON."""
    _save_offsets(offsets, cal_path)
    console.print(
        Panel(
            f"[bold green]Calibration saved to:[/bold green]\n"
            f"  [cyan]{cal_path}[/cyan]\n\n"
            f"[dim]LeLamp will load this file automatically on next startup.[/dim]",
            border_style="green",
            padding=(1, 2),
        )
    )


# ── Main loop ─────────────────────────────────────────────────────────────────


MENU_OPTIONS = [
    ("1", "Test individual servo  (enter angle, servo moves)"),
    ("2", "Move to home position"),
    ("3", "Full range sweep  (each DOF, min → center → max → center)"),
    ("4", "Set calibration offset for a DOF"),
    ("5", "View current offsets"),
    ("6", "Save offsets to config/servo_calibration.json"),
    ("q", "Quit"),
]


def _print_menu() -> None:
    console.print()
    console.print(Rule("[bold cyan]Calibration Menu[/bold cyan]", style="cyan"))
    for key, description in MENU_OPTIONS:
        style = "bold bright_cyan" if key.isdigit() else "bold red"
        console.print(f"  [{style}]{key}[/{style}]  {description}")
    console.print()


async def run_calibration(hardware_mode: str, cal_path: Path) -> None:
    servo, led, audio = create_hardware(hardware_mode)
    offsets = _load_offsets(cal_path)

    if cal_path.exists():
        console.print(f"[green]✓[/green] Loaded existing calibration from [cyan]{cal_path}[/cyan]")
    else:
        console.print("[dim]No existing calibration file — starting with zero offsets.[/dim]")

    console.print()
    console.print(_position_table(servo, offsets, "Initial Position"))

    while True:
        _print_menu()
        try:
            choice = Prompt.ask(
                "Select option",
                choices=[k for k, _ in MENU_OPTIONS],
                console=console,
            )
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "q":
            if Confirm.ask("Save offsets before quitting?", default=True, console=console):
                action_save_offsets(offsets, cal_path)
            break
        elif choice == "1":
            await action_test_individual(servo, offsets)
        elif choice == "2":
            await action_home(servo, offsets)
        elif choice == "3":
            try:
                await action_full_sweep(servo, offsets)
            except KeyboardInterrupt:
                console.print("\n[yellow]Sweep aborted — returning to home…[/yellow]")
                await servo.home()
        elif choice == "4":
            await action_set_offset(offsets)
        elif choice == "5":
            action_view_offsets(offsets)
        elif choice == "6":
            action_save_offsets(offsets, cal_path)


def main() -> None:
    try:
        settings = get_settings()
    except EnvironmentError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        sys.exit(1)

    hardware_mode = settings.HARDWARE_MODE
    cal_path = _ROOT / "config" / "servo_calibration.json"

    # ── Banner ────────────────────────────────────────────────────────────────
    console.print()
    console.print(
        Panel(
            "[bold white]LeLamp Servo Calibration Utility[/bold white]\n"
            "[dim]Interactive calibration for all 6 DOF servos[/dim]",
            border_style="bright_cyan",
            padding=(1, 6),
        )
    )

    if hardware_mode != "real":
        console.print(
            Panel(
                "[bold yellow]WARNING — Running in MOCK mode.[/bold yellow]\n\n"
                "Set [bold]HARDWARE_MODE=real[/bold] in your .env file to use real Pi hardware.\n"
                "Continuing in mock mode for dry-run / visual validation.",
                border_style="yellow",
                padding=(1, 2),
            )
        )
    else:
        console.print(
            Panel(
                "[bold red]REAL HARDWARE MODE — Physical servos will move.[/bold red]\n\n"
                "  • Ensure the lamp has clear space in all directions (>30 cm).\n"
                "  • Start from the home position (all zeros) before sweeping.\n"
                "  • Do NOT exceed mechanical limits — permanent damage may result.\n"
                "  • Keep fingers clear of moving joints during any movement.",
                title="[bold red]Safety Warning[/bold red]",
                border_style="red",
                padding=(1, 2),
            )
        )
        if not Confirm.ask(
            "\nI have read the safety warnings and am ready to proceed",
            default=False,
            console=console,
        ):
            console.print("[yellow]Calibration aborted.[/yellow]")
            sys.exit(0)

    console.print(f"  [dim]Hardware mode:[/dim] [bold]{'MOCK' if hardware_mode != 'real' else 'REAL'}[/bold]")
    console.print(f"  [dim]Calibration file:[/dim] [cyan]{cal_path}[/cyan]")

    asyncio.run(run_calibration(hardware_mode, cal_path))
    console.print("\n[bold cyan]Calibration session ended.[/bold cyan]")


if __name__ == "__main__":
    main()
