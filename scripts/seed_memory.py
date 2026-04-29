#!/usr/bin/env python3
"""
scripts/seed_memory.py
──────────────────────
Pre-populate ChromaDB with demo scene objects so the memory-recall step
of the live demo works reliably — even without a prior camera session.

Usage
-----
    python scripts/seed_memory.py [--session-id SESSION] [--clear]

Options
-------
--session-id SESSION
    Use SESSION as the session identifier for all seeded records.
    Defaults to "demo-seed-<date>" so reruns produce distinct sessions.
--clear
    Delete any previously seeded records for the session before inserting
    new ones.  Useful for cleaning up between demo rehearsals.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from lelamp.memory.embedder import Embedder
from lelamp.memory.memory_store import MemoryStore
from lelamp.memory.schema import MemoryRecord
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text
from rich import box

# ── Rich console ──────────────────────────────────────────────────────────────
console = Console()

# ── Scene objects to seed ─────────────────────────────────────────────────────
# Each entry: (display_name, object_class, natural_description, spatial_context,
#              frame_position, depth_zone, lamp_orientation, confidence)

SEED_OBJECTS: list[tuple] = [
    (
        "coffee mug",
        "cup",
        "a red ceramic coffee mug on the left side of the scene at near distance, sitting on the desk",
        "left side, near distance",
        "left",
        "near",
        "pan=-25°, tilt=5°",
        0.91,
    ),
    (
        "laptop computer",
        "laptop",
        "a laptop computer in the center of the scene at mid distance, screen open",
        "center, mid distance",
        "center",
        "mid",
        "pan=0°, tilt=0°",
        0.96,
    ),
    (
        "water bottle",
        "bottle",
        "a blue water bottle on the right side of the scene at near distance, next to the monitor",
        "right side, near distance",
        "right",
        "near",
        "pan=30°, tilt=5°",
        0.88,
    ),
    (
        "green plant",
        "potted plant",
        "a small green plant on the upper-left of the scene at far distance, on a shelf",
        "upper-left, far distance",
        "upper-left",
        "far",
        "pan=-40°, tilt=-15°",
        0.79,
    ),
    (
        "glasses",
        "glasses",
        "a pair of glasses on the lower-center of the scene at near distance, on the desk",
        "lower-center, near distance",
        "lower-center",
        "near",
        "pan=5°, tilt=10°",
        0.85,
    ),
    (
        "book",
        "book",
        "a book titled 'Design of Everyday Things' on the right side at mid distance, lying flat",
        "right side, mid distance",
        "right",
        "mid",
        "pan=35°, tilt=0°",
        0.82,
    ),
]

# Colour accents for each object label
_LABEL_STYLES: list[str] = [
    "bold red",
    "bold cyan",
    "bold blue",
    "bold green",
    "bold yellow",
    "bold magenta",
]


def _make_record(
    session_id: str,
    display_name: str,
    object_class: str,
    natural_description: str,
    spatial_context: str,
    frame_position: str,
    depth_zone: str,
    lamp_orientation: str,
    confidence: float,
    *,
    offset_seconds: float = 0.0,
) -> MemoryRecord:
    """Construct a MemoryRecord with realistic, consistent metadata."""
    ts = time.time() - offset_seconds
    ts_human = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return MemoryRecord(
        record_id=str(uuid.uuid4()),
        session_id=session_id,
        object_class=object_class,
        display_name=display_name,
        natural_description=natural_description,
        spatial_context=spatial_context,
        frame_position=frame_position,
        depth_zone=depth_zone,
        timestamp=ts,
        timestamp_human=ts_human,
        confidence=confidence,
        lamp_orientation=lamp_orientation,
    )


def _build_summary_table(records: list[MemoryRecord]) -> Table:
    """Render a rich Table summarising all seeded records."""
    table = Table(
        title="[bold green]Seeded Memory Records[/bold green]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold white on dark_blue",
        border_style="bright_blue",
        title_style="bold green",
    )
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Display Name", style="bold", min_width=18)
    table.add_column("Class", style="cyan", min_width=14)
    table.add_column("Spatial Context", style="yellow", min_width=24)
    table.add_column("Depth", style="magenta", min_width=6, justify="center")
    table.add_column("Confidence", justify="right", min_width=10)
    table.add_column("Record ID (short)", style="dim", min_width=12)

    for idx, rec in enumerate(records, start=1):
        confidence_str = f"[{'green' if rec.confidence >= 0.85 else 'yellow'}]{rec.confidence:.0%}[/]"
        short_id = rec.record_id[:8] + "…"
        table.add_row(
            str(idx),
            f"[{_LABEL_STYLES[(idx - 1) % len(_LABEL_STYLES)]}]{rec.display_name}[/]",
            rec.object_class,
            rec.spatial_context,
            rec.depth_zone,
            confidence_str,
            short_id,
        )

    return table


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="seed_memory",
        description="Pre-populate ChromaDB with demo scene objects for LeLamp.",
    )
    today = datetime.now().strftime("%Y%m%d")
    parser.add_argument(
        "--session-id",
        default=f"demo-seed-{today}",
        metavar="SESSION",
        help="Session identifier for seeded records (default: demo-seed-<date>)",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing records for this session before seeding",
    )
    args = parser.parse_args()
    session_id: str = args.session_id

    # ── Header ────────────────────────────────────────────────────────────────
    console.print()
    console.print(
        Panel.fit(
            "[bold white]LeLamp Memory Seeder[/bold white]\n"
            "[dim]Pre-populates ChromaDB with demo scene objects[/dim]",
            border_style="bright_blue",
            padding=(1, 4),
        )
    )
    console.print(f"  [dim]Session:[/dim] [bold cyan]{session_id}[/bold cyan]")
    console.print(f"  [dim]Objects :[/dim] [bold]{len(SEED_OBJECTS)}[/bold]")
    console.print()

    # ── Load settings ─────────────────────────────────────────────────────────
    try:
        settings = get_settings()
    except EnvironmentError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        sys.exit(1)

    # ── Initialise embedder ───────────────────────────────────────────────────
    console.print("[dim]Loading sentence-transformer model…[/dim]")
    with Progress(
        SpinnerColumn(spinner_name="dots"),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as spinner:
        task = spinner.add_task("Loading embedder…", total=None)
        embedder = Embedder(model_name=settings.EMBED_MODEL)
        # Warm up the model by embedding a throwaway string
        _ = embedder.embed("warmup")
        spinner.update(task, description="Embedder ready")

    console.print("[green]✓[/green] Embedder loaded")

    # ── Open MemoryStore ──────────────────────────────────────────────────────
    console.print("[dim]Opening ChromaDB…[/dim]")
    store = MemoryStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.CHROMA_COLLECTION,
        embedder=embedder,
    )
    stats_before = store.get_stats()
    console.print(
        f"[green]✓[/green] ChromaDB opened  "
        f"([dim]{stats_before['total_records']} existing records[/dim])"
    )

    # ── Optional clear ────────────────────────────────────────────────────────
    if args.clear:
        console.print(
            f"\n[bold yellow]--clear[/bold yellow] flag set — "
            f"removing existing records for session [cyan]{session_id}[/cyan]…"
        )
        store.clear_session(session_id)
        console.print("[green]✓[/green] Session cleared\n")

    # ── Seed objects ──────────────────────────────────────────────────────────
    console.print("[bold]Seeding scene objects:[/bold]\n")
    seeded_records: list[MemoryRecord] = []

    with Progress(
        SpinnerColumn(spinner_name="aesthetic"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30, style="bright_blue", complete_style="bright_green"),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding & storing…", total=len(SEED_OBJECTS))

        for i, obj_tuple in enumerate(SEED_OBJECTS):
            (
                display_name,
                object_class,
                natural_description,
                spatial_context,
                frame_position,
                depth_zone,
                lamp_orientation,
                confidence,
            ) = obj_tuple

            progress.update(task, description=f"Seeding: [bold]{display_name}[/bold]")

            record = _make_record(
                session_id=session_id,
                display_name=display_name,
                object_class=object_class,
                natural_description=natural_description,
                spatial_context=spatial_context,
                frame_position=frame_position,
                depth_zone=depth_zone,
                lamp_orientation=lamp_orientation,
                confidence=confidence,
                # Spread observations ~10 seconds apart to simulate a real scan
                offset_seconds=float((len(SEED_OBJECTS) - i) * 10),
            )
            store.add_record(record)
            seeded_records.append(record)

            style = _LABEL_STYLES[i % len(_LABEL_STYLES)]
            console.print(
                f"  [green]✓[/green] [{style}]{display_name:18s}[/] "
                f"[dim]{spatial_context}[/dim]  "
                f"[cyan]{confidence:.0%}[/cyan] confidence"
            )
            progress.advance(task)

    # ── Summary table ─────────────────────────────────────────────────────────
    console.print()
    console.print(_build_summary_table(seeded_records))

    # ── Final stats ───────────────────────────────────────────────────────────
    stats_after = store.get_stats()
    delta = stats_after["total_records"] - stats_before["total_records"]

    console.print()
    console.print(
        Panel(
            f"[bold green]Memory seeding complete![/bold green]\n\n"
            f"  Session ID  : [cyan]{session_id}[/cyan]\n"
            f"  Records added : [bold]{len(seeded_records)}[/bold]\n"
            f"  Total in DB   : [bold]{stats_after['total_records']}[/bold]"
            f"  [dim](+{delta} this run)[/dim]\n\n"
            f"[dim]Run the demo with:[/dim]\n"
            f"  [bold]python scripts/demo_runner.py --mock[/bold]",
            title="[bold green]Done[/bold green]",
            border_style="green",
            padding=(1, 4),
        )
    )


if __name__ == "__main__":
    main()
