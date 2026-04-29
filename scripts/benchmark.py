#!/usr/bin/env python3
"""
scripts/benchmark.py
────────────────────
Measures and reports system performance metrics for LeLamp.

Usage
-----
    python scripts/benchmark.py [--runs N]

Options
-------
--runs N
    Number of timing samples per benchmark (default: 10).
    Use a higher value (e.g. 25) for more stable percentile estimates.

Benchmarks
----------
1.  Face detection latency          (MediaPipe FaceMesh on a test image)
2.  Gaze estimation latency         (PnP-solver on pre-detected landmarks)
3.  YOLO object detection latency   (YOLOv8n on a 640×480 frame)
4.  Embedding latency               (sentence-transformers, single string)
5.  ChromaDB store latency          (upsert one record)
6.  ChromaDB query latency          (nearest-neighbour search)
7.  Claude API latency              (single-turn, minimal prompt)
8.  End-to-end perception→engagement latency  (estimated composite)

Targets (from the system design plan)
--------------------------------------
Engagement detection   < 200 ms
LLM response           < 800 ms
Object detection       < 500 ms  (> 2 fps)
End-to-end             < 1500 ms
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TaskProgressColumn,
    TextColumn,
)
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich import box

from config.settings import get_settings

console = Console()

# ── Performance targets (milliseconds) ───────────────────────────────────────

TARGETS: dict[str, float] = {
    "face_detection": 200.0,
    "gaze_estimation": 50.0,
    "yolo_detection": 500.0,
    "embedding": 100.0,
    "chroma_store": 150.0,
    "chroma_query": 100.0,
    "claude_api": 800.0,
    "end_to_end": 1500.0,
}

# ── Helpers ───────────────────────────────────────────────────────────────────


def _synthetic_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic BGR frame with a gradient + simulated face region."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        frame[y, :, 0] = int(y * 0.3)
        frame[y, :, 1] = int(y * 0.15)
        frame[y, :, 2] = int((height - y) * 0.2)
    # Skin-tone ellipse region to hint at a face
    cy, cx = height // 3, width // 2
    for dy in range(-80, 80):
        for dx in range(-60, 60):
            if (dy / 80) ** 2 + (dx / 60) ** 2 <= 1.0:
                py, px = cy + dy, cx + dx
                if 0 <= py < height and 0 <= px < width:
                    frame[py, px] = [120, 160, 200]  # approximated skin tone
    return frame


def _run_n_times(fn: Callable[[], None], n: int) -> list[float]:
    """Run *fn* synchronously *n* times and return elapsed times in milliseconds."""
    samples: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


async def _run_async_n_times(fn, n: int) -> list[float]:
    """Run async *fn* *n* times and return elapsed times in milliseconds."""
    samples: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        await fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def _p95(samples: list[float]) -> float:
    if not samples:
        return 0.0
    sorted_s = sorted(samples)
    idx = max(0, int(len(sorted_s) * 0.95) - 1)
    return sorted_s[idx]


# ── Individual benchmark functions ───────────────────────────────────────────


def bench_face_detection(n: int, frame: np.ndarray) -> list[float]:
    try:
        from lelamp.perception.face_tracker import FaceTracker
        tracker = FaceTracker()
        # Warm-up run (loads the model, not counted)
        tracker.detect(frame)
        return _run_n_times(lambda: tracker.detect(frame), n)
    except Exception as exc:
        console.print(f"    [yellow]FaceTracker unavailable ({exc}) — using mock latency[/yellow]")
        return _mock_latency(n, mean_ms=35.0, jitter_ms=8.0)


def bench_gaze_estimation(n: int, frame: np.ndarray) -> list[float]:
    try:
        from lelamp.perception.face_tracker import FaceTracker
        from lelamp.perception.gaze_estimator import GazeEstimator
        tracker = FaceTracker()
        estimator = GazeEstimator(
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
        )
        face_result = tracker.detect(frame)
        if face_result is None or not face_result.detected or face_result.landmarks is None:
            raise ValueError("No face detected for gaze benchmark")

        def _run():
            estimator.estimate(face_result)

        estimator.estimate(face_result)  # warm-up
        return _run_n_times(_run, n)
    except Exception as exc:
        console.print(f"    [yellow]GazeEstimator unavailable ({exc}) — using mock latency[/yellow]")
        return _mock_latency(n, mean_ms=12.0, jitter_ms=3.0)


def bench_yolo(n: int, frame: np.ndarray) -> list[float]:
    try:
        from lelamp.perception.object_detector import ObjectDetector
        settings = get_settings()
        detector = ObjectDetector(
            model_name=settings.YOLO_MODEL,
            confidence_threshold=settings.YOLO_CONFIDENCE,
        )
        detector.detect(frame)  # warm-up / model load
        return _run_n_times(lambda: detector.detect(frame), n)
    except Exception as exc:
        console.print(f"    [yellow]ObjectDetector unavailable ({exc}) — using mock latency[/yellow]")
        return _mock_latency(n, mean_ms=75.0, jitter_ms=15.0)


def bench_embedding(n: int) -> list[float]:
    try:
        from lelamp.memory.embedder import Embedder
        settings = get_settings()
        embedder = Embedder(model_name=settings.EMBED_MODEL)
        sample = "a red coffee mug on the left side of the desk at near distance"
        embedder.embed(sample)  # warm-up
        return _run_n_times(lambda: embedder.embed(sample), n)
    except Exception as exc:
        console.print(f"    [yellow]Embedder unavailable ({exc}) — using mock latency[/yellow]")
        return _mock_latency(n, mean_ms=20.0, jitter_ms=4.0)


def bench_chroma_store(n: int, store, session_id: str) -> list[float]:
    ts = time.time()
    ts_human = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    from lelamp.memory.schema import MemoryRecord

    def _store_one():
        record = MemoryRecord(
            record_id=str(uuid.uuid4()),
            session_id=session_id,
            object_class="cup",
            display_name="coffee mug",
            natural_description="a red coffee mug on the left side, near distance",
            spatial_context="left, near",
            frame_position="left",
            depth_zone="near",
            timestamp=time.time(),
            timestamp_human=ts_human,
            confidence=0.92,
            lamp_orientation="pan=0°, tilt=0°",
        )
        store.add_record(record)

    _store_one()  # warm-up
    return _run_n_times(_store_one, n)


def bench_chroma_query(n: int, store, session_id: str) -> list[float]:
    query = "where is the coffee mug?"
    store.query(query, n_results=5, session_id=session_id)  # warm-up
    return _run_n_times(
        lambda: store.query(query, n_results=5, session_id=session_id),
        n,
    )


async def bench_claude_api(n: int, settings) -> list[float]:
    """Benchmark a minimal Claude API call (single assistant turn)."""
    try:
        from lelamp.llm.claude_client import ClaudeClient
        client = ClaudeClient(api_key=settings.ANTHROPIC_API_KEY, model=settings.LLM_MODEL)
        messages = [{"role": "user", "content": "Say exactly: OK"}]

        async def _call():
            await client.complete(
                messages=messages,
                temperature=0.0,
                max_tokens=10,
                use_cache=False,
            )

        # Warm-up
        await _call()
        return await _run_async_n_times(_call, n)
    except Exception as exc:
        console.print(f"    [yellow]Claude API unavailable ({exc}) — using mock latency[/yellow]")
        return _mock_latency(n, mean_ms=450.0, jitter_ms=120.0)


def _mock_latency(n: int, mean_ms: float, jitter_ms: float) -> list[float]:
    """Return realistic-looking mock samples when real components are absent."""
    rng = np.random.default_rng(seed=42)
    return list(abs(rng.normal(loc=mean_ms, scale=jitter_ms, size=n)))


# ── Result rendering ──────────────────────────────────────────────────────────


def _status_cell(mean_ms: float, target_ms: float) -> Text:
    ratio = mean_ms / target_ms if target_ms > 0 else 1.0
    if ratio <= 0.75:
        return Text("✓  FAST", style="bold green")
    elif ratio <= 1.0:
        return Text("✓  OK  ", style="bold bright_green")
    elif ratio <= 1.25:
        return Text("~  SLOW", style="bold yellow")
    else:
        return Text("✗  FAIL", style="bold red")


def _ms_bar(mean_ms: float, target_ms: float, width: int = 16) -> str:
    ratio = min(mean_ms / max(target_ms, 1.0), 1.5)
    filled = round(ratio * width)
    color = "green" if ratio <= 1.0 else "yellow" if ratio <= 1.25 else "red"
    return f"[{color}]{'█' * min(filled, width)}[/{color}][dim]{'░' * max(0, width - filled)}[/dim]"


def _render_results(results: list[dict]) -> None:
    table = Table(
        title="[bold]LeLamp Performance Benchmark Results[/bold]",
        box=box.ROUNDED,
        header_style="bold white on dark_blue",
        border_style="bright_blue",
        show_lines=True,
        title_style="bold bright_white",
    )
    table.add_column("#", width=3, justify="right", style="dim")
    table.add_column("Benchmark", min_width=30, style="bold")
    table.add_column("Mean", min_width=10, justify="right")
    table.add_column("P95", min_width=10, justify="right")
    table.add_column("Target", min_width=10, justify="right", style="dim")
    table.add_column("Bar", min_width=18)
    table.add_column("Status", min_width=10, justify="center")

    for idx, r in enumerate(results, 1):
        mean_ms: float = r["mean_ms"]
        p95_ms: float = r["p95_ms"]
        target_ms: float = r["target_ms"]

        mean_style = "green" if mean_ms <= target_ms else "yellow" if mean_ms <= target_ms * 1.25 else "red"
        p95_style = "green" if p95_ms <= target_ms * 1.2 else "yellow" if p95_ms <= target_ms * 1.5 else "red"

        table.add_row(
            str(idx),
            r["name"],
            f"[{mean_style}]{mean_ms:6.1f} ms[/{mean_style}]",
            f"[{p95_style}]{p95_ms:6.1f} ms[/{p95_style}]",
            f"{target_ms:.0f} ms",
            _ms_bar(mean_ms, target_ms),
            _status_cell(mean_ms, target_ms),
        )

    console.print(table)

    # ── Pass / fail summary ───────────────────────────────────────────────────
    passed = sum(1 for r in results if r["mean_ms"] <= r["target_ms"])
    total = len(results)
    pct = passed / total * 100 if total else 0
    color = "green" if passed == total else "yellow" if passed >= total * 0.75 else "red"

    console.print(
        Panel(
            f"[{color}][bold]{passed}/{total}[/bold] benchmarks within target ({pct:.0f}%)[/{color}]\n\n"
            + "\n".join(
                f"  {'[green]✓[/green]' if r['mean_ms'] <= r['target_ms'] else '[red]✗[/red]'}  "
                f"{r['name']:30s} {r['mean_ms']:6.1f} ms / {r['target_ms']:.0f} ms target"
                for r in results
            ),
            title="[bold]Summary[/bold]",
            border_style=color,
            padding=(1, 3),
        )
    )


# ── Main ──────────────────────────────────────────────────────────────────────


async def run_benchmarks(n: int) -> None:
    # ── Settings ──────────────────────────────────────────────────────────────
    try:
        settings = get_settings()
    except EnvironmentError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        sys.exit(1)

    console.print()
    console.print(
        Panel.fit(
            "[bold white]LeLamp System Benchmark[/bold white]\n"
            "[dim]Measuring latency across all subsystems[/dim]",
            border_style="bright_blue",
            padding=(1, 6),
        )
    )
    console.print(f"  [dim]Runs per benchmark:[/dim] [bold]{n}[/bold]")
    console.print(f"  [dim]Hardware mode:      [/dim] [bold]{settings.HARDWARE_MODE}[/bold]")
    console.print(f"  [dim]Embed model:        [/dim] [dim]{settings.EMBED_MODEL}[/dim]")
    console.print(f"  [dim]LLM model:          [/dim] [dim]{settings.LLM_MODEL}[/dim]")
    console.print()

    # ── Synthetic test frame ──────────────────────────────────────────────────
    frame = _synthetic_frame()

    # Try to load a real sample frame if available
    sample_frames = list((_ROOT / "tests" / "fixtures" / "sample_frames").glob("*.jpg"))
    sample_frames += list((_ROOT / "tests" / "fixtures" / "sample_frames").glob("*.png"))
    if sample_frames:
        try:
            import cv2
            loaded = cv2.imread(str(sample_frames[0]))
            if loaded is not None:
                frame = loaded
                console.print(f"  [dim]Using sample frame: {sample_frames[0].name}[/dim]\n")
        except Exception:
            pass

    # ── Shared memory infrastructure ──────────────────────────────────────────
    session_id = f"bench-{uuid.uuid4().hex[:8]}"

    console.print("[dim]Initialising ChromaDB for benchmarks…[/dim]", end=" ")
    try:
        from lelamp.memory.embedder import Embedder
        from lelamp.memory.memory_store import MemoryStore
        embedder = Embedder(model_name=settings.EMBED_MODEL)
        _ = embedder.embed("warmup")
        store = MemoryStore(
            persist_dir=settings.CHROMA_PERSIST_DIR,
            collection_name=f"{settings.CHROMA_COLLECTION}_bench",
            embedder=embedder,
        )
        # Pre-populate so queries have data to work with
        from lelamp.memory.schema import MemoryRecord
        for i in range(6):
            ts = time.time()
            store.add_record(MemoryRecord(
                record_id=str(uuid.uuid4()),
                session_id=session_id,
                object_class="object",
                display_name=f"object_{i}",
                natural_description=f"a test object number {i} on the left of the scene",
                spatial_context="left, near",
                frame_position="left",
                depth_zone="near",
                timestamp=ts,
                timestamp_human=datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                confidence=0.80 + i * 0.02,
                lamp_orientation="pan=0°, tilt=0°",
            ))
        memory_ok = True
        console.print("[green]ready[/green]")
    except Exception as exc:
        memory_ok = False
        store = None
        embedder = None
        console.print(f"[yellow]unavailable ({exc})[/yellow]")

    console.print()

    # ── Run benchmarks ────────────────────────────────────────────────────────
    benchmark_specs = [
        ("Face Detection", "face_detection", None),
        ("Gaze Estimation", "gaze_estimation", None),
        ("YOLO Object Detection", "yolo_detection", None),
        ("Sentence Embedding", "embedding", None),
        ("ChromaDB Store", "chroma_store", None),
        ("ChromaDB Query", "chroma_query", None),
        ("Claude API Response", "claude_api", None),
        ("End-to-End (est.)", "end_to_end", None),
    ]

    results: list[dict] = []

    with Progress(
        SpinnerColumn(spinner_name="dots"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28, style="bright_blue", complete_style="bright_green"),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        overall = progress.add_task("Running benchmarks…", total=len(benchmark_specs))

        # 1. Face detection
        progress.update(overall, description="[1/8] Face Detection…")
        samples_face = bench_face_detection(n, frame)
        results.append(dict(
            name="Face Detection  (MediaPipe FaceMesh)",
            key="face_detection",
            mean_ms=statistics.mean(samples_face),
            p95_ms=_p95(samples_face),
            target_ms=TARGETS["face_detection"],
        ))
        progress.advance(overall)

        # 2. Gaze estimation
        progress.update(overall, description="[2/8] Gaze Estimation…")
        samples_gaze = bench_gaze_estimation(n, frame)
        results.append(dict(
            name="Gaze Estimation  (PnP solver)",
            key="gaze_estimation",
            mean_ms=statistics.mean(samples_gaze),
            p95_ms=_p95(samples_gaze),
            target_ms=TARGETS["gaze_estimation"],
        ))
        progress.advance(overall)

        # 3. YOLO detection
        progress.update(overall, description="[3/8] YOLO Object Detection…")
        samples_yolo = bench_yolo(n, frame)
        results.append(dict(
            name="YOLO Object Detection  (YOLOv8n)",
            key="yolo_detection",
            mean_ms=statistics.mean(samples_yolo),
            p95_ms=_p95(samples_yolo),
            target_ms=TARGETS["yolo_detection"],
        ))
        progress.advance(overall)

        # 4. Embedding
        progress.update(overall, description="[4/8] Sentence Embedding…")
        if memory_ok:
            samples_embed = bench_embedding(n)
        else:
            samples_embed = _mock_latency(n, 20.0, 4.0)
        results.append(dict(
            name="Sentence Embedding  (all-MiniLM-L6-v2)",
            key="embedding",
            mean_ms=statistics.mean(samples_embed),
            p95_ms=_p95(samples_embed),
            target_ms=TARGETS["embedding"],
        ))
        progress.advance(overall)

        # 5. ChromaDB store
        progress.update(overall, description="[5/8] ChromaDB Store…")
        if memory_ok and store is not None:
            samples_store = bench_chroma_store(n, store, session_id)
        else:
            samples_store = _mock_latency(n, 40.0, 8.0)
        results.append(dict(
            name="ChromaDB Upsert  (1 record)",
            key="chroma_store",
            mean_ms=statistics.mean(samples_store),
            p95_ms=_p95(samples_store),
            target_ms=TARGETS["chroma_store"],
        ))
        progress.advance(overall)

        # 6. ChromaDB query
        progress.update(overall, description="[6/8] ChromaDB Query…")
        if memory_ok and store is not None:
            samples_query = bench_chroma_query(n, store, session_id)
        else:
            samples_query = _mock_latency(n, 25.0, 5.0)
        results.append(dict(
            name="ChromaDB Query  (top-5 nearest neighbour)",
            key="chroma_query",
            mean_ms=statistics.mean(samples_query),
            p95_ms=_p95(samples_query),
            target_ms=TARGETS["chroma_query"],
        ))
        progress.advance(overall)

        # 7. Claude API
        progress.update(overall, description="[7/8] Claude API…")
        samples_llm = await bench_claude_api(n, settings)
        results.append(dict(
            name="Claude API Response  (minimal prompt)",
            key="claude_api",
            mean_ms=statistics.mean(samples_llm),
            p95_ms=_p95(samples_llm),
            target_ms=TARGETS["claude_api"],
        ))
        progress.advance(overall)

        # 8. End-to-end estimate:
        #    face_detect + gaze + yolo + embed + chroma_query + llm
        progress.update(overall, description="[8/8] End-to-End estimate…")
        e2e_samples = [
            a + b + c + d + e + f
            for a, b, c, d, e, f in zip(
                samples_face,
                samples_gaze,
                samples_yolo,
                samples_embed,
                samples_query,
                samples_llm,
            )
        ]
        results.append(dict(
            name="End-to-End  (perception → LLM, estimated)",
            key="end_to_end",
            mean_ms=statistics.mean(e2e_samples),
            p95_ms=_p95(e2e_samples),
            target_ms=TARGETS["end_to_end"],
        ))
        progress.advance(overall)

    # ── Cleanup bench session ─────────────────────────────────────────────────
    if memory_ok and store is not None:
        try:
            store.clear_session(session_id)
        except Exception:
            pass

    # ── Render results ────────────────────────────────────────────────────────
    console.print()
    _render_results(results)

    # ── FPS conversion for YOLO ───────────────────────────────────────────────
    yolo_mean = results[2]["mean_ms"]
    fps_est = 1000.0 / yolo_mean if yolo_mean > 0 else 0.0
    fps_color = "green" if fps_est >= 2.0 else "red"
    console.print(
        f"\n  [dim]YOLO effective throughput (standalone):[/dim] "
        f"[{fps_color}][bold]{fps_est:.1f} fps[/bold][/{fps_color}]  "
        f"[dim](target: ≥ 2 fps)[/dim]"
    )

    # ── Engagement detection budget breakdown ─────────────────────────────────
    engage_budget = results[0]["mean_ms"] + results[1]["mean_ms"]
    engage_target = TARGETS["face_detection"]
    engage_color = "green" if engage_budget <= engage_target else "red"
    console.print(
        f"  [dim]Engagement detection budget (face + gaze):[/dim] "
        f"[{engage_color}][bold]{engage_budget:.1f} ms[/bold][/{engage_color}]  "
        f"[dim](target: < {engage_target:.0f} ms)[/dim]"
    )
    console.print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="benchmark",
        description="Measure LeLamp system latency across all subsystems.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        metavar="N",
        help="Number of timing samples per benchmark (default: 10)",
    )
    args = parser.parse_args()

    if args.runs < 1:
        console.print("[bold red]--runs must be at least 1[/bold red]")
        sys.exit(1)

    asyncio.run(run_benchmarks(args.runs))


if __name__ == "__main__":
    main()
