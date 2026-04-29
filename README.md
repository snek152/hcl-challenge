# Human Computer Lab Challenge - Snehil Kakani
### Demo Video
https://drive.google.com/file/d/1yImb97ERyNbFqXJCF2kH7mvAD0aPkWFb/view?usp=sharing
### Technical Writeup - Full-Stack Perception-to-Action Pipeline for a 6-DOF Social Robot Desk Lamp

---

## 1. System Architecture

LeLamp is a real-time robotics system that closes a full perception-to-action loop: camera input drives face tracking and gaze estimation, which feeds a state machine, which dispatches servo and LED commands, while a parallel memory subsystem indexes the environment and surfaces it conversationally via an LLM. The entire system runs on Raspberry Pi hardware and is fully demoed on Mac via a Rich terminal mock layer.

The system is organized into three async tasks connected by a pub/sub event bus. Each task owns its domain completely — no direct cross-imports between perception, behavior, and memory.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        PERCEPTION TASK  (30 fps)                             │
│                                                                              │
│   MockCamera / RealCamera                                                    │
│          │                                                                   │
│          ▼                                                                   │
│   FaceTracker (MediaPipe FaceMesh)                                           │
│          │                                                                   │
│          ▼                                                                   │
│   GazeEstimator (OpenCV PnP solve, 6 landmarks, EMA α=0.3)                  │
│          │                                                                   │
│          ▼                                                                   │
│   Engagement Score = max(0, min(1, 1 − (|yaw|/45° + |pitch|/30°) / 2))     │
│   Debounce: 5 frames to engage · 15 frames to disengage                     │
│                                                                              │
│   Events published: GAZE_READING · FACE_DETECTED · FACE_LOST               │
│                     USER_ENGAGED · USER_DISENGAGED                          │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │
                    asyncio.Queue EventBus (per-subscriber)
                                   │
┌──────────────────────────────────▼───────────────────────────────────────────┐
│                        BEHAVIOR TASK  (event-driven)                         │
│                                                                              │
│   EventBus                                                                   │
│       │                                                                      │
│       ▼                                                                      │
│   LampStateMachine (8 states, frozenset legal transitions)                   │
│       │                                                                      │
│       ▼                                                                      │
│   BehaviorScheduler ◄── InterruptionGuard (VAD + TV detector)               │
│       │                                                                      │
│       ├──► ServoController   (pan/tilt/arm, EMA α=0.4)                      │
│       ├──► LEDController     (24-LED NeoPixel ring: SOLID/PULSE/SWEEP/      │
│       │                       BREATHE/OFF)                                  │
│       └──► AudioController   (pyttsx3 TTS + pygame clip playback)           │
│                                                                              │
│   AttentionSeeker: 3-tier escalating coroutines (asyncio.Event cancellable) │
│                                                                              │
│   Events published: STATE_CHANGED                                            │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼───────────────────────────────────────────┐
│                        MEMORY TASK  (throttled, 2s interval)                 │
│                                                                              │
│   Camera                                                                     │
│       │                                                                      │
│       ▼                                                                      │
│   YOLOv8n ObjectDetector (conf ≥ 0.5, lazy-loaded)                          │
│       │                                                                      │
│       ▼                                                                      │
│   SceneIndexer  →  MemoryRecord (Pydantic)  →  ChromaDB                     │
│                     (UUID · class · description · position · depth)          │
│                      HNSW cosine · 384-dim MiniLM embeddings                 │
│                                                                              │
│   User speech → SpeechRecognition → ConversationManager                     │
│                     │                                                        │
│                     ├── memory query → MemoryAgent → ChromaDB top-5          │
│                     │                     → Claude (temp=0.3)                │
│                     └── general chat  → ClaudeClient (temp=0.7)              │
│                                            → TTS response                   │
│                                                                              │
│   Events published: OBJECT_DETECTED · SCENE_SCAN_COMPLETE                  │
└──────────────────────────────────────────────────────────────────────────────┘

Hardware Abstraction:
  AbstractServoController ◄── MockServo (Rich terminal gauges)
                          ◄── RealServo (RPi GPIO / PCA9685)

  AbstractLEDController   ◄── MockLED (24 Unicode ● with ANSI color)
                          ◄── RealLED (NeoPixel rpi-ws281x)

  AbstractAudio           ◄── MockAudio (pyttsx3 + SpeechRecognition)
                          ◄── RealAudio (Pi audio HAT)
```

### State Machine

The lamp exists in one of eight states at any time. Legal transitions are enforced via `frozenset` per state; a `STATE_CHANGED` event is published on every transition.

| State             | LED                  | Servos             | Audio        |
|-------------------|----------------------|--------------------|--------------|
| IDLE              | Dim warm white       | Home position      | Silent       |
| ENGAGED           | Warm white           | Tracks face        |              |
| SCANNING          | Blue sweep           | Slow pan           |              |
| CONVERSING        | Cyan pulse           | Face-locked        | Speak response |
| ATTENTION_SEEKING | Warm pulse + color shift | Pan/tilt sweep | Chime        |
| SUPPRESSED        | Unchanged            | Frozen             | Muted        |
| CALIBRATING       |                      | Calibration seq    |              |
| SHUTDOWN          |                      |                    |              |

---

## 2. Data Flow

### High-Level

```
Camera Frame (30fps)
    │
    ├──► [Perception] FaceMesh → PnP → Engagement Score → EventBus
    │         │
    │         └──► [Behavior] State transitions → Servo / LED / Audio dispatch
    │
    └──► [Memory, 0.5fps] YOLO → SceneIndexer → ChromaDB
              │
              └──► [On speech] ConversationManager → Claude API → TTS
```

Three independent async tasks share a single `asyncio.Queue`-backed event bus. No task imports another's internals — they communicate exclusively through typed events.

### Low-Level: Perception Pipeline

1. **Frame capture**: Camera yields a BGR frame at 30fps.
2. **FaceMesh**: MediaPipe detects 468 landmarks. Six are selected: nose tip, chin, left/right eye corners, left/right mouth corners.
3. **PnP solve**: `cv2.solvePnP` (ITERATIVE) maps the 2D landmark detections onto a generic 3D face model (origin at nose tip, units in metres). Camera intrinsics are approximated as a pinhole with `focal_length = frame_width`, no distortion coefficients.
4. **Gaze estimation**: Rodrigues decomposition gives rotation vector → Euler angles (yaw, pitch). EMA smoothing at α=0.3 reduces frame-to-frame jitter.
5. **Engagement scoring**: `score = max(0, min(1, 1 − (|yaw|/45° + |pitch|/30°) / 2))`. Score ≥ 0.6 triggers engagement; debounced at 5 frames to engage and 15 frames to disengage.
6. **Events**: `GAZE_READING` published every frame; `USER_ENGAGED` / `USER_DISENGAGED` on debounced transitions.

### Low-Level: Memory Pipeline

1. **Throttled YOLO**: YOLOv8n runs at 2s intervals (configurable), only while in `ENGAGED` or `SCANNING` states. Lazy-loaded on first use to minimize startup cost.
2. **Spatial annotation**: Each detection is mapped to a 3×3 grid (left/center/right × upper/lower) based on bbox center, and assigned a depth zone (near: bbox area ≥15% of frame; mid: 5–15%; far: <5%).
3. **MemoryRecord construction**: Class name → display name via lookup table (e.g., `cup` → `coffee mug`). Natural description built as: `"{qualifier} {display_name} located on {position} at {depth} distance"`. Full Pydantic schema includes UUID, session ID, timestamp, confidence, and lamp orientation.
4. **ChromaDB indexing**: Natural description is embedded via `sentence-transformers/all-MiniLM-L6-v2` (384-dim, lazy-init with double-checked locking) and stored with HNSW cosine metric. Scalar fields stored as filterable metadata.
5. **Memory recall**: Keyword detection (14 trigger phrases: "where", "did you see", "find the", etc.) routes the query to `MemoryAgent`, which performs a top-5 semantic search against ChromaDB, formats results into a bullet context block, and passes it to Claude at temperature=0.3 to generate a grounded, one-to-two sentence response.
6. **General conversation**: Non-memory queries go to `ClaudeClient` at temperature=0.7 with a 6-turn sliding window (deque with maxlen=6), max 150 tokens per response.

### Low-Level: Interruption Suppression

Two independent sources can trigger suppression, evaluated before every hardware dispatch:

- **VAD (webrtcvad)**: Background daemon thread. 16kHz PCM, 30ms frames (480 samples), aggressiveness=2. `SPEECH_START` fires after 3 consecutive speech frames; `SPEECH_END` after 15 consecutive silence frames. Publishes to the event bus via `publish_sync` (thread-safe).
- **TV detection**: YOLO screen classes + frame-to-frame pixel variance in a screen ROI. Rolling 0.5s window; flicker threshold = 800.0 mean absolute pixel diff. Publishes `TV_PLAYING` / `TV_STOPPED` on state transitions.

When either source is active, `InterruptionGuard.is_suppressed()` returns `True`. `BehaviorScheduler` gates all hardware dispatches through this check. The lamp transitions to `SUPPRESSED` state (previous state saved); restores when both sources clear.

---

## 3. Design Decisions and Tradeoffs

### Concurrency Model: asyncio + ThreadPoolExecutor

The system uses a single asyncio event loop for orchestration, with CPU-bound work (MediaPipe, YOLO inference) offloaded to a `ThreadPoolExecutor` (max 2 workers).

Pure threading would have worked, but asyncio gives a cleaner model for event-driven behavior scheduling — awaiting the next event from the bus is just `await queue.get()`, and cancelling attention-seeking coroutines is just `event.set()`. Multiprocessing was rejected because the overhead of cross-process queues and shared memory adds complexity that isn't justified when the bottleneck is I/O, not CPU saturation on the main loop.

### Inter-Module Coupling: EventBus Pub/Sub

Perception, behavior, and memory never import each other. All communication is typed events through `asyncio.Queue` per subscriber.

The tradeoff is that event-driven systems can be harder to trace end-to-end, and the event schema becomes implicit API surface. The payoff is complete component isolation: each module is unit-testable in isolation, and swapping hardware (real → mock) requires zero changes to any non-hardware module.

### Object Detection Throttle: 0.5fps

YOLO runs at a 2s interval rather than per-frame. The Pi cannot sustain 30fps YOLO inference; scene objects are physically stable over seconds; and memory quality is not meaningfully affected by sub-second detection cadence. This lets the perception loop hold 30fps face tracking without YOLO competing for CPU.

### Semantic Memory: ChromaDB + Sentence Transformers

Exact keyword match would fail for queries like "where's my drink?" when the stored description says "coffee mug." Semantic search via `all-MiniLM-L6-v2` embeddings (384-dim, cosine metric, HNSW index) resolves the intent correctly without any query preprocessing. The tradeoff is cold-start latency from lazy embedding model initialization, mitigated by double-checked locking so the overhead hits only the first query.

### VAD: webrtcvad over Whisper

`webrtcvad` has ~1ms classification latency. Whisper STT is 100–300ms, which is fast enough for transcription but too slow for real-time interruption detection — a 100ms delay before suppressing motion is perceptually noticeable in a physical robot. `webrtcvad` is purpose-built for this use case and runs as a background daemon thread, keeping the async event loop clean.

### LLM Temperature Split: 0.3 for recall, 0.7 for conversation

Memory recall is a factual grounding task: the system prompt instructs Claude never to fabricate object locations, and temperature=0.3 reduces the risk of embellishment. Free conversation benefits from temperature=0.7 for natural variation and warmth. Using a single temperature for both would either produce stilted chat or hallucinated spatial facts.

### Prompt Caching

The system prompt is static across a conversation window, so it's marked `cache_control: {"type": "ephemeral"}`. This reduces the marginal cost of each conversation turn by avoiding repeated system prompt tokenization on Anthropic's side, which matters in a deployed, always-on scenario.

### Engagement Debounce: Asymmetric (5 in, 15 out)

Symmetric debounce at 5 frames would cause rapid `ENGAGED`/`DISENGAGED` cycling during natural head movement. 15 frames to disengage introduces a short hold that feels natural — the lamp doesn't immediately look away when a user glances down. The asymmetry is intentional behavioral design, not just signal filtering.

### Hardware Mock Layer: Same Abstract Interfaces

All hardware is injected through abstract interfaces. Mock implementations (Rich terminal gauges for servos, Unicode LED ring, pyttsx3 TTS) share the same contract as real hardware. This means the full behavior pipeline — including state transitions, attention-seeking, interruption suppression, and LLM conversation — can be demonstrated on a Mac with no hardware present and zero code changes. Every behavior path exercised in demo is the same path that runs on Pi.

---

## 4. Metrics

`MetricsCollector` (singleton, `threading.Lock`-protected) tracks the following:

| Metric | What it measures |
|---|---|
| `engagement_latency_ms` | Face detected → `USER_ENGAGED` event |
| `llm_response_latency_ms` | Claude API round-trip |
| `object_detect_latency_ms` | YOLOv8n inference time |
| `end_to_end_latency_ms` | Speech start → TTS audio begin |
| `face_track_latency_ms` | Per-frame gaze estimation |
| `gaze_state_changes` | Engaged/disengaged transitions |
| `attention_seeks` | Attention behavior trigger count |
| `successful_reengagements` | Re-engagements from ATTENTION_SEEKING |
| `memory_queries` | LLM memory recall requests |
| `suppression_events` | InterruptionGuard activations |

`get_summary()` returns mean/p50/p95/p99 for latencies, raw counts for counters. Flushed to `metrics.jsonl` every 30s.

---

## 5. Module Dependency Graph

```
config/settings.py
    │
    ├── core/event_bus.py  ◄─────────────────────────────────────────────┐
    ├── core/state_machine.py  ◄────────────────────────────────────┐    │
    └── core/system_loop.py (orchestrator)                          │    │
            │ (injects)                                             │    │
            ├── perception/                                         │    │
            │     camera · face_tracker · gaze_estimator           │    │
            │     object_detector · speech_detector · tv_detector  │    │
            │                                                       │    │
            ├── memory/                                             │    │
            │     embedder · schema · memory_store · scene_indexer ┘    │
            │                                                            │
            ├── llm/                                                     │
            │     claude_client · prompts · memory_agent · conversation  │
            │                                                            │
            ├── behavior/                                                │
            │     engagement · attention_seeker                         │
            │     interruption_guard · behavior_scheduler ──────────────┘
            │
            └── hardware/
                  base interfaces
                  ├── mock/  (Rich terminal, pyttsx3, SpeechRecognition)
                  └── real/  (RPi GPIO, NeoPixel, Pi audio HAT)
```

---

## 6. Demo Sequence

The four-step demo exercises every subsystem end-to-end:

1. **Engagement detection**: Synthetic face input → MediaPipe → engagement score rises to ~0.8 → 5-frame debounce → `IDLE → ENGAGED`, servos begin tracking.
2. **Attention seeking**: 5s without engagement → `ATTENTION_SEEKING` → Tier 1 (pan sweep, warm pulse) → Tier 2 (amber, chime) → Tier 3 (full sweep, dynamic colors, chime_attention) → re-engage → success counted in metrics.
3. **Memory formation**: `--seed-memory` pre-loads 6 objects (coffee mug, laptop, water bottle, plant, glasses, book); YOLO adds live detections to ChromaDB with embeddings.
4. **Memory recall**: User asks "where is the mug?" → keyword detection → top-5 ChromaDB semantic search → Claude formats grounded 1-2 sentence response → pyttsx3 speaks it.
5. **Interruption suppression (bonus)**: User speaks → VAD fires `SPEECH_START` after 3 frames → `SUPPRESSED` state → servos and audio frozen → speech ends → 15 silence frames → previous state restored.
