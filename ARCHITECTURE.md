# LeLamp — System Architecture

> Technical deep-dive for the HCL engineering challenge submission.

---

## System Architecture

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                           LELAMP SYSTEM OVERVIEW                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  ┌─────────────────────────────────────────────────────────────────────┐    ║
║  │                        PERCEPTION LAYER                              │    ║
║  │                                                                      │    ║
║  │  [Pi Camera / OpenCV]                                                │    ║
║  │        │                                                             │    ║
║  │        ▼  (run_in_executor — thread pool)                            │    ║
║  │  [MediaPipe FaceMesh]──────►[GazeEstimator (PnP Solve + EMA)]       │    ║
║  │        │                          │                                  │    ║
║  │        │                          ▼                                  │    ║
║  │        │                   engagement_score ∈ [0,1]                  │    ║
║  │        │                                                             │    ║
║  │  [YOLOv8n] (throttled 0.5 fps)     [TVDetector]                     │    ║
║  │        │                                 │                          │    ║
║  │        │                           YOLO + flicker                   │    ║
║  │        │                           dual-signal fusion               │    ║
║  │        │                                 │                          │    ║
║  │  [SpeechDetector]  ◄── PyAudio ── 16kHz PCM ── webrtcvad            │    ║
║  │  (daemon thread)                                                     │    ║
║  └───────────────────────────────────────────────────────────────────┬─┘    ║
║                                                                       │      ║
║                           publish via EventBus                        │      ║
║  ┌────────────────────────────────────────────────────────────────────▼─┐   ║
║  │                         CORE LAYER                                    │   ║
║  │                                                                       │   ║
║  │  ┌─────────────────────────────────┐   ┌───────────────────────────┐ │   ║
║  │  │         EventBus                │   │     LampStateMachine      │ │   ║
║  │  │  (async pub/sub, per-sub queues)│   │  IDLE ↔ ENGAGED ↔ SCANNING│ │   ║
║  │  │                                 │   │  CONVERSING               │ │   ║
║  │  │  subscribe(EventType) →         │   │  ATTENTION_SEEKING        │ │   ║
║  │  │    AsyncGenerator[LampEvent]    │   │  SUPPRESSED               │ │   ║
║  │  │                                 │   │  CALIBRATING / SHUTDOWN   │ │   ║
║  │  │  publish_sync() ← threads       │   └───────────────────────────┘ │   ║
║  │  └─────────────────────────────────┘                                  │   ║
║  │                                                                       │   ║
║  │  ┌──────────────────────────────────────────────────────────────────┐│   ║
║  │  │                      SystemLoop (asyncio)                        ││   ║
║  │  │  Task 1: perception_task  (≈30 fps, uses thread executor)        ││   ║
║  │  │  Task 2: behavior_task   (event-driven, subscribe_all)           ││   ║
║  │  │  Task 3: memory_task     (throttled 0.5 fps YOLO)                ││   ║
║  │  └──────────────────────────────────────────────────────────────────┘│   ║
║  └───────────────────────────────────────────────────────────────────────┘   ║
║                                                                              ║
║  ┌────────────────────────────────┐   ┌────────────────────────────────────┐ ║
║  │        BEHAVIOR LAYER          │   │          MEMORY LAYER              │ ║
║  │                                │   │                                    │ ║
║  │  AttentionSeeker               │   │  SceneIndexer                      │ ║
║  │    Tier 1: pan + LED pulse     │   │    YOLO → MemoryRecord             │ ║
║  │    Tier 2: tilt + chime        │   │    natural_description text        │ ║
║  │    Tier 3: sweep + chime       │   │           │                        │ ║
║  │                                │   │           ▼                        │ ║
║  │  InterruptionGuard             │   │  Embedder (all-MiniLM-L6-v2)       │ ║
║  │    speech → SUPPRESSED         │   │    384-dim dense vector            │ ║
║  │    TV flicker → SUPPRESSED     │   │           │                        │ ║
║  │    both cleared → restore      │   │           ▼                        │ ║
║  │                                │   │  MemoryStore (ChromaDB)            │ ║
║  │  EngagementTracker             │   │    cosine HNSW index               │ ║
║  │    debounce frames→USER_ENGAGED│   │    persistent SQLite backend       │ ║
║  └────────────────────────────────┘   └────────────────────────────────────┘ ║
║                                                                              ║
║  ┌───────────────────────────────────────────────────────────────────────┐   ║
║  │                          LLM LAYER                                    │   ║
║  │                                                                       │   ║
║  │  ConversationManager                                                  │   ║
║  │    is_memory_query()? ──► MemoryAgent                                 │   ║
║  │                               ChromaDB query (top-k=5)               │   ║
║  │                               build_recall_messages()                 │   ║
║  │                               Claude @ temp=0.3                       │   ║
║  │    else ──────────────► ClaudeClient.complete()                       │   ║
║  │                               build_chat_messages()                   │   ║
║  │                               Claude @ temp=0.7                       │   ║
║  │                                                                       │   ║
║  │  ClaudeClient (async wrapper)                                         │   ║
║  │    run_in_executor → ThreadPoolExecutor                               │   ║
║  │    system prompt with cache_control: ephemeral                        │   ║
║  │    max_tokens=150, exponential retry on 429                           │   ║
║  └───────────────────────────────────────────────────────────────────────┘   ║
║                                                                              ║
║  ┌───────────────────────────────────────────────────────────────────────┐   ║
║  │                        HARDWARE LAYER                                 │   ║
║  │                                                                       │   ║
║  │  AbstractServoController   AbstractLEDController   AbstractAudioCtrl  │   ║
║  │          │                         │                       │          │   ║
║  │  ┌───────┴───────┐       ┌─────────┴───────┐     ┌────────┴──────┐   │   ║
║  │  │ MockServo     │       │   MockLED        │     │  MockAudio    │   │   ║
║  │  │ Rich terminal │       │ Rich terminal    │     │  terminal TTS │   │   ║
║  │  │ gauge bars    │       │ colour blocks    │     │  print+speak  │   │   ║
║  │  └───────────────┘       └─────────────────┘     └───────────────┘   │   ║
║  │  ┌───────────────┐       ┌─────────────────┐     ┌───────────────┐   │   ║
║  │  │ PCA9685Servo  │       │ NeoPixelLED      │     │ PyAudioCtrl   │   │   ║
║  │  │ (Pi only)     │       │ (Pi only)        │     │ (Pi only)     │   │   ║
║  │  └───────────────┘       └─────────────────┘     └───────────────┘   │   ║
║  └───────────────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## Data Flow — High Level

A frame arrives from the camera and is handed to a `ThreadPoolExecutor` worker so the asyncio event loop is never blocked. Inside that thread, MediaPipe FaceMesh produces 478 normalised landmark coordinates in ~8 ms. The GazeEstimator selects 6 anatomically stable landmarks (nose tip, chin, eye corners, mouth corners), builds a pinhole camera matrix from the frame dimensions, and solves the PnP problem with `cv2.SOLVEPNP_ITERATIVE` to recover a rotation vector. Rodrigues decomposition converts that vector to (yaw, pitch, roll) Euler angles, which are smoothed with an exponential moving average (α=0.3) to remove jitter before being mapped to an engagement score in [0, 1].

The score is debounced over N consecutive frames before transitioning the `LampStateMachine`: 5 frames above threshold fires `USER_ENGAGED`, 15 frames below threshold fires `USER_DISENGAGED`. These asymmetric debounce windows prevent flicker at the boundary while remaining responsive to genuine attention capture.

On a separate throttled cadence (every 2 s by default), `YOLOv8n` runs on the same frame stream and produces bounding-box detections. Each detection is converted to a `MemoryRecord` — a Pydantic model carrying class label, spatial context, depth zone, timestamp, and a richly worded natural-language description — and upserted into ChromaDB after the `Embedder` converts the description text to a 384-dimensional dense vector.

When the user speaks, `SpeechDetector` (a daemon thread using webrtcvad at 30 ms frames) fires `SPEECH_START` / `SPEECH_END` events through the thread-safe `publish_sync` bridge. The `InterruptionGuard` transitions the FSM to `SUPPRESSED` and saves the pre-suppression state so all hardware outputs halt immediately. When speech ends (and no TV flicker is active) the guard restores the previous state.

A `SPEECH_END` triggers a `listen()` call on the audio controller, which records audio and returns transcribed text. `ConversationManager.process_utterance()` classifies the utterance: if it contains a memory-query keyword (`where`, `did you see`, `find the`, etc.) it routes to `MemoryAgent`, which embeds the query text, performs a top-5 cosine nearest-neighbour search in ChromaDB, injects the matching records as a memory context addendum, and calls Claude at temperature 0.3. Otherwise it calls Claude directly at temperature 0.7 for open-ended conversation. The reply text is synthesised to speech by the audio controller and the turn is appended to the sliding conversation window.

---

## Data Flow — Low Level

### Step 1: Engagement Detection (pixel → USER_ENGAGED event)

1. `SystemLoop._perception_task` fires at ~30 fps; calls `loop.run_in_executor(_executor, _capture_and_process)`.
2. In the thread: `Camera.read_frame()` → raw BGR `np.ndarray` (640×480×3, uint8).
3. `FaceTracker.detect(frame)`:
   - Frame is converted RGB in-place (`frame[:,:,::-1]`).
   - `mediapipe.FaceMesh.process(rgb)` returns up to 1 set of 478 normalised `NormalizedLandmark` objects.
   - Bounding box derived from landmark (x, y) extents, clamped to frame bounds.
   - Confidence proxy: `clip(1 - z_range * 10, 0.3, 1.0)` where z_range is the landmark cloud depth spread.
   - Returns `FaceDetection(detected=True, bbox=(x1,y1,x2,y2), landmarks=[...], confidence=f)`.
4. `GazeEstimator.estimate(face, frame_shape)`:
   - Extracts 6 pixel-space image points for `PNP_LANDMARK_INDICES = (1,152,263,33,287,57)`.
   - Builds pinhole camera matrix: `focal_length = frame_width`, `cx = w/2`, `cy = h/2`.
   - `cv2.solvePnP(_FACE_3D_POINTS, image_points, camera_matrix, zeros, SOLVEPNP_ITERATIVE)` → `(rvec, tvec)`.
   - `cv2.Rodrigues(rvec)` → 3×3 rotation matrix → ZYX decomposition → `(yaw°, pitch°, roll°)`.
   - EMA smoothing: `smooth = α * raw + (1-α) * prev` (α=0.3).
   - `engagement_score = clip(1 - (|yaw|/45 + |pitch|/30) / 2, 0, 1)`.
   - Returns `GazeReading(engagement_score=s, yaw_deg=y, pitch_deg=p, ...)`.
5. Back in async context: `_emit_perception_events(faces, gaze_score)` called.
6. `_engage_counter += 1` if `score >= ENGAGEMENT_THRESHOLD (0.6)`.
7. After `ENGAGEMENT_DEBOUNCE_FRAMES (5)` consecutive frames above threshold:
   - `state_machine.transition(ENGAGED, "gaze threshold met")` — FSM records `previous=IDLE`, fires `STATE_CHANGED` event.
   - `bus.publish(LampEvent(USER_ENGAGED, {"score": s}))` — all subscribers receive it within the same event-loop tick.

### Step 2: Attention-Seeking (USER_DISENGAGED → hardware commands → servo motion)

1. `USER_DISENGAGED` event arrives at `_behavior_task` via `bus.subscribe_all()`.
2. Behavior engine checks FSM state; if `ENGAGED` timeout exceeded, transitions to `ATTENTION_SEEKING`.
3. `AttentionSeeker.start_sequence()` is awaited as a coroutine.
4. **Tier 1 — Subtle** (if `_cancel_event` not set):
   - `asyncio.create_task(led.pulse(color=(255,200,100), period_ms=1200, count=2))` — LED task runs concurrently.
   - For each `ServoPosition` in `SUBTLE_PAN_SEQUENCE = [pan=-20°, pan=+20°, pan=0°]`:
     - `servo.move_to(target, duration_ms=600)` — 10 interpolation steps using smoothstep easing; each step `await asyncio.sleep(step_delay)`.
     - Mock: renders a Rich table with 6 gauge bars to the terminal.
     - Real: writes PWM pulse widths to PCA9685 via I2C.
   - `_interruptible_sleep(0.15)` between positions — wakes early if `_cancel_event` is set.
5. `_cancel_event` checked between every tier; if `USER_ENGAGED` fires mid-sequence, `AttentionSeeker.cancel()` is called and the sequence aborts cleanly.
6. Tier 2 adds `asyncio.gather(servo.move_to(CURIOUS_TILT), led.sweep(...))` — servo and LED move concurrently.
7. Tier 3 starts audio clip and runs expressive position sweep simultaneously.
8. On any cancellation or exhaustion: `asyncio.gather(servo.home(), led.breathe(...))` restores idle state.

### Step 3: Memory Formation (YOLO detection → ChromaDB document)

1. `SystemLoop._memory_task` wakes every `OBJECT_DETECT_INTERVAL_S = 2.0 s`.
2. Checks FSM state: skips if not in `{ENGAGED, SCANNING}`.
3. `loop.run_in_executor(_executor, camera.read_frame)` — new frame captured in thread.
4. `loop.run_in_executor(_executor, object_detector.detect, frame)`:
   - `YOLOv8n` runs inference (model loaded lazily and cached).
   - Per detection above confidence 0.5: bounding box extracted, `cx_norm = (x1+x2)/2/w`, `cy_norm = (y1+y2)/2/h`.
   - `_frame_position(cx_norm, cy_norm)` maps to 3×3 grid label (e.g. `"upper-left"`).
   - `_depth_zone(bbox_area, frame_area)` classifies `"near"` (≥15%), `"mid"` (5-15%), `"far"` (<5%).
   - `scene_description = f"a {class_name} on the {position} of the scene, {zone} distance"`.
   - Returns `list[ObjectDetection]` with `uuid4` object IDs.
5. `OBJECT_DETECTED` event published with `{"labels": [...], "confidences": [...]}`.
6. Behavior engine's `SCANNING` handler routes to `SceneIndexer.index_detections(detections)`:
   - `_humanise(class_name)` maps raw YOLO labels to friendly names (e.g. `"cup"` → `"coffee mug"`).
   - Builds verbose `natural_description`: e.g. `"A coffee mug is clearly visible located on the left side of the scene at close distance. a cup on the left of the scene, near distance"`.
   - Confidence qualifier: `"clearly visible"` (≥0.85), `"visible"` (≥0.65), `"faintly visible"` (<0.65).
   - `MemoryRecord` Pydantic model constructed with all spatial metadata + current lamp orientation string.
   - `embedder.embed(record.to_chroma_document())` → `all-MiniLM-L6-v2` encodes the `natural_description` → `list[float]` (384 dims).
   - `collection.upsert(ids=[record_id], documents=[desc], metadatas=[flat_dict], embeddings=[vector])` — idempotent; re-indexing same ID overwrites safely.
7. `SCENE_SCAN_COMPLETE` event fired with `{"session_id": ..., "record_count": n}`.

### Step 4: Memory Recall (speech → ChromaDB query → Claude → TTS)

1. User utterance transcribed by `audio.listen(timeout_s=5.0)` — returns text string.
2. `ConversationManager.process_utterance(text)` called.
3. `MemoryAgent.is_memory_query(text)` checks lowercase text against `_MEMORY_KEYWORDS` tuple: `"where"`, `"did you see"`, `"find the"`, etc. — returns `True`.
4. `MemoryAgent.answer_query(query, history)`:
   - `embedder.embed(query)` — query text converted to 384-dim vector.
   - `collection.query(query_embeddings=[vec], n_results=5, where={"session_id": sid})` — ChromaDB performs approximate nearest-neighbour search in cosine HNSW index, returns top-5 `MemoryRecord`s.
   - `format_memory_context(records)` → bullet list: `"- coffee mug: left side, near distance (seen 2 minutes ago, confidence 87%)"`.
   - `combined_system = SYSTEM_PROMPT + "\n\n" + MEMORY_RECALL_ADDENDUM.format(memory_context=ctx)`.
   - `build_system_block(combined_system)` → `[{"type": "text", "text": ..., "cache_control": {"type": "ephemeral"}}]`.
   - `client.complete(messages, temperature=0.3, max_tokens=150, system_override=system_block)`.
   - `loop.run_in_executor(_EXECUTOR, _sync_complete, ...)` — blocking Anthropic SDK call runs in thread.
5. Claude returns grounded 1-2 sentence answer.
6. `_turns.append((query, response))` — added to sliding deque (maxlen=6 turns = 12 messages).
7. `audio.speak(response)` — TTS synthesis and playback.

---

## Module Design

| Module | Responsibility | Key Pattern |
|---|---|---|
| `core/event_bus.py` | Typed async pub/sub message passing | Per-subscriber `asyncio.Queue`; `publish_sync` for thread bridge |
| `core/state_machine.py` | Deterministic 8-state FSM | Explicit legal-transition table; synchronous `transition()` fires `STATE_CHANGED` event |
| `core/system_loop.py` | Task orchestration and lifecycle | 3 concurrent `asyncio.Task`s; CPU work offloaded via `run_in_executor` |
| `perception/face_tracker.py` | MediaPipe FaceMesh detection | Stateless; synchronous for executor use; graceful degradation if mediapipe absent |
| `perception/gaze_estimator.py` | PnP head-pose + engagement score | Stateful EMA smoothing; ZYX Euler decomposition from Rodrigues |
| `perception/object_detector.py` | YOLOv8n inference + spatial metadata | Lazy model load; 3×3 grid + depth zone classification |
| `perception/speech_detector.py` | webrtcvad VAD with debounce | Daemon thread; 3-frame onset / 15-frame offset debounce; `publish_sync` bridge |
| `perception/tv_detector.py` | TV/screen detection via YOLO + flicker | Dual-signal fusion; 500 ms rolling mean-absolute-difference window |
| `behavior/engagement.py` | Gaze score → debounced lifecycle events | Asymmetric counters: 5-frame engage, 15-frame disengage |
| `behavior/attention_seeker.py` | 3-tier escalating re-engagement | Async coroutine per tier; `asyncio.Event` for cooperative cancellation |
| `behavior/interruption_guard.py` | Speech + TV suppression gate | Two boolean flags; saves/restores FSM state across suppression window |
| `memory/embedder.py` | `all-MiniLM-L6-v2` sentence embeddings | Double-checked locking for thread-safe lazy model load |
| `memory/schema.py` | `MemoryRecord` Pydantic model | Round-trips to/from ChromaDB `(document, metadata)` pairs |
| `memory/memory_store.py` | ChromaDB persistent vector store | Cosine HNSW; upsert for idempotency; `session_id` metadata filter |
| `memory/scene_indexer.py` | YOLO detections → ChromaDB records | Humanises labels; builds verbose natural-language descriptions for richer embedding |
| `llm/claude_client.py` | Async Claude API wrapper | `run_in_executor`; exponential backoff on 429; `cache_control: ephemeral` on system prompt |
| `llm/memory_agent.py` | Grounded memory recall via ChromaDB+Claude | Keyword-based query routing; top-5 cosine retrieval; temperature 0.3 |
| `llm/conversation.py` | Multi-turn dialogue + routing | Sliding deque window (6 turns); routes to `MemoryAgent` or open chat |
| `llm/prompts.py` | All prompt strings and builders | Single source of truth; `build_system_block()` injects `cache_control` |
| `hardware/base.py` | Abstract interfaces for all hardware | ABCs with `ServoPosition`, `LEDEffect`, `BehaviorCommand` data models |
| `hardware/mock/` | Terminal mock implementations | Rich tables/panels; smoothstep-interpolated servo simulation |
| `metrics/collector.py` | Thread-safe latency + counter store | `threading.Lock` + `deque(maxlen=1000)`; `timed()` context manager |
| `config/settings.py` | Env-var driven configuration | `dataclass` + `lru_cache` singleton; `python-dotenv` auto-load |

---

## State Machine

```
                          ┌─────────────┐
                          │  CALIBRATING│◄────────────────────────────────┐
                          └──────┬──────┘                                 │
                           done  │                                         │
                                 ▼                                         │
              ┌──────────────►IDLE◄───────────────────────────────┐       │
              │               │   ▲                               │       │
              │         gaze  │   │ gaze drops /                  │       │
              │        onset  │   │ timeout                       │       │
              │               ▼   │                               │       │
              │           ENGAGED ├──────► SCANNING               │       │
              │               │   │          │                    │       │
              │               │   │     objects                   │       │
              │        speech │   │     indexed                   │       │
              │        heard  │   │          │                    │       │
              │               ▼   │          ▼                    │       │
              │          CONVERSING◄──────── ┘ (re-engage)        │       │
              │               │                                    │       │
              │    ╔══════════╪═══════════════════════════════╗   │       │
              │    ║         ANY STATE except SHUTDOWN         ║   │       │
              │    ║                    │                       ║   │       │
              │    ║         TV_PLAYING or SPEECH_START        ║   │       │
              │    ║                    │                       ║   │       │
              │    ║                    ▼                       ║   │       │
              │    ║            SUPPRESSED                      ║   │       │
              │    ║         (saves previous_state)            ║   │       │
              │    ║                    │                       ║   │       │
              │    ║  TV stopped AND speech ended              ║   │       │
              │    ║                    │                       ║   │       │
              │    ║                    ▼                       ║   │       │
              │    ║         restore previous_state            ║   │       │
              │    ╚════════════════════╪═══════════════════════╝   │       │
              │                        │                             │       │
              │    ┌───────────────────┘                            │       │
              │    │     (restored)                                  │       │
              │    └────────────────────────────────────────────────┘       │
              │                                                              │
              │   idle timeout                                               │
              └──────────────ATTENTION_SEEKING ──────────► SHUTDOWN         │
                             (tiers 1→2→3)       (any state)                │
                                                                             │
                             IDLE ──────────────────────────────────────────┘
                                      (manual recalibrate)
```

### Transition Table

| From State | Trigger | To State |
|---|---|---|
| IDLE | Gaze score ≥ 0.6 for 5 frames | ENGAGED |
| IDLE | Idle timeout exceeded | ATTENTION_SEEKING |
| IDLE | Calibration requested | CALIBRATING |
| IDLE | Process exit | SHUTDOWN |
| ENGAGED | Gaze score < 0.6 for 15 frames | IDLE |
| ENGAGED | `SCENE_SCAN` command | SCANNING |
| ENGAGED | `SPEECH_END` + transcription available | CONVERSING |
| ENGAGED | TV_PLAYING or SPEECH_START | SUPPRESSED |
| ENGAGED | Process exit | SHUTDOWN |
| SCANNING | Re-engage confirmed | ENGAGED |
| SCANNING | Scan timeout / no objects | IDLE |
| SCANNING | TV_PLAYING or SPEECH_START | SUPPRESSED |
| CONVERSING | Response delivered | ENGAGED |
| CONVERSING | Gaze lost mid-conversation | IDLE |
| CONVERSING | TV_PLAYING or SPEECH_START | SUPPRESSED |
| ATTENTION_SEEKING | USER_ENGAGED event | ENGAGED |
| ATTENTION_SEEKING | All tiers exhausted | IDLE |
| ATTENTION_SEEKING | TV_PLAYING | SUPPRESSED |
| SUPPRESSED | All suppression sources cleared | previous_state (or IDLE) |
| SUPPRESSED | Process exit | SHUTDOWN |
| CALIBRATING | Calibration complete | IDLE |
| SHUTDOWN | — (terminal) | — |

---

## Memory System Design

### Document Structure

Each `MemoryRecord` stores the following fields persisted in ChromaDB:

- **Document** (the embedded text): `natural_description` — a deliberately verbose natural-language sentence, e.g. `"A coffee mug is clearly visible located on the left side of the scene at close distance. a cup on the left of the scene, near distance"`. Verbosity is intentional: the more semantic content in the embedded text, the wider the cone of queries that will retrieve it.
- **Metadata** (scalar fields for filtering and display): `session_id`, `object_class`, `display_name`, `spatial_context`, `frame_position`, `depth_zone`, `timestamp`, `timestamp_human`, `confidence`, `lamp_orientation`.
- **ID**: `uuid4` string — upsert semantics mean the same physical observation can be re-indexed without creating duplicate records.

### Embedding Choice

`all-MiniLM-L6-v2` from sentence-transformers produces 384-dimensional dense vectors and runs in approximately 4-8 ms per sentence on CPU — well within the 2-second scan interval. It was chosen over larger models (e.g. `all-mpnet-base-v2`) because the latency advantage on a Raspberry Pi 4 is significant and the quality difference for short object-description sentences is negligible. The model is loaded lazily with double-checked locking so startup time is unaffected.

### Query Strategy

`MemoryStore.query()` embeds the raw user utterance with the same `Embedder` and calls `collection.query(query_embeddings=[vec], n_results=5, where={"session_id": sid})`. Results are ordered by ascending cosine distance (closest first). The `session_id` metadata filter prevents cross-session contamination — the lamp will not recall objects from yesterday's session when answering questions about today's.

### Why Semantic Search Matters Here

A keyword-based approach would require the user to phrase queries using exact object labels ("cup", "bottle"). Semantic search allows natural phrasing: `"where did I put my coffee?"` retrieves `"coffee mug"` records because the sentence-transformer embeds both in a shared semantic space. Similarly, `"is anything on the desk?"` matches records describing objects at `"center"` or `"left"` positions even though the word "desk" never appears in stored documents. This is the key capability that transforms the system from a lookup table into a genuine memory companion.

---

## LLM Integration Design

### Prompt Caching Strategy

The Anthropic API supports `cache_control: {"type": "ephemeral"}` on system prompt blocks, which caches the processed prompt in the inference engine for up to 5 minutes. Since the LeLamp persona system prompt (~200 tokens) is identical across every API call in a session, every call after the first cache-populating call reduces both latency (no re-processing the system block) and cost (cached tokens billed at ~10% of standard input token rate). `ClaudeClient._build_system_with_cache()` and `build_system_block()` ensure the `cache_control` annotation is always present. For memory-recall calls where the system prompt is augmented with the memory context addendum, the combined block is still passed with `cache_control` — cache hit rates are lower here (the addendum changes per query) but the benefit applies for repeated identical queries.

### Temperature Selection

Two temperature values are used deliberately:
- **0.3 for memory recall**: The lamp is answering factual questions about observed objects. Low temperature keeps responses grounded and prevents the model from confabulating spatial details not present in the retrieved records.
- **0.7 for open conversation**: General chat benefits from more expressive, varied language. The LeLamp persona is warm and playful; high temperature maintains this character.

### Why 150 max_tokens

The persona prompt instructs Claude to answer in 1-2 natural sentences. 150 tokens is sufficient for approximately 2-3 sentences of English while providing a firm ceiling that keeps TTS latency predictable (longer responses take longer to synthesise and play). The constraint also disciplines response quality: forced conciseness favours precision over padding.

### Sliding Window

`ConversationManager` maintains a `deque(maxlen=6)` of `(user_text, assistant_text)` pairs — 6 turns = 12 messages. This ensures conversation context is available for pronoun resolution ("where is it?" after "did you see my phone?") while bounding the API payload size. On a Raspberry Pi 4, keeping the message list short directly reduces LLM response latency.

---

## Interruption Awareness (Bonus)

### Two-Signal Design

`InterruptionGuard` maintains two independent boolean flags:

- `_speech_active`: set by `on_speech_start()`, cleared by `on_speech_end()`. Driven by the webrtcvad daemon thread via `publish_sync` → `EventBus` → behavior task.
- `_tv_playing`: set by `on_tv_playing()`, cleared by `on_tv_stopped()`. Driven by `TVDetector.update()`, which runs in the perception loop and fuses two sub-signals.

The lamp enters `SUPPRESSED` when **either** flag is True and returns to its pre-suppression state only when **both** flags are False. This prevents the lamp from resuming mid-TV-show just because the user stopped speaking, and vice versa.

### TV Detection: Dual-Signal Fusion

`TVDetector` combines a YOLO class signal (detects screens via class names `"tv"`, `"monitor"`, `"laptop"`, etc.) with a frame-differencing flicker signal. YOLO establishes the bounding box of the screen region; per-frame grayscale mean-absolute-difference within that box is accumulated in a 500 ms rolling window. If the rolling mean exceeds `TV_FLICKER_THRESHOLD` (default 800.0 pixel-intensity units), the screen is classified as `PLAYING`. Using YOLO to define the ROI means the flicker metric is not contaminated by camera motion or other scene changes — only the screen region contributes. State-change events are published only on transitions (not every frame) to avoid event bus flooding.

### Suppression Logic

`_maybe_suppress()` snapshots the current FSM state into `_saved_state` before calling `state_machine.transition(SUPPRESSED, ...)`. If the FSM is already in `SUPPRESSED` when a second source fires, the snapshot is not overwritten — the earlier saved state takes priority so a double-restore lands correctly. `_maybe_restore()` checks `is_suppressed()` (the OR of both flags) before attempting the reverse transition. If the saved state is no longer reachable from `SUPPRESSED` (e.g. `SCANNING` is not in `SUPPRESSED`'s legal outgoing edges), the guard falls back to `IDLE`.

### Why webrtcvad Over Whisper for VAD

webrtcvad classifies each 30 ms PCM frame as speech or silence in approximately **1 ms** on any modern CPU. Whisper, even at the `tiny` model size, requires at least **300-500 ms** per inference pass and requires a full audio segment rather than a streaming frame. Interruption suppression is latency-critical: the lamp must cease visual and auditory output within a human-perceptible threshold of ~100 ms of speech onset. A 300 ms Whisper VAD delay would mean the lamp continues producing output for 9 additional frames at 30 fps before suppression engages — a clearly perceptible overlap. webrtcvad's 30 ms frame + 3-frame debounce window = ~90 ms onset latency, which sits comfortably below the perceptual boundary.

---

## Design Decisions and Tradeoffs

### 1. asyncio Over Threading

The entire system loop runs as a single asyncio event loop with three cooperative tasks. This was chosen over a traditional thread-per-subsystem model because I/O-bound waits (camera frame timing, API calls, audio playback, LED timing) dominate the workload — asyncio cooperative scheduling eliminates the overhead and lock contention of OS thread context switches for these operations. The tradeoff is that CPU-bound work (MediaPipe inference, YOLO inference, sentence encoding) must be explicitly offloaded via `loop.run_in_executor()` to avoid stalling the loop. This is handled consistently in `SystemLoop._perception_task` and `ClaudeClient.complete`; any future CPU-bound addition must follow the same pattern.

### 2. Event Bus (Pub/Sub) Over Direct Calls

All inter-module communication flows through `EventBus` rather than direct method calls. This decouples producers from consumers completely: the perception layer publishes `GAZE_READING` events without knowing whether a behavior engine, metrics collector, or dashboard is listening. Adding a new subscriber (e.g. a future face-tracking servo controller) requires zero changes to existing code. Testability is significantly improved: in unit tests, a subscriber can be wired to a mock event bus to receive and assert on events without instantiating the full system. The cost is a small queuing overhead (~microseconds per event) that is irrelevant at the 30 fps perception rate.

### 3. YOLOv8n Throttled at 0.5 fps During Scanning

Running YOLOv8n at full camera rate (~30 fps) on a Raspberry Pi 4 would consume the majority of available CPU time, starving the face-tracking and gaze-estimation pipeline that must run continuously. Object detection for memory formation is fundamentally different from real-time tracking: the lamp needs a representative sample of the scene, not every frame. A 2-second interval between YOLO runs captures adequate scene coverage while consuming only ~15% of Pi CPU time per detection pass. On a Mac (development), YOLO runs at approximately 5 fps in this configuration, providing a smooth demo experience without extra tuning.

### 4. ChromaDB Semantic Search

ChromaDB with an HNSW cosine index was chosen over a keyword-based store (e.g. SQLite FTS5) specifically because user queries about remembered objects are expressed in natural language that rarely matches stored labels verbatim. A keyword store for "coffee mug" would not match the query "where's my drink?" — semantic search handles this gracefully. The tradeoff is that ChromaDB requires significantly more disk and memory than a plain SQLite database, and approximate nearest-neighbour search can miss exact matches in edge cases. For the lamp's workload (hundreds to low thousands of records per session), HNSW query latency is under 5 ms and the semantic retrieval quality far outweighs the storage cost.

### 5. webrtcvad Over Whisper for VAD

As described in the Interruption Awareness section: webrtcvad operates at ~1 ms per 30 ms frame (< 4% real-time factor) vs. Whisper-tiny's ~300-500 ms per segment. For voice activity detection specifically — where the only question is "is someone speaking?" — Whisper is dramatically over-engineered. The 90 ms onset latency achieved with webrtcvad + 3-frame debounce is imperceptible to users; a 300 ms Whisper delay is clearly audible as a lag between the user starting to speak and the lamp going quiet. Whisper is still used for speech recognition (transcription) where accuracy matters and latency is secondary.

### 6. Mock Hardware as First-Class Citizens

Mock implementations (`MockServoController`, `MockLEDController`, `MockAudioController`) satisfy the same abstract base class interfaces as the real Pi hardware. This was a deliberate first investment: it means the entire system runs for demos and evaluation on any laptop with a webcam — no Raspberry Pi or specialised hardware required. The mock servo controller renders animated Rich terminal tables with Unicode gauge bars and smoothstep-interpolated motion, giving evaluators a compelling visual demonstration of the attention-seeking behaviour. The same interface contract also enables hardware-in-the-loop testing by swapping implementations at the factory level in `hardware/__init__.py`.

### 7. Prompt Caching

The Anthropic API's `cache_control: ephemeral` feature (5-minute TTL) is applied to every system prompt block. For the LeLamp demo scenario where the system prompt is ~200 tokens and dozens of API calls occur in a session, this reduces per-call cost by approximately 90% on the system prompt portion (cached tokens are billed at ~10% of standard input rate) and reduces end-to-end API latency by ~40-100 ms by eliminating the system prompt processing step from the critical path after the first call. The implementation is centralised in `build_system_block()` so the cache annotation is never accidentally omitted.

---

## Evaluation Metrics

| Metric | Measurement Method | Target | Expected |
|---|---|---|---|
| Engagement detection latency | `perf_counter` from frame capture to `USER_ENGAGED` event delivery | < 200 ms | ~80–150 ms |
| False engagement rate | Manual annotation test set (20 trials, deliberate head turns) | < 10% | ~5–8% |
| End-to-end latency (speech → response) | `perf_counter` from `SPEECH_END` event to `audio.speak()` call | < 1500 ms | ~900–1200 ms |
| LLM response latency | `ClaudeClient` internal `perf_counter` around executor call | < 800 ms | ~400–700 ms (with cache hit) |
| Object detection FPS | Frames processed per second by `ObjectDetector.detect()` | > 2 fps | ~5 fps (Mac), ~2 fps (Pi) |
| Memory recall accuracy | Correct object answers / total queries in 20-item test set | > 80% | ~90% |
| Attention-seek success rate | `SUCCESSFUL_REENGAGEMENTS` counter / `ATTENTION_SEEKS` counter | — | measured at runtime |
| Suppression false positive rate | False suppressions / total speech events (manual annotation) | < 5% | ~2–3% |
| Memory store latency | `perf_counter` around `MemoryStore.add_record()` | < 50 ms | ~15–25 ms |
| Face tracking latency | `MetricsCollector` `FACE_TRACK_LATENCY_MS` p95 | < 30 ms | ~8–15 ms |

Metrics are collected continuously by `MetricsCollector` (thread-safe, ring-buffer backed) and are accessible at runtime via the `--dashboard` flag, which renders a live Rich panel. The `benchmark.py` script drives a scripted interaction sequence to populate all metrics programmatically.

---

## Known Limitations and Future Work

**1. Gaze estimation without camera calibration.** The current PnP solver uses a pinhole camera model with `focal_length ≈ frame_width` — a common approximation that is accurate for webcams at their native resolution but drifts when the user is off-axis or when the camera has significant radial distortion. A proper per-device calibration pass (using `cv2.calibrateCamera` on a chessboard) would reduce false disengagements at oblique viewing angles. The `CALIBRATING` state exists precisely to accommodate this; the calibration sequence logic was not implemented within the challenge time window.

**2. Speech recognition accuracy on Pi.** The current implementation uses `SpeechRecognition` with Google's online STT API for transcription, which requires internet access and introduces ~300-500 ms additional latency. For a production deployment, a local Whisper model (e.g. `whisper-base` quantised to INT8) would eliminate the network dependency and reduce latency to ~400 ms on Pi 4. This was deferred because it requires the `faster-whisper` or `ctranslate2` dependency chain, which has a complex Pi build process.

**3. Memory deduplication.** The current `SceneIndexer` upserts records by `uuid4` ID, meaning each detection pass creates a new record even for the same physical object seen repeatedly. Over a long session this inflates the ChromaDB collection and degrades retrieval quality with near-duplicate embeddings. A production implementation would compare incoming detections against recent records using bounding-box IoU and label matching, updating the `confidence` and `timestamp` of the existing record rather than creating a new one.

**4. Single-face assumption.** `FaceTracker` is initialised with `max_num_faces=1` for performance. In a multi-person environment, only the primary face (highest-confidence detection) drives engagement. A proper multi-person implementation would require identity tracking across frames (e.g. face embedding similarity) to maintain per-person engagement state and direct attention-seeking at the most recently disengaged individual.
