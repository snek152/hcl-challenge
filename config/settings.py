"""
config/settings.py
──────────────────
Central configuration for the LeLamp project.

All settings are loaded from environment variables (with sensible defaults).
A .env file in the project root is loaded automatically via python-dotenv.

Usage
-----
    from config.settings import get_settings

    cfg = get_settings()
    print(cfg.HARDWARE_MODE)
"""

from __future__ import annotations

import os
import uuid
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file).
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

logger = logging.getLogger(__name__)


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Config: %s=%r is not an integer; using default %d", key, raw, default)
        return default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Config: %s=%r is not a float; using default %f", key, raw, default)
        return default


def _env_required(key: str) -> str:
    value = os.environ.get(key, "")
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Add it to your .env file or export it before running."
        )
    return value


@dataclass
class Settings:
    # ── Runtime mode ──────────────────────────────────────────────────────────
    HARDWARE_MODE: Literal["mock", "real"] = field(
        default_factory=lambda: _env_str("HARDWARE_MODE", "mock")  # type: ignore[return-value]
    )

    # ── LLM / Anthropic ───────────────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = field(default_factory=lambda: _env_required("ANTHROPIC_API_KEY"))

    # ── Camera ────────────────────────────────────────────────────────────────
    CAMERA_INDEX: int = field(default_factory=lambda: _env_int("CAMERA_INDEX", 0))
    CAMERA_WIDTH: int = field(default_factory=lambda: _env_int("CAMERA_WIDTH", 640))
    CAMERA_HEIGHT: int = field(default_factory=lambda: _env_int("CAMERA_HEIGHT", 480))
    CAMERA_FPS: int = field(default_factory=lambda: _env_int("CAMERA_FPS", 30))

    # ── Engagement detection ───────────────────────────────────────────────────
    ENGAGEMENT_THRESHOLD: float = field(
        default_factory=lambda: _env_float("ENGAGEMENT_THRESHOLD", 0.6)
    )
    ENGAGEMENT_DEBOUNCE_FRAMES: int = field(
        default_factory=lambda: _env_int("ENGAGEMENT_DEBOUNCE_FRAMES", 5)
    )
    DISENGAGEMENT_DEBOUNCE_FRAMES: int = field(
        default_factory=lambda: _env_int("DISENGAGEMENT_DEBOUNCE_FRAMES", 15)
    )

    # ── Behavior timing ───────────────────────────────────────────────────────
    ATTENTION_SEEK_TIMEOUT_S: float = field(
        default_factory=lambda: _env_float("ATTENTION_SEEK_TIMEOUT_S", 5.0)
    )
    SCAN_INTERVAL_S: float = field(
        default_factory=lambda: _env_float("SCAN_INTERVAL_S", 30.0)
    )
    OBJECT_DETECT_INTERVAL_S: float = field(
        default_factory=lambda: _env_float("OBJECT_DETECT_INTERVAL_S", 2.0)
    )

    # ── YOLO object detection ─────────────────────────────────────────────────
    YOLO_MODEL: str = field(default_factory=lambda: _env_str("YOLO_MODEL", "yolov8n.pt"))
    YOLO_CONFIDENCE: float = field(
        default_factory=lambda: _env_float("YOLO_CONFIDENCE", 0.5)
    )

    # ── Vector memory (ChromaDB) ───────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = field(
        default_factory=lambda: _env_str("CHROMA_PERSIST_DIR", "./data/chromadb")
    )
    CHROMA_COLLECTION: str = field(
        default_factory=lambda: _env_str("CHROMA_COLLECTION", "scene_memory")
    )
    EMBED_MODEL: str = field(
        default_factory=lambda: _env_str("EMBED_MODEL", "all-MiniLM-L6-v2")
    )
    MEMORY_TOP_K: int = field(default_factory=lambda: _env_int("MEMORY_TOP_K", 5))

    # ── LLM generation ────────────────────────────────────────────────────────
    LLM_MODEL: str = field(
        default_factory=lambda: _env_str("LLM_MODEL", "claude-sonnet-4-6")
    )
    LLM_TEMPERATURE_RECALL: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE_RECALL", 0.3)
    )
    LLM_TEMPERATURE_CHAT: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE_CHAT", 0.7)
    )
    LLM_MAX_TOKENS: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 150))
    CONVERSATION_WINDOW: int = field(
        default_factory=lambda: _env_int("CONVERSATION_WINDOW", 6)
    )

    # ── Voice activity detection ───────────────────────────────────────────────
    VAD_AGGRESSIVENESS: int = field(
        default_factory=lambda: _env_int("VAD_AGGRESSIVENESS", 2)
    )

    # ── TV flicker suppression ────────────────────────────────────────────────
    TV_FLICKER_THRESHOLD: float = field(
        default_factory=lambda: _env_float("TV_FLICKER_THRESHOLD", 800.0)
    )

    # ── Observability ─────────────────────────────────────────────────────────
    METRICS_FLUSH_INTERVAL_S: float = field(
        default_factory=lambda: _env_float("METRICS_FLUSH_INTERVAL_S", 30.0)
    )
    LOG_LEVEL: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO"))

    # ── Session identity ──────────────────────────────────────────────────────
    SESSION_ID: str = field(default_factory=lambda: str(uuid.uuid4()))

    # ── Post-init validation ──────────────────────────────────────────────────
    def __post_init__(self) -> None:
        if self.HARDWARE_MODE not in ("mock", "real"):
            raise ValueError(
                f"HARDWARE_MODE must be 'mock' or 'real', got {self.HARDWARE_MODE!r}"
            )
        if not 0 <= self.VAD_AGGRESSIVENESS <= 3:
            raise ValueError(
                f"VAD_AGGRESSIVENESS must be 0-3, got {self.VAD_AGGRESSIVENESS}"
            )
        if not 0.0 <= self.YOLO_CONFIDENCE <= 1.0:
            raise ValueError(
                f"YOLO_CONFIDENCE must be in [0, 1], got {self.YOLO_CONFIDENCE}"
            )
        logging.basicConfig(level=getattr(logging, self.LOG_LEVEL.upper(), logging.INFO))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the application-wide Settings singleton.

    The instance is constructed once and cached for the process lifetime.
    Call ``get_settings.cache_clear()`` in tests to force re-evaluation.
    """
    return Settings()
