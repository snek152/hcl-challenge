"""
tests/unit/test_prompts.py
───────────────────────────
Unit tests for :mod:`lelamp.llm.prompts`.

All functions are pure (no I/O, no external dependencies), so tests are
straightforward input-output checks.
"""

from __future__ import annotations

import time
import uuid
import pytest

from lelamp.llm.prompts import (
    format_memory_context,
    build_recall_messages,
    build_chat_messages,
    build_system_block,
    SYSTEM_PROMPT,
)
from lelamp.memory.schema import MemoryRecord
from tests.fixtures.mock_detections import make_memory_record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(
    display_name: str,
    spatial_context: str = "left side, mid distance",
    confidence: float = 0.9,
    timestamp_offset: float = 0.0,
) -> MemoryRecord:
    ts = time.time() - timestamp_offset
    return MemoryRecord(
        record_id=str(uuid.uuid4()),
        session_id="test-session",
        object_class="cup",
        display_name=display_name,
        natural_description=f"A {display_name} is visible.",
        spatial_context=spatial_context,
        frame_position="left",
        depth_zone="mid",
        timestamp=ts,
        timestamp_human=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)),
        confidence=confidence,
        lamp_orientation="pan=0°, tilt=0°",
    )


# ---------------------------------------------------------------------------
# format_memory_context
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_format_memory_context_empty_list() -> None:
    """An empty record list must yield the 'no observations' placeholder."""
    result = format_memory_context([])
    assert "(no observations)" in result


@pytest.mark.unit
def test_format_memory_context_three_records_all_present() -> None:
    """All three records' display names must appear in the formatted output."""
    records = [
        _make_record("coffee mug"),
        _make_record("laptop computer"),
        _make_record("water bottle"),
    ]
    result = format_memory_context(records)

    assert "coffee mug" in result
    assert "laptop computer" in result
    assert "water bottle" in result


@pytest.mark.unit
def test_format_memory_context_includes_spatial_context() -> None:
    """The spatial context of each record must appear in the formatted output."""
    record = _make_record("book", spatial_context="right side, far distance")
    result = format_memory_context([record])

    assert "right side, far distance" in result


@pytest.mark.unit
def test_format_memory_context_includes_confidence_percentage() -> None:
    """Confidence must be rendered as a percentage in the output."""
    record = _make_record("phone", confidence=0.75)
    result = format_memory_context([record])

    assert "75%" in result


@pytest.mark.unit
def test_format_memory_context_one_line_per_record() -> None:
    """Each record produces exactly one bullet line."""
    n = 4
    records = [_make_record(f"item-{i}") for i in range(n)]
    result = format_memory_context(records)

    lines = [ln for ln in result.splitlines() if ln.strip()]
    assert len(lines) == n


# ---------------------------------------------------------------------------
# build_recall_messages
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_build_recall_messages_returns_list_of_dicts() -> None:
    """build_recall_messages() must return a non-empty list of dicts."""
    messages = build_recall_messages(
        query="Where is the cup?",
        memory_records=[make_memory_record()],
        conversation_history=[],
    )
    assert isinstance(messages, list)
    assert len(messages) >= 1
    for msg in messages:
        assert isinstance(msg, dict)


@pytest.mark.unit
def test_build_recall_messages_last_message_is_user_query() -> None:
    """The final message in the list must be the user's query."""
    query = "Have you seen my keys?"
    messages = build_recall_messages(
        query=query,
        memory_records=[],
        conversation_history=[],
    )
    last = messages[-1]
    assert last["role"] == "user"
    assert last["content"] == query


@pytest.mark.unit
def test_build_recall_messages_includes_conversation_history() -> None:
    """Prior conversation turns must appear before the new user query."""
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    messages = build_recall_messages(
        query="New question",
        memory_records=[],
        conversation_history=history,
    )
    # History turns must be present
    contents = [m["content"] for m in messages]
    assert "Hello" in contents
    assert "Hi there!" in contents


# ---------------------------------------------------------------------------
# build_chat_messages
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_build_chat_messages_appends_user_turn() -> None:
    """The user's input must appear as the last message."""
    messages = build_chat_messages(
        user_input="What can you see?",
        conversation_history=[],
    )
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "What can you see?"


@pytest.mark.unit
def test_build_chat_messages_includes_prior_history() -> None:
    """Conversation history must be prepended before the new user turn."""
    history = [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "response 1"},
    ]
    messages = build_chat_messages(
        user_input="turn 2",
        conversation_history=history,
    )
    assert messages[0]["content"] == "turn 1"
    assert messages[-1]["content"] == "turn 2"


@pytest.mark.unit
def test_build_chat_messages_empty_history() -> None:
    """With an empty history only the user turn should appear."""
    messages = build_chat_messages(
        user_input="Just one message",
        conversation_history=[],
    )
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


# ---------------------------------------------------------------------------
# build_system_block / cache_control
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_build_system_block_has_cache_control() -> None:
    """The system block returned must contain a ``cache_control`` key."""
    block = build_system_block(SYSTEM_PROMPT)

    assert isinstance(block, list)
    assert len(block) == 1
    entry = block[0]
    assert "cache_control" in entry
    assert entry["cache_control"] == {"type": "ephemeral"}


@pytest.mark.unit
def test_build_system_block_contains_system_text() -> None:
    """The provided system text must appear verbatim in the block."""
    text = "You are a helpful robot lamp."
    block = build_system_block(text)

    assert block[0]["text"] == text
    assert block[0]["type"] == "text"


# ---------------------------------------------------------------------------
# History truncation (via ConversationManager window)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_long_history_is_not_truncated_by_build_functions() -> None:
    """build_chat_messages is a dumb formatter — it does not truncate.

    Truncation is the responsibility of ConversationManager. This test
    verifies that all history items passed in are preserved.
    """
    history = []
    for i in range(20):
        history.append({"role": "user", "content": f"msg {i}"})
        history.append({"role": "assistant", "content": f"reply {i}"})

    messages = build_chat_messages("final", history)

    # All 40 history messages + 1 new user turn must be present
    assert len(messages) == 41
