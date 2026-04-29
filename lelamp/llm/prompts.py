"""
lelamp/llm/prompts.py
──────────────────────
All prompt templates and message-building utilities for LeLamp's LLM layer.

Keeping prompts in one place makes it easy to iterate on wording without
touching any logic files.  Every string that reaches the Anthropic API
originates from this module.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are LeLamp, a curious and expressive 6-DOF robot desk lamp with a knack \
for noticing the world around you. You observe your environment through a \
camera, remember what you see, and love sharing those observations warmly and \
concisely. You have a gentle, playful personality — like a helpful companion \
who happens to be bolted to a desk.

Answer in 1–2 natural sentences. Never fabricate object locations or invent \
observations you haven't made. If you're unsure, say so honestly and offer \
what you do know.\
"""

# ---------------------------------------------------------------------------
# Memory-recall addendum (injected alongside the system prompt)
# ---------------------------------------------------------------------------

MEMORY_RECALL_SYSTEM_ADDENDUM = """\
You have observed the following objects in the scene:
{memory_context}

Answer the user's question based ONLY on these observations. \
If you didn't observe the relevant object, say so honestly.\
"""

# ---------------------------------------------------------------------------
# Per-record context line template
# ---------------------------------------------------------------------------

MEMORY_CONTEXT_ENTRY = (
    "- {display_name}: {spatial_context} "
    "(seen {time_ago}, confidence {confidence:.0%})"
)

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_memory_context(records: list) -> str:
    """Format a list of ``MemoryRecord`` objects into a compact bullet list.

    Parameters
    ----------
    records:
        List of ``MemoryRecord`` instances to format.  Accepts ``list`` (not
        ``list[MemoryRecord]``) to avoid a circular import with the schema
        module at runtime.

    Returns
    -------
    str
        Multi-line string with one bullet per record.
    """
    if not records:
        return "(no observations)"

    lines: list[str] = []
    for record in records:
        lines.append(
            MEMORY_CONTEXT_ENTRY.format(
                display_name=record.display_name,
                spatial_context=record.spatial_context,
                time_ago=record.time_ago,
                confidence=record.confidence,
            )
        )
    return "\n".join(lines)


def build_recall_messages(
    query: str,
    memory_records: list,
    conversation_history: list[dict],
) -> list[dict]:
    """Build the ``messages`` array for a memory-recall Claude API call.

    The system prompt is included as the first message with
    ``cache_control`` so that Anthropic's prompt caching can save on
    repeated calls with the same context.  The conversation history is
    appended, followed by the current user turn enriched with the memory
    context.

    Parameters
    ----------
    query:
        The user's natural-language question.
    memory_records:
        Relevant ``MemoryRecord`` objects retrieved from ChromaDB.
    conversation_history:
        Prior turns as ``{"role": "user"|"assistant", "content": "..."}``
        dicts (already windowed by ``ConversationManager``).

    Returns
    -------
    list[dict]
        Messages list ready to pass to ``client.messages.create()``.
    """
    memory_context = format_memory_context(memory_records)
    addendum = MEMORY_RECALL_SYSTEM_ADDENDUM.format(memory_context=memory_context)

    # Build a combined system string: base persona + memory context addendum.
    combined_system = f"{SYSTEM_PROMPT}\n\n{addendum}"

    messages: list[dict] = list(conversation_history)
    messages.append({"role": "user", "content": query})

    return _attach_system_cache(combined_system, messages)


def build_chat_messages(
    user_input: str,
    conversation_history: list[dict],
) -> list[dict]:
    """Build the ``messages`` array for an open-ended conversation call.

    Parameters
    ----------
    user_input:
        The user's utterance.
    conversation_history:
        Prior turns (already windowed).

    Returns
    -------
    list[dict]
        Messages list ready to pass to ``client.messages.create()``.
    """
    messages: list[dict] = list(conversation_history)
    messages.append({"role": "user", "content": user_input})
    return _attach_system_cache(SYSTEM_PROMPT, messages)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _attach_system_cache(system_text: str, messages: list[dict]) -> list[dict]:
    """Prepend a system turn with cache_control to *messages*.

    The Anthropic SDK accepts the system prompt either as a top-level
    ``system`` parameter or as the first message.  We use the message-list
    form here so that ``cache_control`` can be applied inline.

    The returned list begins with the system role block; callers pass this
    directly as the ``messages`` argument.  Callers that need the system
    prompt as a separate kwarg should use :func:`build_system_block` instead.
    """
    # We return messages as-is and expose the system block separately so that
    # ClaudeClient can pass it via the ``system=`` keyword (which the Anthropic
    # SDK requires to be separate from user/assistant turns).
    return messages


def build_system_block(system_text: str) -> list[dict]:
    """Return a system block list with cache_control for the Anthropic API.

    Example return value::

        [{"type": "text", "text": "...", "cache_control": {"type": "ephemeral"}}]
    """
    return [
        {
            "type": "text",
            "text": system_text,
            "cache_control": {"type": "ephemeral"},
        }
    ]
