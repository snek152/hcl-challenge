"""
lelamp/llm/memory_agent.py
───────────────────────────
Handles memory-recall queries: retrieves relevant ``MemoryRecord`` objects
from ChromaDB and asks Claude to answer using only those observations.

Separating this from ``ConversationManager`` keeps the two concerns clean:
``MemoryAgent`` owns "does this query touch the scene?" and "what did I see?",
while ``ConversationManager`` owns the turn-by-turn dialogue window.
"""

from __future__ import annotations

import logging

from lelamp.llm.claude_client import ClaudeClient
from lelamp.llm.prompts import (
    MEMORY_RECALL_SYSTEM_ADDENDUM,
    SYSTEM_PROMPT,
    build_recall_messages,
    build_system_block,
    format_memory_context,
)
from lelamp.memory.memory_store import MemoryStore

logger = logging.getLogger(__name__)

# Keywords that signal the user is asking about something LeLamp has observed.
_MEMORY_KEYWORDS: tuple[str, ...] = (
    "where",
    "did you see",
    "have you seen",
    "what's near",
    "what is near",
    "location of",
    "find the",
    "is there a",
    "can you see",
    "do you see",
    "spot a",
    "spot the",
    "nearby",
    "around here",
    "in the scene",
)

_NO_OBSERVATIONS_REPLY = "I haven't observed anything matching that yet."


class MemoryAgent:
    """Answers natural-language queries about observed objects.

    Parameters
    ----------
    memory_store:
        ``MemoryStore`` instance to query for relevant records.
    claude_client:
        ``ClaudeClient`` used to generate natural-language answers.
    session_id:
        Current observation session — queries are scoped to this session so
        the lamp doesn't confuse objects seen in earlier sessions.
    top_k:
        Number of ChromaDB nearest-neighbour results to retrieve per query.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        claude_client: ClaudeClient,
        session_id: str,
        top_k: int = 5,
    ) -> None:
        self._store = memory_store
        self._client = claude_client
        self._session_id = session_id
        self._top_k = top_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def answer_query(
        self,
        query: str,
        conversation_history: list[dict],
    ) -> str:
        """Retrieve relevant memories and produce a grounded answer.

        Steps
        -----
        1. Query ChromaDB for the top-k records most semantically similar to
           *query*, filtered to the current ``session_id``.
        2. If no records are found return a polite "haven't observed" reply.
        3. Build the messages list with embedded memory context.
        4. Call Claude at low temperature (0.3) for factual precision.
        5. Return the response string.

        Parameters
        ----------
        query:
            The user's natural-language question.
        conversation_history:
            Recent turns as ``{"role": ..., "content": ...}`` dicts.

        Returns
        -------
        str
            Claude's grounded answer or the no-observations fallback.
        """
        records = self._store.query(
            query_text=query,
            n_results=self._top_k,
            session_id=self._session_id,
        )

        if not records:
            logger.debug(
                "MemoryAgent: no records for query %r in session '%s'",
                query,
                self._session_id,
            )
            return _NO_OBSERVATIONS_REPLY

        logger.debug(
            "MemoryAgent: %d records retrieved for query %r",
            len(records),
            query,
        )

        # Build the recall system prompt (persona + memory context addendum).
        memory_context = format_memory_context(records)
        addendum = MEMORY_RECALL_SYSTEM_ADDENDUM.format(memory_context=memory_context)
        combined_system = f"{SYSTEM_PROMPT}\n\n{addendum}"
        system_block = build_system_block(combined_system)

        messages = build_recall_messages(query, records, conversation_history)

        response = await self._client.complete(
            messages=messages,
            temperature=0.3,
            use_cache=True,
            system_override=system_block,
        )

        # If the client returned the generic fallback, log it so we know the
        # API call failed rather than that there was no memory.
        if not response:
            logger.warning("MemoryAgent: empty response from Claude for query %r", query)
            return _NO_OBSERVATIONS_REPLY

        return response

    def is_memory_query(self, text: str) -> bool:
        """Heuristic check: does *text* appear to be asking about scene observations?

        Uses a keyword/phrase match against a curated list of expressions that
        typically indicate the user wants location or presence information about
        something the lamp may have observed.

        Parameters
        ----------
        text:
            The user's utterance (case-insensitive matching is applied).

        Returns
        -------
        bool
            ``True`` if the text likely requires a memory lookup.
        """
        lower = text.lower()
        return any(kw in lower for kw in _MEMORY_KEYWORDS)
