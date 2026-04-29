"""
lelamp/llm/conversation.py
───────────────────────────
Multi-turn conversation manager for LeLamp.

Responsibilities
----------------
- Route each user utterance to either the ``MemoryAgent`` (for scene queries)
  or directly to ``ClaudeClient`` (for open-ended chat).
- Maintain a sliding window of conversation history so older turns are pruned
  once the window is full, keeping API payloads small and latency low.
- Expose ``get_history()`` for other layers that need to pass context turns
  (e.g. a voice pipeline logging or a display layer).
"""

from __future__ import annotations

import logging
from collections import deque

from lelamp.llm.claude_client import ClaudeClient
from lelamp.llm.memory_agent import MemoryAgent
from lelamp.llm.prompts import build_chat_messages

logger = logging.getLogger(__name__)


class ConversationManager:
    """Manages multi-turn dialogue state and routes queries appropriately.

    Parameters
    ----------
    claude_client:
        ``ClaudeClient`` used for open-ended conversation turns.
    memory_agent:
        ``MemoryAgent`` used for scene/location queries.
    window_size:
        Maximum number of *turns* (user + assistant pairs) retained in the
        sliding history window.  Each turn contributes two messages, so the
        actual message list will be up to ``2 * window_size`` items long.
    """

    def __init__(
        self,
        claude_client: ClaudeClient,
        memory_agent: MemoryAgent,
        window_size: int = 6,
    ) -> None:
        self._client = claude_client
        self._memory_agent = memory_agent
        self._window_size = window_size

        # Deque of (user_text, assistant_text) pairs.
        self._turns: deque[tuple[str, str]] = deque(maxlen=window_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def process_utterance(self, text: str) -> str:
        """Process a single user utterance and return the assistant's reply.

        Routing logic
        -------------
        - If :meth:`MemoryAgent.is_memory_query` returns ``True``, the
          utterance is forwarded to ``MemoryAgent.answer_query`` so that the
          response is grounded in ChromaDB observations.
        - Otherwise the utterance is sent to ``ClaudeClient.complete`` for
          free-form conversation with the LeLamp persona.

        In both cases the (user, assistant) pair is appended to the sliding
        history window before returning.

        Parameters
        ----------
        text:
            The user's raw utterance text.

        Returns
        -------
        str
            The assistant's response text.
        """
        history = self.get_history()

        if self._memory_agent.is_memory_query(text):
            logger.debug("ConversationManager: routing to MemoryAgent — %r", text)
            response = await self._memory_agent.answer_query(
                query=text,
                conversation_history=history,
            )
        else:
            logger.debug("ConversationManager: routing to open-ended chat — %r", text)
            messages = build_chat_messages(text, history)
            response = await self._client.complete(messages=messages)

        # Commit the turn to the sliding window only after a successful reply
        # so that error fallbacks do not pollute the history.
        self._turns.append((text, response))

        return response

    def get_history(self) -> list[dict]:
        """Return the last *window_size* turns as a flat messages list.

        Returns
        -------
        list[dict]
            Alternating ``{"role": "user", "content": "..."}`` and
            ``{"role": "assistant", "content": "..."}`` dicts, oldest first.
        """
        messages: list[dict] = []
        for user_text, assistant_text in self._turns:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        return messages

    def clear(self) -> None:
        """Discard all conversation history."""
        self._turns.clear()
        logger.debug("ConversationManager: history cleared")
