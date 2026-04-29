"""
lelamp/llm/claude_client.py
────────────────────────────
Async wrapper around the synchronous Anthropic Python SDK.

Key design decisions
--------------------
- The Anthropic SDK's ``client.messages.create`` is synchronous, so every
  call runs in a ``ThreadPoolExecutor`` via ``asyncio.get_event_loop()
  .run_in_executor`` to avoid blocking the asyncio event loop.
- Rate-limit errors (HTTP 429) are retried with exponential back-off up to
  3 attempts before falling back to a polite error message.
- All other ``APIError`` sub-classes are caught and logged; a safe fallback
  string is returned so the voice pipeline never hard-crashes.
- Prompt caching: the system prompt is passed as a structured ``list[dict]``
  with ``"cache_control": {"type": "ephemeral"}`` to maximise cache hits on
  the static persona block.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from anthropic import Anthropic, APIError, RateLimitError

from lelamp.llm.prompts import SYSTEM_PROMPT, build_system_block

logger = logging.getLogger(__name__)

# Shared thread pool for blocking SDK calls (one thread is plenty for the
# expected single-user workload; raising the limit is easy if needed).
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="claude-worker")

# Fallback message returned when the API is unavailable.
_FALLBACK_MESSAGE = (
    "I'm having a bit of trouble thinking right now — could you try again in a moment?"
)

# Exponential back-off settings for rate-limit retries.
_MAX_RETRIES = 3
_BACKOFF_BASE_S = 1.0  # initial wait; doubles each attempt


class ClaudeClient:
    """Async Claude API client with caching, retry logic, and metrics.

    Parameters
    ----------
    api_key:
        Anthropic API key.
    model:
        Claude model identifier, e.g. ``"claude-sonnet-4-6"``.
    metrics_collector:
        Optional object with a ``record_latency(name: str, value: float)``
        method.  If provided, LLM call latency (in seconds) is reported
        under the key ``"llm_latency_s"``.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        metrics_collector: Optional[Any] = None,
    ) -> None:
        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._metrics = metrics_collector

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def complete(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 150,
        use_cache: bool = True,
        system_override: Optional[list[dict] | str] = None,
    ) -> str:
        """Send *messages* to Claude and return the assistant's reply text.

        The call is dispatched to a thread executor so the asyncio loop
        remains responsive.  Rate-limit errors are retried with exponential
        back-off; all other API errors fall back to a polite error string.

        Parameters
        ----------
        messages:
            User/assistant turn list (system prompt is handled separately
            via :meth:`_build_system_with_cache`).
        temperature:
            Sampling temperature.  Use low values (0.3) for factual recall,
            higher values (0.7) for open conversation.
        max_tokens:
            Maximum tokens in the completion.
        use_cache:
            If ``True`` (default), the system prompt block includes
            ``cache_control`` to enable Anthropic prompt caching.
        system_override:
            If provided, replaces the default system prompt entirely.  Useful
            for memory-recall calls that need an enriched system context.
        """
        if system_override is not None:
            system_block = system_override
        elif use_cache:
            system_block = self._build_system_with_cache()
        else:
            system_block = SYSTEM_PROMPT

        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response_text = await loop.run_in_executor(
                    _EXECUTOR,
                    functools.partial(
                        self._sync_complete,
                        messages,
                        system_block,
                        temperature,
                        max_tokens,
                    ),
                )
                elapsed = time.perf_counter() - t0
                logger.debug(
                    "ClaudeClient: completed in %.2f s (attempt %d)",
                    elapsed,
                    attempt,
                )
                if self._metrics is not None:
                    try:
                        self._metrics.record_latency("llm_latency_s", elapsed)
                    except Exception:
                        logger.debug(
                            "ClaudeClient: metrics.record_latency failed",
                            exc_info=True,
                        )
                return response_text

            except RateLimitError as exc:
                wait = _BACKOFF_BASE_S * (2 ** (attempt - 1))
                logger.warning(
                    "ClaudeClient: rate-limited (attempt %d/%d); retrying in %.1f s — %s",
                    attempt,
                    _MAX_RETRIES,
                    wait,
                    exc,
                )
                if attempt == _MAX_RETRIES:
                    logger.error("ClaudeClient: max retries reached; returning fallback")
                    return _FALLBACK_MESSAGE
                await asyncio.sleep(wait)

            except APIError as exc:
                logger.error(
                    "ClaudeClient: API error on attempt %d/%d — %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
                return _FALLBACK_MESSAGE

            except Exception as exc:
                logger.exception(
                    "ClaudeClient: unexpected error on attempt %d/%d — %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
                return _FALLBACK_MESSAGE

        # Should be unreachable, but mypy likes the explicit return.
        return _FALLBACK_MESSAGE

    def _build_system_with_cache(self) -> list[dict]:
        """Return the system prompt as a cached block list.

        Returns
        -------
        list[dict]
            ``[{"type": "text", "text": SYSTEM_PROMPT,
               "cache_control": {"type": "ephemeral"}}]``
        """
        return build_system_block(SYSTEM_PROMPT)

    # ------------------------------------------------------------------
    # Internal (runs in thread executor)
    # ------------------------------------------------------------------

    def _sync_complete(
        self,
        messages: list[dict],
        system_block: list[dict] | str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Blocking call to the Anthropic SDK.  Must run in an executor."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_block,  # type: ignore[arg-type]
            messages=messages,
        )
        # Extract the text content from the first content block.
        for block in response.content:
            if hasattr(block, "text"):
                return block.text
        return ""
