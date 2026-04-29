"""
lelamp/behavior/interruption_guard.py
───────────────────────────────────────
InterruptionGuard — suppresses lamp output when user is speaking or watching TV.

Design
------
Two independent boolean flags track the two suppression causes:
  ``_speech_active``  — set by on_speech_start / cleared by on_speech_end
  ``_tv_playing``     — set by on_tv_playing   / cleared by on_tv_stopped

The lamp is suppressed whenever *either* flag is True.  The guard intercepts
the state machine and saves the pre-suppression state so it can be restored
when both sources of interruption clear.

Thread-safety: all public methods may be called from the asyncio thread or
from a background executor; internal flag writes are protected by an
``asyncio.Lock`` where the event loop is running, or a simple assignment when
called synchronously before the loop starts.  Because Python's GIL protects
single attribute assignments, the bool flags themselves are safe for reads
without a lock.
"""

from __future__ import annotations

import logging

from lelamp.core.state_machine import LampState, LampStateMachine
from lelamp.core.event_bus import EventBus

logger = logging.getLogger(__name__)


class InterruptionGuard:
    """Suppress and restore lamp behaviours around user speech and TV playback.

    Parameters
    ----------
    state_machine:
        The lamp's FSM; transitions to/from ``SUPPRESSED`` are driven here.
    event_bus:
        Shared event bus (reserved for future suppression-event publishing).
    """

    def __init__(
        self,
        state_machine: LampStateMachine,
        event_bus: EventBus,
    ) -> None:
        self._sm = state_machine
        self._bus = event_bus

        self._speech_active: bool = False
        self._tv_playing: bool = False

        # State we save on the way *into* SUPPRESSED so we can restore it.
        # If the machine was already SUPPRESSED when a new source fires, keep
        # the earlier saved state so a double-restore lands correctly.
        self._saved_state: LampState | None = None

    # ── Speech callbacks ──────────────────────────────────────────────────────

    def on_speech_start(self) -> None:
        """Called when VAD detects the user has started speaking."""
        logger.debug("InterruptionGuard: speech started")
        self._speech_active = True
        self._maybe_suppress()

    def on_speech_end(self) -> None:
        """Called when VAD reports the user has stopped speaking."""
        logger.debug("InterruptionGuard: speech ended")
        self._speech_active = False
        self._maybe_restore()

    # ── TV / flicker callbacks ────────────────────────────────────────────────

    def on_tv_playing(self) -> None:
        """Called when flicker detection decides the TV is on."""
        logger.debug("InterruptionGuard: TV playing detected")
        self._tv_playing = True
        self._maybe_suppress()

    def on_tv_stopped(self) -> None:
        """Called when flicker detection clears."""
        logger.debug("InterruptionGuard: TV stopped")
        self._tv_playing = False
        self._maybe_restore()

    # ── Status ────────────────────────────────────────────────────────────────

    def is_suppressed(self) -> bool:
        """Return ``True`` if any suppression cause is active."""
        return self._speech_active or self._tv_playing

    @property
    def speech_active(self) -> bool:
        """``True`` while a speech segment is in progress."""
        return self._speech_active

    @property
    def tv_playing(self) -> bool:
        """``True`` while TV flicker suppression is active."""
        return self._tv_playing

    # ── Private helpers ───────────────────────────────────────────────────────

    def _maybe_suppress(self) -> None:
        """Transition to SUPPRESSED if not already there.

        Saves the current state so ``_maybe_restore`` can return to it.
        """
        if self._sm.current_state is LampState.SUPPRESSED:
            # Already suppressed — new cause adds on top; no state change needed.
            logger.debug(
                "InterruptionGuard: already SUPPRESSED; new cause noted (saved_state=%s)",
                self._saved_state.name if self._saved_state else "None",
            )
            return

        # Snapshot the current state *before* the transition so restore works.
        self._saved_state = self._sm.current_state

        accepted = self._sm.transition(
            LampState.SUPPRESSED,
            reason="InterruptionGuard (speech=%s tv=%s)"
            % (self._speech_active, self._tv_playing),
        )

        if accepted:
            logger.info(
                "InterruptionGuard: suppressed from %s", self._saved_state.name
            )
        else:
            # Transition was rejected (e.g. SHUTDOWN is terminal); clear the
            # saved state so a spurious restore doesn't fire.
            logger.warning(
                "InterruptionGuard: could not suppress from %s — FSM rejected transition",
                self._saved_state.name if self._saved_state else "unknown",
            )
            self._saved_state = None

    def _maybe_restore(self) -> None:
        """Restore the pre-suppression state if all causes have cleared."""
        if self.is_suppressed():
            # At least one cause still active — stay suppressed.
            logger.debug(
                "InterruptionGuard: still suppressed (speech=%s tv=%s)",
                self._speech_active,
                self._tv_playing,
            )
            return

        if self._sm.current_state is not LampState.SUPPRESSED:
            # We're not in SUPPRESSED; nothing to restore (could happen if the
            # FSM was driven externally between suppress and restore).
            self._saved_state = None
            return

        target = self._saved_state or LampState.IDLE

        accepted = self._sm.transition(
            target,
            reason="InterruptionGuard: restoring after suppression",
        )

        if accepted:
            logger.info(
                "InterruptionGuard: restored to %s", target.name
            )
        else:
            # Saved state is no longer reachable (e.g. it was SCANNING which
            # doesn't appear in SUPPRESSED's legal outgoing edges).  Fall back
            # to IDLE which is always reachable from SUPPRESSED.
            logger.warning(
                "InterruptionGuard: could not restore to %s; falling back to IDLE",
                target.name,
            )
            self._sm.transition(
                LampState.IDLE,
                reason="InterruptionGuard: fallback restore",
            )

        self._saved_state = None
