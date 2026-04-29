"""
lelamp/core/state_machine.py
─────────────────────────────
LeLamp finite-state machine.

States
------
IDLE            Lamp is powered on but the user has not been detected.
ENGAGED         User is detected and making eye contact with the lamp.
SCANNING        Lamp is actively scanning the scene via YOLO.
CONVERSING      An active voice exchange is in progress.
ATTENTION_SEEKING  Lamp is performing a behaviour to re-attract user attention.
SUPPRESSED      All active behaviours are silenced (e.g. TV is playing).
CALIBRATING     First-run or user-requested gaze calibration sequence.
SHUTDOWN        Process is terminating cleanly.

Legal transitions (→ means "may transition to")
───────────────────────────────────────────────
IDLE             → ENGAGED, ATTENTION_SEEKING, CALIBRATING, SHUTDOWN
ENGAGED          → IDLE, SCANNING, CONVERSING, SUPPRESSED, SHUTDOWN
SCANNING         → ENGAGED, IDLE, SUPPRESSED, SHUTDOWN
CONVERSING       → ENGAGED, IDLE, SUPPRESSED, SHUTDOWN
ATTENTION_SEEKING→ IDLE, ENGAGED, SUPPRESSED, SHUTDOWN
SUPPRESSED       → IDLE, ENGAGED, SHUTDOWN      (restored via previous_state)
CALIBRATING      → IDLE, SHUTDOWN
SHUTDOWN         → (terminal — no outgoing edges)
"""

from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lelamp.core.event_bus import EventBus

logger = logging.getLogger(__name__)


# ── State enumeration ─────────────────────────────────────────────────────────

class LampState(Enum):
    IDLE = auto()
    ENGAGED = auto()
    SCANNING = auto()
    CONVERSING = auto()
    ATTENTION_SEEKING = auto()
    SUPPRESSED = auto()
    CALIBRATING = auto()
    SHUTDOWN = auto()


# ── Legal transition table ────────────────────────────────────────────────────

#: Maps each source state to the set of states it may transition into.
_LEGAL_TRANSITIONS: dict[LampState, frozenset[LampState]] = {
    LampState.IDLE: frozenset({
        LampState.ENGAGED,
        LampState.ATTENTION_SEEKING,
        LampState.CALIBRATING,
        LampState.SHUTDOWN,
    }),
    LampState.ENGAGED: frozenset({
        LampState.IDLE,
        LampState.SCANNING,
        LampState.CONVERSING,
        LampState.SUPPRESSED,
        LampState.SHUTDOWN,
    }),
    LampState.SCANNING: frozenset({
        LampState.ENGAGED,
        LampState.IDLE,
        LampState.SUPPRESSED,
        LampState.SHUTDOWN,
    }),
    LampState.CONVERSING: frozenset({
        LampState.ENGAGED,
        LampState.IDLE,
        LampState.SUPPRESSED,
        LampState.SHUTDOWN,
    }),
    LampState.ATTENTION_SEEKING: frozenset({
        LampState.IDLE,
        LampState.ENGAGED,
        LampState.SUPPRESSED,
        LampState.SHUTDOWN,
    }),
    LampState.SUPPRESSED: frozenset({
        LampState.IDLE,
        LampState.ENGAGED,
        LampState.SHUTDOWN,
    }),
    LampState.CALIBRATING: frozenset({
        LampState.IDLE,
        LampState.SHUTDOWN,
    }),
    LampState.SHUTDOWN: frozenset(),  # terminal
}


# ── State machine ─────────────────────────────────────────────────────────────

class LampStateMachine:
    """Deterministic FSM for the LeLamp robot lamp.

    Parameters
    ----------
    event_bus:
        The system-wide :class:`~lelamp.core.event_bus.EventBus`.  A
        ``STATE_CHANGED`` event is published on every successful transition.
    initial_state:
        Starting state (default: ``IDLE``).
    """

    def __init__(
        self,
        event_bus: "EventBus",
        initial_state: LampState = LampState.IDLE,
    ) -> None:
        self._bus = event_bus
        self._current: LampState = initial_state
        self._previous: LampState = initial_state
        self._entered_at: float = time.monotonic()
        logger.info("StateMachine: initialised in %s", initial_state.name)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def current_state(self) -> LampState:
        """The state the machine is currently in."""
        return self._current

    @property
    def previous_state(self) -> LampState:
        """The state prior to the last transition.

        Useful when leaving SUPPRESSED to decide which state to restore.
        """
        return self._previous

    @property
    def time_in_state(self) -> float:
        """Seconds elapsed since the last state transition."""
        return time.monotonic() - self._entered_at

    # ── Transition ────────────────────────────────────────────────────────────

    def is_valid_transition(self, from_state: LampState, to_state: LampState) -> bool:
        """Return ``True`` if moving from *from_state* to *to_state* is legal."""
        return to_state in _LEGAL_TRANSITIONS.get(from_state, frozenset())

    def transition(self, new_state: LampState, reason: str = "") -> bool:
        """Attempt a transition to *new_state*.

        Parameters
        ----------
        new_state:
            The desired target state.
        reason:
            Human-readable explanation for logs and the ``STATE_CHANGED`` event.

        Returns
        -------
        bool
            ``True`` if the transition was accepted and applied,
            ``False`` if it was rejected (illegal edge or self-loop).
        """
        if new_state == self._current:
            logger.debug(
                "StateMachine: ignoring self-loop %s → %s",
                self._current.name,
                new_state.name,
            )
            return False

        if not self.is_valid_transition(self._current, new_state):
            logger.warning(
                "StateMachine: illegal transition %s → %s rejected (reason=%r)",
                self._current.name,
                new_state.name,
                reason,
            )
            return False

        old_state = self._current
        self._previous = old_state
        self._current = new_state
        self._entered_at = time.monotonic()

        logger.info(
            "StateMachine: %s → %s  [%s]",
            old_state.name,
            new_state.name,
            reason or "—",
        )

        self._publish_state_changed(old_state, new_state, reason)
        self.on_enter_state(new_state)
        return True

    # ── State-entry hook ──────────────────────────────────────────────────────

    def on_enter_state(self, state: LampState) -> None:
        """Side-effect hook called synchronously after every accepted transition.

        Override in subclasses or monkey-patch in tests to add entry actions
        without modifying the FSM core logic.

        Parameters
        ----------
        state:
            The new (just-entered) state.
        """
        entry_actions = {
            LampState.IDLE: self._on_enter_idle,
            LampState.ENGAGED: self._on_enter_engaged,
            LampState.SCANNING: self._on_enter_scanning,
            LampState.CONVERSING: self._on_enter_conversing,
            LampState.ATTENTION_SEEKING: self._on_enter_attention_seeking,
            LampState.SUPPRESSED: self._on_enter_suppressed,
            LampState.CALIBRATING: self._on_enter_calibrating,
            LampState.SHUTDOWN: self._on_enter_shutdown,
        }
        action = entry_actions.get(state)
        if action is not None:
            action()

    # ── Private entry actions ─────────────────────────────────────────────────

    def _on_enter_idle(self) -> None:
        logger.debug("StateMachine: entering IDLE — lamp passive")

    def _on_enter_engaged(self) -> None:
        logger.debug("StateMachine: entering ENGAGED — user locked on")

    def _on_enter_scanning(self) -> None:
        logger.debug("StateMachine: entering SCANNING — YOLO active")

    def _on_enter_conversing(self) -> None:
        logger.debug("StateMachine: entering CONVERSING — speech pipeline active")

    def _on_enter_attention_seeking(self) -> None:
        logger.debug("StateMachine: entering ATTENTION_SEEKING — performing nudge behaviour")

    def _on_enter_suppressed(self) -> None:
        logger.debug(
            "StateMachine: entering SUPPRESSED (previous=%s) — silencing outputs",
            self._previous.name,
        )

    def _on_enter_calibrating(self) -> None:
        logger.debug("StateMachine: entering CALIBRATING — gaze calibration sequence")

    def _on_enter_shutdown(self) -> None:
        logger.info("StateMachine: entering SHUTDOWN — releasing resources")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _publish_state_changed(
        self,
        old_state: LampState,
        new_state: LampState,
        reason: str,
    ) -> None:
        """Schedule a ``STATE_CHANGED`` event on the event bus.

        This method deliberately avoids ``await`` so that ``transition`` can
        remain synchronous (easier to call from non-async code such as
        behaviour handlers).  The coroutine is scheduled as a Task on the
        running loop if one is available, otherwise it is enqueued via
        ``publish_sync``.
        """
        from lelamp.core.event_bus import EventType, LampEvent  # local to avoid circular

        event = LampEvent(
            event_type=EventType.STATE_CHANGED,
            payload={
                "from": old_state.name,
                "to": new_state.name,
                "reason": reason,
            },
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(self._bus.publish(event), loop=loop)
            else:
                self._bus.publish_sync(event)
        except RuntimeError:
            # No event loop at all — fall back to sync path.
            self._bus.publish_sync(event)
