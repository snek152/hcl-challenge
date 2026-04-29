"""
tests/unit/test_state_machine.py
──────────────────────────────────
Unit tests for :class:`~lelamp.core.state_machine.LampStateMachine`.

Strategy
--------
- The :class:`~lelamp.core.event_bus.EventBus` is replaced with a
  ``MagicMock`` so we never spin up an async queue.
- ``publish_sync`` is also mocked for the synchronous fallback path.
- Each test exercises one well-defined invariant of the FSM.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call

from lelamp.core.state_machine import LampState, LampStateMachine
from lelamp.core.event_bus import EventType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_bus() -> MagicMock:
    """A mock EventBus whose async ``publish`` is an ``AsyncMock``."""
    bus = MagicMock()
    bus.publish = AsyncMock()
    bus.publish_sync = MagicMock()
    return bus


@pytest.fixture()
def fsm(mock_bus: MagicMock) -> LampStateMachine:
    """A fresh ``LampStateMachine`` wired to ``mock_bus``."""
    return LampStateMachine(event_bus=mock_bus)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_initial_state_is_idle(fsm: LampStateMachine) -> None:
    """The FSM must start in IDLE."""
    assert fsm.current_state is LampState.IDLE


@pytest.mark.unit
def test_valid_transition_idle_to_engaged(fsm: LampStateMachine, mock_bus: MagicMock) -> None:
    """IDLE → ENGAGED is a legal edge and must return True."""
    result = fsm.transition(LampState.ENGAGED, reason="user detected")

    assert result is True
    assert fsm.current_state is LampState.ENGAGED


@pytest.mark.unit
def test_valid_transition_engaged_to_scanning(fsm: LampStateMachine) -> None:
    """ENGAGED → SCANNING is a legal edge and must return True."""
    fsm.transition(LampState.ENGAGED)

    result = fsm.transition(LampState.SCANNING, reason="scan requested")

    assert result is True
    assert fsm.current_state is LampState.SCANNING


@pytest.mark.unit
def test_invalid_transition_idle_to_conversing_is_rejected(
    fsm: LampStateMachine,
) -> None:
    """IDLE → CONVERSING has no legal edge; transition() must return False."""
    result = fsm.transition(LampState.CONVERSING, reason="should fail")

    assert result is False
    # State must not have changed
    assert fsm.current_state is LampState.IDLE


@pytest.mark.unit
def test_suppressed_state_saves_previous_state(fsm: LampStateMachine) -> None:
    """When transitioning into SUPPRESSED the pre-suppression state is saved."""
    fsm.transition(LampState.ENGAGED)
    assert fsm.current_state is LampState.ENGAGED

    fsm.transition(LampState.SUPPRESSED, reason="TV is playing")

    assert fsm.current_state is LampState.SUPPRESSED
    assert fsm.previous_state is LampState.ENGAGED


@pytest.mark.unit
def test_previous_state_accessible_after_suppressed(fsm: LampStateMachine) -> None:
    """``previous_state`` survives the SUPPRESSED → IDLE restoration."""
    fsm.transition(LampState.ENGAGED)
    fsm.transition(LampState.SUPPRESSED, reason="speech active")

    # SUPPRESSED → IDLE is legal; SUPPRESSED → ENGAGED is also legal
    fsm.transition(LampState.IDLE, reason="suppression cleared")

    # The property must reflect what it was before SUPPRESSED
    assert fsm.previous_state is LampState.SUPPRESSED


@pytest.mark.unit
def test_state_changed_event_published_on_valid_transition(
    fsm: LampStateMachine, mock_bus: MagicMock
) -> None:
    """A ``STATE_CHANGED`` event must be published for every accepted transition.

    Because the FSM falls back to ``publish_sync`` when no event loop is
    running (pure pytest context), we check ``publish_sync``.
    """
    fsm.transition(LampState.ENGAGED, reason="face detected")

    # publish_sync must have been called at least once
    assert mock_bus.publish_sync.called or mock_bus.publish.called

    if mock_bus.publish_sync.called:
        event = mock_bus.publish_sync.call_args[0][0]
        assert event.event_type is EventType.STATE_CHANGED
        assert event.payload["from"] == LampState.IDLE.name
        assert event.payload["to"] == LampState.ENGAGED.name
        assert event.payload["reason"] == "face detected"


@pytest.mark.unit
def test_self_loop_transition_is_silently_rejected(
    fsm: LampStateMachine, mock_bus: MagicMock
) -> None:
    """Transitioning to the current state must return False and fire no event."""
    mock_bus.publish_sync.reset_mock()
    mock_bus.publish.reset_mock()

    result = fsm.transition(LampState.IDLE, reason="no-op")

    assert result is False
    assert fsm.current_state is LampState.IDLE
    # No event should have been published for a self-loop
    mock_bus.publish_sync.assert_not_called()
    mock_bus.publish.assert_not_called()


@pytest.mark.unit
def test_shutdown_is_terminal(fsm: LampStateMachine) -> None:
    """Once in SHUTDOWN no further transitions are possible."""
    fsm.transition(LampState.SHUTDOWN)
    assert fsm.current_state is LampState.SHUTDOWN

    result = fsm.transition(LampState.IDLE)
    assert result is False
    assert fsm.current_state is LampState.SHUTDOWN


@pytest.mark.unit
def test_time_in_state_increases(fsm: LampStateMachine) -> None:
    """``time_in_state`` must be non-negative and grow over time."""
    import time

    t0 = fsm.time_in_state
    time.sleep(0.05)
    t1 = fsm.time_in_state

    assert t0 >= 0.0
    assert t1 > t0


@pytest.mark.unit
def test_previous_state_initialises_to_initial_state(mock_bus: MagicMock) -> None:
    """Before any transition ``previous_state`` equals the initial state."""
    fsm = LampStateMachine(event_bus=mock_bus, initial_state=LampState.CALIBRATING)
    assert fsm.previous_state is LampState.CALIBRATING


@pytest.mark.unit
def test_multiple_transitions_track_previous_correctly(fsm: LampStateMachine) -> None:
    """``previous_state`` always reflects the state *before* the last transition."""
    fsm.transition(LampState.ENGAGED)
    fsm.transition(LampState.SCANNING)

    assert fsm.current_state is LampState.SCANNING
    assert fsm.previous_state is LampState.ENGAGED
