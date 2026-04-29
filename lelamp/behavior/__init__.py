"""
lelamp/behavior
───────────────
Behavior layer: translates state-machine events into hardware commands.
"""

from lelamp.behavior.engagement import EngagementTracker
from lelamp.behavior.attention_seeker import AttentionSeeker, SUBTLE_PAN_SEQUENCE, CURIOUS_TILT, EXPRESSIVE_SWEEP
from lelamp.behavior.interruption_guard import InterruptionGuard
from lelamp.behavior.behavior_scheduler import BehaviorScheduler, BEHAVIOR_PROFILES

__all__ = [
    "EngagementTracker",
    "AttentionSeeker",
    "SUBTLE_PAN_SEQUENCE",
    "CURIOUS_TILT",
    "EXPRESSIVE_SWEEP",
    "InterruptionGuard",
    "BehaviorScheduler",
    "BEHAVIOR_PROFILES",
]
