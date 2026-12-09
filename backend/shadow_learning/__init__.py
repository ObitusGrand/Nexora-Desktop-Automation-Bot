"""
NEXORA Shadow Learning and Background Task Management
=====================================================

Modules:
- task_scheduler: APScheduler-based background task scheduler
- shadow_pipeline: User behavior capture and pattern storage
- event_recorder: pynput click/key hook + 300x300 cursor crop logger
- trace_abstractor: Demonstration trace to parameterized JSON SkillTemplate compiler
- pattern_miner: Rolling n-gram sequence detector for repetitive workflows
"""

from backend.shadow_learning.event_recorder import EventRecorder, RecordedEvent
from backend.shadow_learning.pattern_miner import PatternMiner, SKILL_PROPOSAL
from backend.shadow_learning.shadow_pipeline import (
    BehaviorPattern,
    MEMORY_PROPOSAL,
    ShadowLearningPipeline,
    capture_fill_event,
    create_shadow_pipeline,
)
from backend.shadow_learning.task_scheduler import (
    ShadowLearningScheduler,
    TaskRegistry,
    get_scheduler,
    schedule_cron,
    schedule_interval,
    start_scheduler,
    stop_scheduler,
)
from backend.shadow_learning.trace_abstractor import (
    SkillParameter,
    SkillStep,
    SkillTemplate,
    TraceAbstractor,
)

__all__ = [
    "BehaviorPattern",
    "EventRecorder",
    "MEMORY_PROPOSAL",
    "PatternMiner",
    "RecordedEvent",
    "SKILL_PROPOSAL",
    "ShadowLearningPipeline",
    "ShadowLearningScheduler",
    "SkillParameter",
    "SkillStep",
    "SkillTemplate",
    "TaskRegistry",
    "TraceAbstractor",
    "capture_fill_event",
    "create_shadow_pipeline",
    "get_scheduler",
    "schedule_cron",
    "schedule_interval",
    "start_scheduler",
    "stop_scheduler",
]
