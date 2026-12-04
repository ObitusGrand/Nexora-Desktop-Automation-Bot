"""
NEXORA Shadow Learning and Background Task Management
=====================================================

Modules:
- task_scheduler: APScheduler-based background task scheduler
- shadow_pipeline: User behavior capture and pattern storage
"""

from backend.shadow_learning.task_scheduler import (
    ShadowLearningScheduler,
    TaskRegistry,
    get_scheduler,
    start_scheduler,
    stop_scheduler,
    schedule_cron,
    schedule_interval,
)
from backend.shadow_learning.shadow_pipeline import (
    ShadowLearningPipeline,
    BehaviorPattern,
    MEMORY_PROPOSAL,
    create_shadow_pipeline,
    capture_fill_event,
)

__all__ = [
    "ShadowLearningScheduler",
    "TaskRegistry",
    "get_scheduler",
    "start_scheduler",
    "stop_scheduler",
    "schedule_cron",
    "schedule_interval",
    "ShadowLearningPipeline",
    "BehaviorPattern",
    "MEMORY_PROPOSAL",
    "create_shadow_pipeline",
    "capture_fill_event",
]