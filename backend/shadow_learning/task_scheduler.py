"""
NEXORA Shadow Learning Task Scheduler
=====================================
APScheduler integration for background task management.

Features:
- APScheduler integration (Cron, Interval triggers)
- Task registry with namespacing
- Task result storage in vault
- Graceful start/stop
- Worker-friendly (single-process)
"""

import atexit
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger
    from apscheduler.executors.pool import ThreadPoolExecutor
    APSCHEDULER_AVAILABLE = True
except ImportError:
    APSCHEDULER_AVAILABLE = False

    class CronTrigger:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def next_delay_seconds(self) -> float:
            """Estimate delay in seconds until the next cron match for fallback mode."""
            from datetime import datetime, timedelta
            now = datetime.now()
            target_sec = self.kwargs.get("second")
            target_min = self.kwargs.get("minute")
            target_hour = self.kwargs.get("hour")
            if target_sec is not None and target_min is None and target_hour is None:
                return 60.0
            candidate = now.replace(second=0 if target_sec is None else int(target_sec), microsecond=0)
            if target_min is not None:
                candidate = candidate.replace(minute=int(target_min))
            if target_hour is not None:
                candidate = candidate.replace(hour=int(target_hour))
            if candidate <= now:
                if target_hour is not None:
                    candidate += timedelta(days=1)
                elif target_min is not None:
                    candidate += timedelta(hours=1)
                else:
                    candidate += timedelta(minutes=1)
            return max(0.5, (candidate - now).total_seconds())

    class IntervalTrigger:
        def __init__(self, seconds: int = 60, **kwargs):
            self.seconds = max(0.1, float(seconds))
            self.kwargs = kwargs

    class ThreadPoolExecutor:
        def __init__(self, max_workers: int = 10):
            self.max_workers = max_workers

    class BackgroundScheduler:
        """Lightweight threading fallback when APScheduler is not installed."""

        def __init__(self, executors=None, job_defaults=None):
            self._jobs: Dict[str, Dict[str, Any]] = {}
            self._running = False
            self._stop_event = threading.Event()
            self._lock = threading.Lock()

        def start(self):
            self._running = True
            self._stop_event.clear()
            with self._lock:
                for job in self._jobs.values():
                    self._start_job_thread(job)

        def shutdown(self, wait: bool = True):
            self._running = False
            self._stop_event.set()
            if wait:
                with self._lock:
                    threads = [j.get("thread") for j in self._jobs.values() if j.get("thread")]
                for t in threads:
                    t.join(timeout=1.0)

        def remove_all_jobs(self):
            with self._lock:
                self._jobs.clear()

        def add_job(self, func, trigger, id: str, replace_existing: bool = True):
            with self._lock:
                if id in self._jobs and not replace_existing:
                    raise ValueError(f"Job {id} already exists")
                cancel_event = threading.Event()
                if id in self._jobs and self._jobs[id].get("cancel"):
                    self._jobs[id]["cancel"].set()
                job = {"id": id, "func": func, "trigger": trigger, "cancel": cancel_event, "thread": None}
                self._jobs[id] = job
                if self._running:
                    self._start_job_thread(job)
                return job

        def _start_job_thread(self, job: Dict[str, Any]):
            if job.get("thread") and job["thread"].is_alive():
                return

            def runner():
                while not self._stop_event.is_set() and not job["cancel"].is_set():
                    trig = job["trigger"]
                    if hasattr(trig, "next_delay_seconds"):
                        interval = trig.next_delay_seconds()
                    else:
                        interval = getattr(trig, "seconds", 60.0)
                    if job["cancel"].wait(timeout=interval) or self._stop_event.is_set():
                        break
                    try:
                        job["func"]()
                    except Exception:
                        pass

            t = threading.Thread(target=runner, daemon=True, name=f"FallbackJob-{job['id']}")
            job["thread"] = t
            t.start()

        def remove_job(self, job_id: str):
            with self._lock:
                job = self._jobs.pop(job_id, None)
                if job and job.get("cancel"):
                    job["cancel"].set()

        def get_job(self, job_id: str):
            return self._jobs.get(job_id)

logger = logging.getLogger(__name__)


class TaskRegistry:
    """Registry for background tasks with namespacing."""

    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._shutdown = False

    def register(
        self,
        task_id: str,
        func: Callable,
        trigger: str,
        **trigger_kwargs,
    ) -> None:
        """
        Register a background task.

        Args:
            task_id: Unique task identifier
            func: Callable to execute
            trigger: Trigger type ('cron' or 'interval')
            **trigger_kwargs: Trigger-specific parameters
        """
        if task_id in self._tasks:
            logger.warning(f"Task {task_id} already registered, overwriting")

        if trigger == "cron":
            trigger_obj = CronTrigger(**trigger_kwargs)
        elif trigger == "interval":
            trigger_obj = IntervalTrigger(**trigger_kwargs)
        else:
            raise ValueError(f"Unknown trigger type: {trigger}")

        self._tasks[task_id] = {
            "func": func,
            "trigger": trigger_obj,
            "trigger_type": trigger,
            "running": False,
            "task": None,  # Will be set by scheduler
        }
        logger.info(f"Task registered: {task_id} ({trigger})")

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task info by ID."""
        return self._tasks.get(task_id)

    def list_tasks(self) -> List[str]:
        """List all registered task IDs."""
        return list(self._tasks.keys())

    def unregister(self, task_id: str) -> bool:
        """Unregister a task."""
        if task_id in self._tasks:
            del self._tasks[task_id]
            logger.info(f"Task unregistered: {task_id}")
            return True
        return False

    def has_task(self, task_id: str) -> bool:
        """Check if task is registered."""
        return task_id in self._tasks


class ShadowLearningScheduler:
    """
    Background task scheduler for shadow learning and automation tasks.

    Manages APScheduler lifecycle and provides a clean interface for
    registering and controlling background tasks.
    """

    def __init__(self):
        self.scheduler = BackgroundScheduler(
            executors={"default": ThreadPoolExecutor(10)},
            job_defaults={"coalesce": False, "max_instances": 3},
        )
        self.registry = TaskRegistry()
        self._started = False

    def start(self) -> None:
        """Start the scheduler and register shutdown hook."""
        if self._started:
            logger.warning("Scheduler already started")
            return

        # Add default executor
        self.scheduler._executors = {
            "default": ThreadPoolExecutor(10),
        }

        # Remove existing jobs to avoid duplicates on restart
        self.scheduler.remove_all_jobs()

        self.scheduler.start()
        self._started = True

        # Register atexit handler for clean shutdown
        atexit.register(self.stop)

        logger.info("Shadow learning scheduler started")

    def stop(self) -> None:
        """Gracefully stop the scheduler."""
        if not self._started:
            return

        self.scheduler.shutdown(wait=True)
        self._started = False
        logger.info("Shadow learning scheduler stopped")

    def schedule_task(
        self,
        task_id: str,
        func: Callable,
        trigger: str = "interval",
        **trigger_kwargs,
    ) -> None:
        """
        Schedule a background task.

        Args:
            task_id: Unique task identifier
            func: Callable to execute
            trigger: 'cron' or 'interval'
            **trigger_kwargs: Trigger parameters
        """
        # Register in registry first
        self.registry.register(task_id, func, trigger, **trigger_kwargs)

        # Add to scheduler
        try:
            if trigger == "cron":
                self.scheduler.add_job(
                    func,
                    CronTrigger(**trigger_kwargs),
                    id=task_id,
                    replace_existing=True,
                )
            elif trigger == "interval":
                self.scheduler.add_job(
                    func,
                    IntervalTrigger(**trigger_kwargs),
                    id=task_id,
                    replace_existing=True,
                )
            else:
                raise ValueError(f"Unknown trigger type: {trigger}")

            # Mark as running in registry
            if task_id in self.registry._tasks:
                self.registry._tasks[task_id]["running"] = True
                self.registry._tasks[task_id]["task"] = self.scheduler.get_job(task_id)

            logger.info(f"Scheduled task: {task_id} ({trigger})")
        except Exception as e:
            logger.error(f"Failed to schedule task {task_id}: {e}")
            # Remove from registry if scheduler add failed
            self.registry.unregister(task_id)
            raise

    def unschedule_task(self, task_id: str) -> bool:
        """Unschedule a task."""
        try:
            self.scheduler.remove_job(task_id)
            result = self.registry.unregister(task_id)
            if result:
                logger.info(f"Unscheduled task: {task_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to unschedule task {task_id}: {e}")
            return False

    def get_scheduler(self) -> BackgroundScheduler:
        """Get the underlying APScheduler instance."""
        return self.scheduler

    def get_registry(self) -> TaskRegistry:
        """Get the task registry."""
        return self.registry


# Global scheduler instance
_scheduler: Optional[ShadowLearningScheduler] = None


def get_scheduler() -> ShadowLearningScheduler:
    """Get the global shadow learning scheduler instance."""
    global _scheduler
    if _scheduler is None:
        _scheduler = ShadowLearningScheduler()
    return _scheduler


def start_scheduler() -> ShadowLearningScheduler:
    """Start the global scheduler (call at application startup)."""
    scheduler = get_scheduler()
    scheduler.start()
    return scheduler


def stop_scheduler() -> None:
    """Stop the global scheduler (call at application shutdown)."""
    global _scheduler
    if _scheduler is not None:
        _scheduler.stop()
        _scheduler = None


# Convenience decorators for task registration
def schedule_cron(
    task_id: str,
    trigger_kwargs: Dict[str, Any],
    replace_existing: bool = True,
):
    """
    Decorator to register a cron-scheduled task.

    Args:
        task_id: Unique task identifier
        trigger_kwargs: Cron trigger parameters (e.g., hour=9, minute=0)
        replace_existing: Whether to replace existing job
    """

    def decorator(func: Callable) -> Callable:
        # Store scheduling info on the function
        func._task_id = task_id
        func._trigger_type = "cron"
        func._trigger_kwargs = trigger_kwargs
        func._replace_existing = replace_existing

        # Register via global scheduler
        try:
            from backend.shadow_learning.task_scheduler import get_scheduler, start_scheduler

            scheduler = get_scheduler()
            if not scheduler._started:
                start_scheduler()

            scheduler.schedule_task(
                task_id=task_id,
                func=func,
                trigger="cron",
                **trigger_kwargs,
            )
        except Exception as e:
            logger.error(f"Failed to schedule cron task {task_id}: {e}")

        return func

    return decorator


def schedule_interval(
    task_id: str,
    seconds: int,
    replace_existing: bool = True,
):
    """
    Decorator to register an interval-scheduled task.

    Args:
        task_id: Unique task identifier
        seconds: Interval in seconds
        replace_existing: Whether to replace existing job
    """

    def decorator(func: Callable) -> Callable:
        # Store scheduling info on the function
        func._task_id = task_id
        func._trigger_type = "interval"
        func._seconds = seconds
        func._replace_existing = replace_existing

        # Register via global scheduler
        try:
            from backend.shadow_learning.task_scheduler import get_scheduler, start_scheduler

            scheduler = get_scheduler()
            if not scheduler._started:
                start_scheduler()

            scheduler.schedule_task(
                task_id=task_id,
                func=func,
                trigger="interval",
                seconds=seconds,
            )
        except Exception as e:
            logger.error(f"Failed to schedule interval task {task_id}: {e}")

        return func

    return decorator


if __name__ == "__main__":
    print("Task Scheduler - Quick Test")
    import time

    scheduler = get_scheduler()
    scheduler.start()

    # Schedule a test task
    task_count = [0]

    def test_task():
        task_count[0] += 1
        print(f"  Task executed! Count: {task_count[0]}")

    scheduler.schedule_task(
        task_id="test_task_1",
        func=test_task,
        trigger="interval",
        seconds=2,
    )

    print("Scheduled test task (running for 6 seconds)...")
    time.sleep(6)

    # Unscheduler
    scheduler.unschedule_task("test_task_1")
    scheduler.stop()

    print(f"Task executed {task_count[0]} times in 6 seconds")
    print("Done!")