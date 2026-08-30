from __future__ import annotations

import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable

from .config import get_settings
from .db import SessionLocal
from .models import TaskRecord
from .tools import execute_tool, validate_definition
from .twin_pipeline import run_twin_pipeline

settings = get_settings()
_executor = ThreadPoolExecutor(max_workers=max(1, settings.background_workers), thread_name_prefix="vesseltwin")
_futures: dict[str, Future[Any]] = {}
_futures_lock = Lock()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def append_log(record: TaskRecord, level: str, message: str, **data: Any) -> None:
    logs = list(record.logs or [])
    logs.append({"timestamp": utcnow().isoformat(), "level": level, "message": message, **data})
    record.logs = logs


def _run_workflow(task_id: str) -> dict[str, Any]:
    session = SessionLocal()
    try:
        record = session.get(TaskRecord, task_id)
        if not record:
            return {"status": "missing", "task_id": task_id}
        definition = validate_definition(record.definition)
        record.status = "RUNNING"
        record.started_at = utcnow()
        record.progress = 1
        append_log(record, "INFO", "Task started", runner="local-thread")
        session.commit()

        context: dict[str, Any] = {"case_id": record.case_id, "outputs": {}}
        steps = definition["steps"]
        for index, step in enumerate(steps):
            record = session.get(TaskRecord, task_id)
            if not record:
                return {"status": "missing", "task_id": task_id}
            if record.status == "CANCELLED":
                append_log(record, "WARNING", "Task cancelled before step", step_id=step["id"])
                session.commit()
                return {"status": "cancelled", "task_id": task_id}
            append_log(record, "INFO", f"Running {step['tool']}", step_id=step["id"], parameters=step.get("parameters", {}))
            record.progress = max(record.progress, int(index / len(steps) * 100))
            session.commit()
            time.sleep(0.2)
            result = execute_tool(step["tool"], step.get("parameters", {}), context)
            record = session.get(TaskRecord, task_id)
            append_log(record, "INFO", f"Completed {step['tool']}", step_id=step["id"], output=result)
            record.progress = int((index + 1) / len(steps) * 100)
            record.result = {"outputs": context["outputs"], "last_step": step["id"]}
            session.commit()

        record = session.get(TaskRecord, task_id)
        record.status = "SUCCESS"
        record.progress = 100
        record.finished_at = utcnow()
        append_log(record, "INFO", "Task completed")
        session.commit()
        return {"status": "success", "task_id": task_id, "result": record.result}
    except Exception as exc:
        session.rollback()
        record = session.get(TaskRecord, task_id)
        if record:
            if record.status != "CANCELLED":
                record.status = "FAILED"
            record.error = str(exc)
            record.finished_at = utcnow()
            append_log(record, "ERROR", "Task failed", error=str(exc))
            session.commit()
        raise
    finally:
        session.close()


def _run_twin_pipeline_task(task_id: str) -> dict[str, Any]:
    session = SessionLocal()
    try:
        record = session.get(TaskRecord, task_id)
        if not record:
            return {"status": "missing", "task_id": task_id}
        record.status = "RUNNING"
        record.started_at = utcnow()
        record.progress = 1
        append_log(record, "INFO", "Patient-specific twin pipeline started", runner="local-thread")
        session.commit()

        def progress(value: int, message: str) -> None:
            current = session.get(TaskRecord, task_id)
            if not current or current.status == "CANCELLED":
                raise RuntimeError("task was cancelled")
            current.progress = value
            append_log(current, "INFO", message)
            session.commit()

        result = run_twin_pipeline(settings, task_id, record.owner, record.definition, progress)
        record = session.get(TaskRecord, task_id)
        if record.status == "CANCELLED":
            return {"status": "cancelled", "task_id": task_id}
        record.result = result
        record.status = "SUCCESS"
        record.progress = 100
        record.finished_at = utcnow()
        append_log(record, "INFO", "Patient-specific twin pipeline completed")
        session.commit()
        return {"status": "success", "task_id": task_id, "result": result}
    except Exception as exc:
        session.rollback()
        record = session.get(TaskRecord, task_id)
        if record:
            if record.status != "CANCELLED":
                record.status = "FAILED"
            record.error = str(exc)
            record.finished_at = utcnow()
            append_log(record, "ERROR", "Twin pipeline failed", error=str(exc))
            session.commit()
        raise
    finally:
        session.close()


def _submit(task_id: str, fn: Callable[[str], dict[str, Any]]) -> str:
    runner_id = str(uuid.uuid4())
    future = _executor.submit(fn, task_id)
    with _futures_lock:
        _futures[runner_id] = future
    return runner_id


def submit_workflow(task_id: str) -> str:
    return _submit(task_id, _run_workflow)


def submit_twin_pipeline(task_id: str) -> str:
    return _submit(task_id, _run_twin_pipeline_task)


def cancel_background_task(runner_id: str | None) -> bool:
    if not runner_id:
        return False
    with _futures_lock:
        future = _futures.get(runner_id)
    return bool(future and future.cancel())
