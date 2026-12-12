"""Asynchronous job queue abstraction with an in-process implementation.

Production note:
    `InProcessJobQueue` uses a single-process `asyncio.Queue` for local
    development and deterministic tests. In multi-worker production deployments,
    swap this behind `JobQueue` with **Redis Streams** (`XADD` to enqueue jobs,
    `XREADGROUP` with consumer groups for parallel workers, `XACK` after
    completion, and `XAUTOCLAIM` / dead-letter streams for crashed workers).
"""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)

JobHandler = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class QueueJob:
    """Unit of asynchronous work placed on a JobQueue."""

    job_id: str
    job_type: str
    payload: dict[str, Any]


class JobQueue(ABC):
    """Abstract async queue interface (implemented via Redis Streams in production)."""

    @abstractmethod
    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        """Register an async handler for a job type."""

    @abstractmethod
    async def enqueue(self, job_type: str, payload: dict[str, Any]) -> str:
        """Enqueue a job and return its job_id without waiting for execution."""

    @abstractmethod
    async def start(self) -> None:
        """Start processing queued jobs in the background."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop background processing gracefully."""

    @abstractmethod
    async def drain(self) -> None:
        """Wait until all currently queued jobs have been processed."""


class InProcessJobQueue(JobQueue):
    """Single-process asyncio.Queue implementation of JobQueue."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[QueueJob] | None = None
        self._handlers: dict[str, JobHandler] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

    def _ensure_queue(self) -> asyncio.Queue[QueueJob]:
        if self._queue is None:
            self._queue = asyncio.Queue()
        return self._queue

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    async def enqueue(self, job_type: str, payload: dict[str, Any]) -> str:
        queue = self._ensure_queue()
        job_id = str(uuid.uuid4())
        await queue.put(QueueJob(job_id=job_id, job_type=job_type, payload=payload))
        return job_id

    async def _worker_loop(self) -> None:
        queue = self._ensure_queue()
        while self._running:
            try:
                job = await queue.get()
            except asyncio.CancelledError:
                break

            try:
                handler = self._handlers.get(job.job_type)
                if handler is None:
                    logger.error("No handler registered for job_type=%s", job.job_type)
                else:
                    await handler(job.payload)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error processing job %s (%s): %s", job.job_id, job.job_type, exc)
            finally:
                queue.task_done()

    async def start(self) -> None:
        if self._running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        self._running = False
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        self._queue = None

    async def drain(self) -> None:
        if self._queue is None:
            return
        await self._queue.join()
