"""Shared state for inter-agent coordination.

Provides:
- Task queue with priority
- Results store
- Message bus for agent-to-agent communication
- Context passing between agents
- Event notifications
"""

import asyncio
import time
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """An inter-agent message."""
    sender: str
    receiver: str
    content: str
    timestamp: float = field(default_factory=time.time)
    message_id: str = ""
    read: bool = False

    def __post_init__(self):
        if not self.message_id:
            import uuid
            self.message_id = uuid.uuid4().hex[:12]

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "timestamp": self.timestamp,
            "message_id": self.message_id,
            "read": self.read,
        }


@dataclass
class TaskItem:
    """A task in the shared task queue."""
    task_id: str
    title: str
    description: str
    assigned_agent: str
    status: str = "pending"  # pending, ready, running, done, failed
    dependencies: list[str] = field(default_factory=list)
    result: Any = None
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "description": self.description,
            "assigned_agent": self.assigned_agent,
            "status": self.status,
            "dependencies": self.dependencies,
            "result": self.result,
            "priority": self.priority,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


class SharedState:
    """Thread-safe shared memory for the agent swarm."""

    def __init__(self):
        self._tasks: dict[str, TaskItem] = {}
        self._results: dict[str, Any] = {}
        self._messages: list[Message] = []
        self._context: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {
            "tasks": asyncio.Lock(),
            "results": asyncio.Lock(),
            "messages": asyncio.Lock(),
            "context": asyncio.Lock(),
        }
        self._subscribers: dict[str, list[Callable[..., Awaitable[None]]]] = {}
        self._event_log: list[dict] = []

    # ---- Event system ----

    def subscribe(self, event: str, callback: Callable[..., Awaitable[None]]) -> None:
        self._subscribers.setdefault(event, []).append(callback)

    async def _emit(self, event: str, data: dict) -> None:
        self._event_log.append({"event": event, "data": data, "ts": time.time()})
        for cb in self._subscribers.get(event, []):
            try:
                await cb(data)
            except Exception as exc:
                logger.warning("Event callback error for %s: %s", event, exc)

    # ---- Task queue ----

    async def add_task(self, task: TaskItem) -> None:
        async with self._locks["tasks"]:
            self._tasks[task.task_id] = task
        await self._emit("task_added", {"task_id": task.task_id, "assigned_agent": task.assigned_agent})
        logger.info("Task added: %s -> %s", task.task_id, task.assigned_agent)

    async def get_task(self, task_id: str) -> TaskItem | None:
        async with self._locks["tasks"]:
            return self._tasks.get(task_id)

    async def update_task_status(self, task_id: str, status: str, result: Any = None) -> None:
        async with self._locks["tasks"]:
            task = self._tasks.get(task_id)
            if task:
                task.status = status
                if status == "running":
                    task.started_at = time.time()
                elif status in ("done", "failed"):
                    task.completed_at = time.time()
                if result is not None:
                    task.result = result
        await self._emit("task_updated", {"task_id": task_id, "status": status})

    async def get_ready_tasks(self, agent_id: str | None = None) -> list[TaskItem]:
        """Get tasks whose dependencies are all satisfied."""
        async with self._locks["tasks"]:
            ready = []
            for task in self._tasks.values():
                if task.status != "pending":
                    continue
                if agent_id and task.assigned_agent != agent_id:
                    continue
                deps_met = all(
                    self._tasks.get(d) and self._tasks[d].status == "done"
                    for d in task.dependencies
                )
                if deps_met:
                    task.status = "ready"
                    ready.append(task)
            return ready

    async def get_tasks_for_agent(self, agent_id: str) -> list[TaskItem]:
        async with self._locks["tasks"]:
            return [t for t in self._tasks.values() if t.assigned_agent == agent_id]

    async def get_all_tasks(self) -> list[TaskItem]:
        async with self._locks["tasks"]:
            return list(self._tasks.values())

    # ---- Results store ----

    async def store_result(self, key: str, value: Any, agent_id: str = "") -> None:
        async with self._locks["results"]:
            self._results[key] = {"value": value, "agent_id": agent_id, "ts": time.time()}
        await self._emit("result_stored", {"key": key, "agent_id": agent_id})

    async def get_result(self, key: str) -> Any | None:
        async with self._locks["results"]:
            entry = self._results.get(key)
            return entry["value"] if entry else None

    async def get_all_results(self) -> dict[str, Any]:
        async with self._locks["results"]:
            return {k: v["value"] for k, v in self._results.items()}

    async def get_result_metadata(self) -> dict[str, dict]:
        async with self._locks["results"]:
            return dict(self._results)

    # ---- Message bus ----

    async def send_message(self, sender: str, receiver: str, content: str) -> Message:
        msg = Message(sender=sender, receiver=receiver, content=content)
        async with self._locks["messages"]:
            self._messages.append(msg)
        await self._emit("message", msg.to_dict())
        return msg

    async def get_messages(self, receiver: str, unread_only: bool = True) -> list[Message]:
        async with self._locks["messages"]:
            msgs = []
            for m in self._messages:
                if m.receiver == receiver:
                    if unread_only and m.read:
                        continue
                    m.read = True
                    msgs.append(m)
            return msgs

    async def get_all_messages(self) -> list[dict]:
        async with self._locks["messages"]:
            return [m.to_dict() for m in self._messages]

    # ---- Context ----

    async def set_context(self, key: str, value: Any) -> None:
        async with self._locks["context"]:
            self._context[key] = value

    async def get_context(self, key: str, default: Any = None) -> Any:
        async with self._locks["context"]:
            return self._context.get(key, default)

    async def get_full_context(self) -> dict[str, Any]:
        async with self._locks["context"]:
            return dict(self._context)

    # ---- Snapshot / export ----

    async def snapshot(self) -> dict:
        """Export the entire shared state for persistence or debugging."""
        tasks = [t.to_dict() for t in await self.get_all_tasks()]
        results = await self.get_result_metadata()
        messages = await self.get_all_messages()
        context = await self.get_full_context()
        return {
            "tasks": tasks,
            "results": results,
            "messages": messages,
            "context": context,
            "event_log": self._event_log[-100:],
        }
