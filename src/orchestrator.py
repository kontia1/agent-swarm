"""Orchestrator: main coordinator for the agent swarm.

Responsibilities:
- Decompose complex tasks into subtasks
- Assign subtasks to appropriate agents
- Manage agent lifecycle (spawn, monitor, collect)
- Handle task dependency resolution
- Execute independent subtasks in parallel
- Collect and track results
- Synthesize final output
"""

import uuid
import time
import asyncio
import logging
from typing import Any

from .shared_state import SharedState, TaskItem
from .task_decomposer import TaskDecomposer
from .synthesizer import Synthesizer
from .database import Database
from .config import Config
from .agent_base import BaseAgent

# Agent registry - lazy loaded to avoid circular imports
_AGENT_REGISTRY = None


def _get_agent_registry() -> dict:
    global _AGENT_REGISTRY
    if _AGENT_REGISTRY is None:
        from .researcher import ResearcherAgent
        from .coder import CoderAgent
        from .reviewer import ReviewerAgent
        from .tester import TesterAgent
        from .analyst import AnalystAgent
        _AGENT_REGISTRY = {
            "researcher": ResearcherAgent,
            "coder": CoderAgent,
            "reviewer": ReviewerAgent,
            "tester": TesterAgent,
            "analyst": AnalystAgent,
        }
    return _AGENT_REGISTRY


logger = logging.getLogger(__name__)


class Orchestrator:
    """Main coordinator for the agent swarm."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.run_id = uuid.uuid4().hex[:12]
        self.shared_state = SharedState()
        self.db: Database | None = None
        self.agents: dict[str, BaseAgent] = {}
        self.task_results: dict[str, Any] = {}
        self.start_time: float = 0
        self._init_db()

    def _init_db(self) -> None:
        db_path = self.config.get("swarm", "db_path", default="swarm.db")
        try:
            self.db = Database(db_path)
            self.db.connect()
        except Exception as exc:
            logger.warning("Database init failed: %s", exc)
            self.db = None

    def _create_agent(self, role: str) -> BaseAgent | None:
        """Create an agent instance for the given role."""
        registry = _get_agent_registry()
        agent_cls = registry.get(role)
        if not agent_cls:
            logger.warning("Unknown agent role: %s", role)
            return None

        agent_cfg = self.config.get_agent_config(role)
        llm_config = self.config.get_llm_config(role)

        agent = agent_cls(
            shared_state=self.shared_state,
            llm_config=llm_config,
            constraints=agent_cfg.get("constraints", []),
        )
        return agent

    async def _spawn_agents(self, roles: list[str]) -> None:
        """Spawn agents for the given roles."""
        for role in roles:
            if role not in self.agents:
                agent = self._create_agent(role)
                if agent:
                    self.agents[role] = agent
                    logger.info("Spawned agent: %s (%s)", agent.agent_id, role)

    async def _execute_task(self, task: TaskItem) -> dict:
        """Execute a single task with the assigned agent."""
        agent = self.agents.get(task.assigned_agent)
        if not agent:
            return {"status": "error", "error": f"No agent for role: {task.assigned_agent}"}

        logger.info("Agent %s starting task: %s", agent.agent_id, task.title)
        await self.shared_state.update_task_status(task.task_id, "running")

        task_dict = task.to_dict()
        result = await agent.run(task_dict)

        status = "done" if result.get("status") != "error" else "failed"
        await self.shared_state.update_task_status(task.task_id, status, result)

        # Save to database
        if self.db:
            self.db.save_task(self.run_id, {
                **task.to_dict(),
                "status": status,
                "result": result,
            })

        return result

    async def _process_task_queue(self) -> None:
        """Process all tasks respecting dependencies, running independent tasks in parallel."""
        processed = set()
        max_iterations = 100  # safety limit
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            all_tasks = await self.shared_state.get_all_tasks()

            # Check if all tasks are done
            pending = [t for t in all_tasks if t.status not in ("done", "failed")]
            if not pending:
                break

            # Find ready tasks (dependencies met, not yet started)
            ready = await self.shared_state.get_ready_tasks()
            ready = [t for t in ready if t.task_id not in processed]

            if not ready:
                # Check if any tasks are still running
                running = [t for t in all_tasks if t.status == "running"]
                if running:
                    await asyncio.sleep(0.5)
                    continue
                else:
                    # Deadlock or all remaining tasks have unmet deps
                    for t in pending:
                        if t.task_id not in processed:
                            logger.warning("Task %s has unmet dependencies, skipping", t.task_id)
                            await self.shared_state.update_task_status(t.task_id, "failed", {"error": "Unmet dependencies"})
                    break

            # Run ready tasks in parallel
            max_parallel = self.config.get("swarm", "max_parallel_agents", default=4)
            batch = ready[:max_parallel]
            tasks_coros = [self._execute_task(t) for t in batch]
            results = await asyncio.gather(*tasks_coros, return_exceptions=True)

            for task_item, result in zip(batch, results):
                processed.add(task_item.task_id)
                if isinstance(result, Exception):
                    logger.error("Task %s exception: %s", task_item.task_id, result)
                else:
                    self.task_results[task_item.task_id] = result

    async def run(self, task_description: str, context: str = "") -> str:
        """Execute a complete swarm run: decompose, execute, synthesize."""
        self.start_time = time.time()
        logger.info("Starting swarm run %s: %s", self.run_id, task_description[:100])

        if self.db:
            self.db.create_run(self.run_id, task_description, self.config.to_dict())

        try:
            # Phase 1: Decompose task
            logger.info("Phase 1: Decomposing task...")
            decomposer = TaskDecomposer(self.shared_state, self.config.get_llm_config())
            subtasks = await decomposer.decompose(task_description, context)

            if not subtasks:
                return "Error: Failed to decompose task into subtasks."

            # Phase 2: Spawn needed agents
            needed_roles = list(set(t.assigned_agent for t in subtasks))
            await self._spawn_agents(needed_roles)

            # Phase 3: Execute tasks (dependency-aware, parallel where possible)
            logger.info("Phase 3: Executing %d subtasks...", len(subtasks))
            await self._process_task_queue()

            # Phase 4: Synthesize results
            logger.info("Phase 4: Synthesizing results...")
            synthesizer = Synthesizer(self.shared_state, self.config.get_llm_config())
            all_results = await self.shared_state.get_all_results()

            try:
                final_output = await synthesizer.synthesize(task_description, all_results)
            except Exception as exc:
                logger.warning("LLM synthesis failed (%s), using simple synthesizer", exc)
                from .synthesizer import SimpleSynthesizer
                simple = SimpleSynthesizer(self.shared_state)
                final_output = await simple.synthesize(task_description, all_results)

            # Save metrics
            total_tokens = 0
            for role, agent in self.agents.items():
                stats = agent.get_stats()
                tokens = stats["token_usage"]["total"]
                total_tokens += tokens
                if self.db:
                    self.db.save_metrics(self.run_id, agent.agent_id, role, {
                        "prompt_tokens": stats["token_usage"]["prompt"],
                        "completion_tokens": stats["token_usage"]["completion"],
                        "total_tokens": tokens,
                        "task_count": len(subtasks),
                    })

            # Save messages
            if self.db:
                messages = await self.shared_state.get_all_messages()
                for msg in messages:
                    self.db.save_message(self.run_id, msg)

            if self.db:
                self.db.complete_run(self.run_id, final_output[:10000], total_tokens)

            elapsed = time.time() - self.start_time
            logger.info("Swarm run %s completed in %.1fs (tokens: %d)", self.run_id, elapsed, total_tokens)

            return final_output

        except Exception as exc:
            logger.error("Swarm run failed: %s", exc)
            if self.db:
                self.db.fail_run(self.run_id, str(exc))
            raise
        finally:
            await self.cleanup()

    async def cleanup(self) -> None:
        """Clean up agent resources."""
        for agent in self.agents.values():
            try:
                await agent.close()
            except Exception:
                pass
        if self.db:
            self.db.close()

    def get_status(self) -> dict:
        """Get current orchestrator status."""
        return {
            "run_id": self.run_id,
            "elapsed": time.time() - self.start_time if self.start_time else 0,
            "agents": {role: agent.get_stats() for role, agent in self.agents.items()},
            "task_results_count": len(self.task_results),
        }
