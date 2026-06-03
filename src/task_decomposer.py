"""Task decomposer: uses LLM to break complex tasks into subtasks.

Takes a high-level task description and produces a dependency graph of subtasks,
each assigned to a specific agent type.
"""

import json
import uuid
import logging
from typing import Any

from .agent_base import BaseAgent
from .shared_state import SharedState, TaskItem

logger = logging.getLogger(__name__)

DECOMPOSE_SYSTEM_PROMPT = """You are a task decomposition expert. Given a complex task, break it into smaller subtasks that can be assigned to specialized agents.

Available agent types:
- researcher: Researches topics, reads documentation, extracts information
- coder: Writes code, implements features, fixes bugs
- reviewer: Reviews code for bugs, security issues, style problems
- tester: Writes and runs tests, measures coverage, reports results
- analyst: Analyzes data, generates insights, creates reports

For each subtask, specify:
1. task_id: short unique identifier
2. title: brief title
3. description: detailed description of what needs to be done
4. agent_type: which agent should handle it
5. dependencies: list of task_ids that must complete before this one starts (empty list if independent)

Return ONLY valid JSON in this format:
{
  "subtasks": [
    {
      "task_id": "...",
      "title": "...",
      "description": "...",
      "agent_type": "...",
      "dependencies": [],
      "priority": 0
    }
  ]
}

Guidelines:
- Start with research tasks if the task requires domain knowledge
- Coding tasks should follow research, preceded by any needed design decisions
- Review tasks depend on coding tasks being complete
- Testing tasks depend on coding tasks being complete
- Analysis tasks can run in parallel with review/testing
- Maximize parallelism: independent tasks should have no dependencies
- Keep subtasks focused and specific
"""


class TaskDecomposer:
    """Decomposes complex tasks into a subtask dependency graph using an LLM."""

    def __init__(self, shared_state: SharedState, llm_config: dict):
        self.shared_state = shared_state
        self.llm_config = llm_config

    async def decompose(self, task_description: str, context: str = "") -> list[TaskItem]:
        """Decompose a task into subtasks and register them in shared state."""
        agent = BaseAgent.__new__(BaseAgent)
        agent.agent_id = "decomposer"
        agent.role = "decomposer"
        agent.system_prompt = DECOMPOSE_SYSTEM_PROMPT
        agent.llm_config = self.llm_config
        agent.tools = {}
        agent.memory = type("M", (), {
            "get_context_messages": lambda self: [],
            "short_term": [],
            "long_term": [],
        })()
        agent.token_usage = {"prompt": 0, "completion": 0, "total": 0}
        agent._session = None
        agent.constraints = []
        agent.shared_state = self.shared_state
        agent.status = "idle"

        prompt = f"Decompose this task into subtasks:\n\n{task_description}"
        if context:
            prompt += f"\n\nAdditional context:\n{context}"

        response = await agent.call_llm(prompt, use_tools=False)
        await agent.close()

        content = response.get("content", "")
        subtasks = self._parse_response(content)

        # Convert to TaskItem objects and register
        task_items = []
        for st in subtasks:
            item = TaskItem(
                task_id=st.get("task_id", uuid.uuid4().hex[:8]),
                title=st.get("title", "Untitled"),
                description=st.get("description", ""),
                assigned_agent=st.get("agent_type", "coder"),
                dependencies=st.get("dependencies", []),
                priority=st.get("priority", 0),
            )
            await self.shared_state.add_task(item)
            task_items.append(item)

        logger.info("Decomposed task into %d subtasks", len(task_items))
        return task_items

    def _parse_response(self, content: str) -> list[dict]:
        """Parse the LLM response to extract subtask definitions."""
        # Try to extract JSON from the response
        content = content.strip()

        # Handle markdown code blocks
        if "```json" in content:
            start = content.index("```json") + 7
            end = content.index("```", start)
            content = content[start:end].strip()
        elif "```" in content:
            start = content.index("```") + 3
            end = content.index("```", start)
            content = content[start:end].strip()

        try:
            data = json.loads(content)
            return data.get("subtasks", [])
        except json.JSONDecodeError:
            logger.warning("Failed to parse decomposition JSON, using raw text")
            # Fallback: single task
            return [{
                "task_id": uuid.uuid4().hex[:8],
                "title": "Execute task",
                "description": content,
                "agent_type": "coder",
                "dependencies": [],
                "priority": 0,
            }]


def decompose_sync(task_description: str, llm_config: dict, context: str = "") -> list[dict]:
    """Synchronous helper for CLI usage."""
    import asyncio
    state = SharedState()
    decomposer = TaskDecomposer(state, llm_config)
    items = asyncio.run(decomposer.decompose(task_description, context))
    return [item.to_dict() for item in items]
