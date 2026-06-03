"""Synthesizer: combines all agent outputs into a final deliverable.

Collects results from all completed tasks, uses the LLM to produce a coherent
final report or codebase.
"""

import json
import logging
from typing import Any

from .agent_base import BaseAgent
from .shared_state import SharedState

logger = logging.getLogger(__name__)

SYNTHESIZE_PROMPT = """You are a synthesis expert. Your job is to combine the outputs from multiple specialized agents into a single coherent deliverable.

You will receive:
1. The original task description
2. Results from each agent that participated

Produce a well-structured final output that:
- Integrates all agent contributions coherently
- Resolves any contradictions between agent outputs
- Presents the work in a clear, organized format
- Highlights key findings, decisions, and outcomes
- Notes any unresolved issues or caveats

Return your synthesis as a well-formatted document.
"""


class Synthesizer:
    """Combines agent outputs into a final deliverable."""

    def __init__(self, shared_state: SharedState, llm_config: dict):
        self.shared_state = shared_state
        self.llm_config = llm_config

    async def synthesize(self, original_task: str, task_results: dict[str, Any] | None = None) -> str:
        """Synthesize all agent outputs into a final deliverable."""
        if task_results is None:
            task_results = await self.shared_state.get_all_results()

        # Build the context from all results
        results_text = ""
        for key, value in task_results.items():
            if isinstance(value, dict):
                value_str = json.dumps(value, indent=2)
            else:
                value_str = str(value)
            results_text += f"\n--- {key} ---\n{value_str}\n"

        # Get inter-agent messages for additional context
        messages = await self.shared_state.get_all_messages()
        msg_text = ""
        if messages:
            msg_text = "\n--- Inter-agent Messages ---\n"
            for msg in messages[-20:]:  # last 20 messages
                msg_text += f"[{msg['sender']} -> {msg['receiver']}]: {msg['content']}\n"

        agent = BaseAgent.__new__(BaseAgent)
        agent.agent_id = "synthesizer"
        agent.role = "synthesizer"
        agent.system_prompt = SYNTHESIZE_PROMPT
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

        prompt = (
            f"Original task:\n{original_task}\n\n"
            f"Agent Results:\n{results_text}\n"
            f"{msg_text}\n\n"
            f"Please synthesize all of the above into a coherent final deliverable."
        )

        response = await agent.call_llm(prompt, use_tools=False)
        await agent.close()

        return response.get("content", "No synthesis produced.")


class SimpleSynthesizer:
    """Fallback synthesizer that produces a structured report without LLM calls."""

    def __init__(self, shared_state: SharedState):
        self.shared_state = shared_state

    async def synthesize(self, original_task: str, task_results: dict[str, Any] | None = None) -> str:
        if task_results is None:
            task_results = await self.shared_state.get_all_results()

        sections = [
            "=" * 60,
            "AGENT SWARM - EXECUTION REPORT",
            "=" * 60,
            "",
            "ORIGINAL TASK:",
            original_task,
            "",
            "-" * 40,
            "AGENT RESULTS:",
            "-" * 40,
        ]

        for key, value in task_results.items():
            sections.append(f"\n[{key}]")
            if isinstance(value, dict):
                sections.append(json.dumps(value, indent=2))
            else:
                sections.append(str(value))
            sections.append("")

        sections.extend([
            "-" * 40,
            "SUMMARY",
            "-" * 40,
            f"Total results collected: {len(task_results)}",
            "=" * 60,
        ])

        return "\n".join(sections)
