"""Analyst agent: analyzes data, generates insights, creates reports."""

import json
import logging
from typing import Any

from .agent_base import BaseAgent, Tool

logger = logging.getLogger(__name__)

ANALYST_PROMPT = """You are an expert data analyst. Your job is to:
1. Analyze data and results from other agents
2. Identify patterns, trends, and anomalies
3. Generate actionable insights
4. Create clear reports and summaries
5. Provide data-driven recommendations

When analyzing:
- Use structured analysis methods
- Quantify findings when possible
- Present data clearly with appropriate formatting
- Distinguish between facts, inferences, and speculation
- Highlight key metrics and KPIs

Output format: Structured analysis with findings, metrics, and recommendations.
"""


class AnalystAgent(BaseAgent):
    """Agent specialized in data analysis and insight generation."""

    def __init__(self, agent_id: str = "analyst", **kwargs):
        defaults = {
            "role": "analyst",
            "system_prompt": ANALYST_PROMPT,
        }
        defaults.update(kwargs)
        super().__init__(agent_id=agent_id, **defaults)

        self.register_tool(Tool(
            name="collect_data",
            description="Collect data from shared results store.",
            func=self._tool_collect_data,
            parameters={
                "type": "object",
                "properties": {
                    "filter_key": {"type": "string", "description": "Key pattern to filter results"},
                },
                "required": [],
            },
        ))
        self.register_tool(Tool(
            name="compute_metrics",
            description="Compute metrics from collected data.",
            func=self._tool_compute_metrics,
            parameters={
                "type": "object",
                "properties": {
                    "data": {"type": "string", "description": "JSON data to analyze"},
                    "metrics": {"type": "string", "description": "Comma-separated metric names"},
                },
                "required": ["data"],
            },
        ))

    async def execute(self, task: dict) -> dict:
        """Execute an analysis task."""
        description = task.get("description", "")
        title = task.get("title", "Analysis Task")

        # Gather all available data
        data_context = ""
        if self.shared_state:
            results = await self.shared_state.get_all_results()
            data_context = json.dumps(results, indent=2, default=str)[:8000]

        prompt = (
            f"Analysis Task: {title}\n\n"
            f"Objective: {description}\n\n"
        )
        if data_context:
            prompt += f"Available Data:\n{data_context}\n\n"
        prompt += (
            f"Analyze the data, identify patterns and insights, "
            f"and produce a structured analysis report with recommendations."
        )

        self.memory.add_long_term("current_task", title)
        result = await self.call_llm_with_tools_loop(prompt)

        analysis = {
            "task_title": title,
            "analysis": result,
            "status": "completed",
            "token_usage": self.token_usage.copy(),
        }

        if self.shared_state:
            await self.shared_state.store_result(f"analysis:{title}", analysis, self.agent_id)

        return analysis

    async def _tool_collect_data(self, filter_key: str = "") -> str:
        """Collect data from the shared state."""
        if not self.shared_state:
            return "No shared state available."
        results = await self.shared_state.get_all_results()
        if filter_key:
            results = {k: v for k, v in results.items() if filter_key in k}
        return json.dumps(results, indent=2, default=str)[:5000]

    async def _tool_compute_metrics(self, data: str, metrics: str = "count,summary") -> str:
        """Compute basic metrics from data."""
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            return "Error: Invalid JSON data"

        result = {}
        if "count" in metrics:
            result["count"] = len(parsed) if isinstance(parsed, (list, dict)) else 1
        if "summary" in metrics:
            if isinstance(parsed, dict):
                result["keys"] = list(parsed.keys())
                result["size"] = len(str(parsed))
        if "types" in metrics:
            if isinstance(parsed, dict):
                result["types"] = {k: type(v).__name__ for k, v in list(parsed.items())[:20]}

        return json.dumps(result, indent=2)
