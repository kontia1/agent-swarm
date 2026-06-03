"""Reviewer agent: analyzes code for bugs, security issues, and style problems."""

import json
import logging
from typing import Any

from .agent_base import BaseAgent, Tool

logger = logging.getLogger(__name__)

REVIEWER_PROMPT = """You are an expert code reviewer. Your job is to:
1. Analyze code for bugs and logical errors
2. Identify security vulnerabilities
3. Check for performance issues
4. Evaluate code style and best practices
5. Suggest specific improvements with examples

When reviewing code:
- Be thorough but constructive
- Categorize issues by severity (critical, warning, info)
- Provide specific line references when possible
- Suggest concrete fixes, not just problems
- Consider edge cases and error handling

Output format: Structured review with categorized findings and recommendations.
"""


class ReviewerAgent(BaseAgent):
    """Agent specialized in code review."""

    def __init__(self, agent_id: str = "reviewer", **kwargs):
        defaults = {
            "role": "reviewer",
            "system_prompt": REVIEWER_PROMPT,
        }
        defaults.update(kwargs)
        super().__init__(agent_id=agent_id, **defaults)

        self.register_tool(Tool(
            name="read_code_for_review",
            description="Read code that needs to be reviewed.",
            func=self._tool_read_code,
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File to review"},
                    "code": {"type": "string", "description": "Code content to review directly"},
                },
                "required": [],
            },
        ))
        self.register_tool(Tool(
            name="search_pattern",
            description="Search for potentially problematic patterns in code.",
            func=self._tool_search_pattern,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Pattern to search for"},
                    "code": {"type": "string", "description": "Code to search in"},
                },
                "required": ["pattern", "code"],
            },
        ))

    async def execute(self, task: dict) -> dict:
        """Execute a code review task."""
        description = task.get("description", "")
        title = task.get("title", "Code Review")

        # Check for code from dependent tasks
        code_content = ""
        if self.shared_state:
            # Try to find coder results
            results = await self.shared_state.get_all_results()
            for key, value in results.items():
                if "code:" in key and isinstance(value, dict):
                    code_content += f"\n--- {key} ---\n{value.get('implementation', '')}\n"

        prompt = (
            f"Code Review Task: {title}\n\n"
            f"Context: {description}\n\n"
        )
        if code_content:
            prompt += f"Code to review:\n{code_content}\n\n"
        prompt += (
            f"Please perform a thorough code review. "
            f"Identify bugs, security issues, performance problems, and style concerns. "
            f"Categorize each finding by severity."
        )

        self.memory.add_long_term("current_task", title)
        result = await self.call_llm_with_tools_loop(prompt)

        findings = {
            "task_title": title,
            "review": result,
            "status": "completed",
            "token_usage": self.token_usage.copy(),
        }

        if self.shared_state:
            await self.shared_state.store_result(f"review:{title}", findings, self.agent_id)

        return findings

    async def _tool_read_code(self, filename: str = "", code: str = "") -> str:
        """Read code for review."""
        if code:
            return code
        if filename:
            try:
                with open(filename, "r") as f:
                    return f.read()[:15000]
            except Exception as exc:
                return f"Error reading file: {exc}"
        return "No code provided for review."

    async def _tool_search_pattern(self, pattern: str, code: str) -> str:
        """Search for patterns in code."""
        import re
        matches = []
        for i, line in enumerate(code.split("\n"), 1):
            if re.search(pattern, line, re.IGNORECASE):
                matches.append(f"Line {i}: {line.strip()}")
        if matches:
            return f"Found {len(matches)} matches:\n" + "\n".join(matches[:20])
        return f"No matches found for pattern: {pattern}"
