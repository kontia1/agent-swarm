"""Coder agent: writes code, implements features, fixes bugs."""

import json
import logging
import subprocess
import tempfile
import os
from typing import Any

from .agent_base import BaseAgent, Tool

logger = logging.getLogger(__name__)

CODER_PROMPT = """You are an expert software developer. Your job is to:
1. Write clean, well-structured code
2. Implement features according to specifications
3. Fix bugs identified by reviewers or testers
4. Follow best practices and coding standards
5. Write clear comments and documentation

When you receive a coding task:
- Analyze the requirements carefully
- Design the implementation approach
- Write the code with proper error handling
- Include inline comments for complex logic
- Provide usage examples when appropriate

Output format: Provide complete, working code files with clear file paths.
"""


class CoderAgent(BaseAgent):
    """Agent specialized in writing and debugging code."""

    def __init__(self, agent_id: str = "coder", **kwargs):
        defaults = {
            "role": "coder",
            "system_prompt": CODER_PROMPT,
        }
        defaults.update(kwargs)
        super().__init__(agent_id=agent_id, **defaults)

        # Register coding tools
        self.register_tool(Tool(
            name="write_code",
            description="Write code to a file.",
            func=self._tool_write_code,
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File path to write"},
                    "code": {"type": "string", "description": "Code content"},
                    "language": {"type": "string", "description": "Programming language"},
                },
                "required": ["filename", "code"],
            },
        ))
        self.register_tool(Tool(
            name="run_code",
            description="Execute code and return output.",
            func=self._tool_run_code,
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File to execute"},
                    "language": {"type": "string", "description": "Programming language"},
                },
                "required": ["filename"],
            },
        ))
        self.register_tool(Tool(
            name="read_code",
            description="Read existing code from a file.",
            func=self._tool_read_code,
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "File path to read"},
                },
                "required": ["filename"],
            },
        ))

    async def execute(self, task: dict) -> dict:
        """Execute a coding task."""
        description = task.get("description", "")
        title = task.get("title", "Coding Task")

        prompt = (
            f"Coding Task: {title}\n\n"
            f"Requirements: {description}\n\n"
            f"Write the implementation. Use your tools to create and test the code. "
            f"Ensure the code is complete and working."
        )

        self.memory.add_long_term("current_task", title)
        result = await self.call_llm_with_tools_loop(prompt)

        output = {
            "task_title": title,
            "implementation": result,
            "status": "completed",
            "token_usage": self.token_usage.copy(),
        }

        if self.shared_state:
            await self.shared_state.store_result(f"code:{title}", output, self.agent_id)

        return output

    async def _tool_write_code(self, filename: str, code: str, language: str = "python") -> str:
        """Write code to a temporary file."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-coder")
        os.makedirs(workdir, exist_ok=True)
        filepath = os.path.join(workdir, filename)
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else workdir, exist_ok=True)
        with open(filepath, "w") as f:
            f.write(code)
        logger.info("Wrote code to %s", filepath)
        return f"Code written to {filepath}"

    async def _tool_run_code(self, filename: str, language: str = "python") -> str:
        """Execute a code file and capture output."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-coder")
        filepath = os.path.join(workdir, filename)
        if not os.path.exists(filepath):
            return f"Error: File not found: {filepath}"

        try:
            if language == "python":
                result = subprocess.run(
                    ["python3", filepath],
                    capture_output=True, text=True, timeout=30, cwd=workdir,
                )
            elif language in ("javascript", "js"):
                result = subprocess.run(
                    ["node", filepath],
                    capture_output=True, text=True, timeout=30, cwd=workdir,
                )
            else:
                return f"Unsupported language for execution: {language}"

            output = ""
            if result.stdout:
                output += f"STDOUT:\n{result.stdout}\n"
            if result.stderr:
                output += f"STDERR:\n{result.stderr}\n"
            output += f"Exit code: {result.returncode}"
            return output
        except subprocess.TimeoutExpired:
            return "Error: Execution timed out (30s limit)"
        except Exception as exc:
            return f"Error executing code: {exc}"

    async def _tool_read_code(self, filename: str) -> str:
        """Read code from a file."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-coder")
        filepath = os.path.join(workdir, filename)
        try:
            with open(filepath, "r") as f:
                return f.read()[:10000]
        except FileNotFoundError:
            return f"Error: File not found: {filepath}"
        except Exception as exc:
            return f"Error reading file: {exc}"
