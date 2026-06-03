"""Tester agent: writes and runs tests, measures coverage, reports results."""

import json
import logging
import subprocess
import os
from typing import Any

from .agent_base import BaseAgent, Tool

logger = logging.getLogger(__name__)

TESTER_PROMPT = """You are an expert software tester. Your job is to:
1. Write comprehensive test suites for code
2. Run tests and analyze results
3. Measure code coverage
4. Identify edge cases and boundary conditions
5. Report bugs found during testing

When testing:
- Write unit tests, integration tests, and edge case tests
- Use appropriate testing frameworks (pytest for Python, jest for JS)
- Aim for high coverage of critical paths
- Test both happy paths and error conditions
- Document test cases and expected behavior

Output format: Test files, test results, coverage report, and bug findings.
"""


class TesterAgent(BaseAgent):
    """Agent specialized in writing and running tests."""

    def __init__(self, agent_id: str = "tester", **kwargs):
        defaults = {
            "role": "tester",
            "system_prompt": TESTER_PROMPT,
        }
        defaults.update(kwargs)
        super().__init__(agent_id=agent_id, **defaults)

        self.register_tool(Tool(
            name="write_tests",
            description="Write test code to a file.",
            func=self._tool_write_tests,
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Test file path"},
                    "test_code": {"type": "string", "description": "Test code content"},
                },
                "required": ["filename", "test_code"],
            },
        ))
        self.register_tool(Tool(
            name="run_tests",
            description="Execute tests and return results.",
            func=self._tool_run_tests,
            parameters={
                "type": "object",
                "properties": {
                    "test_file": {"type": "string", "description": "Test file to run"},
                    "framework": {"type": "string", "description": "Testing framework (pytest, unittest)"},
                },
                "required": ["test_file"],
            },
        ))
        self.register_tool(Tool(
            name="measure_coverage",
            description="Measure code coverage for a module.",
            func=self._tool_measure_coverage,
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Module or file to measure"},
                },
                "required": ["target"],
            },
        ))

    async def execute(self, task: dict) -> dict:
        """Execute a testing task."""
        description = task.get("description", "")
        title = task.get("title", "Testing Task")

        # Gather code from previous results
        code_content = ""
        if self.shared_state:
            results = await self.shared_state.get_all_results()
            for key, value in results.items():
                if "code:" in key and isinstance(value, dict):
                    code_content += f"\n--- {key} ---\n{value.get('implementation', '')}\n"

        prompt = (
            f"Testing Task: {title}\n\n"
            f"Context: {description}\n\n"
        )
        if code_content:
            prompt += f"Code to test:\n{code_content}\n\n"
        prompt += (
            f"Write comprehensive tests, run them, and report results. "
            f"Cover edge cases and error conditions."
        )

        self.memory.add_long_term("current_task", title)
        result = await self.call_llm_with_tools_loop(prompt)

        test_results = {
            "task_title": title,
            "test_report": result,
            "status": "completed",
            "token_usage": self.token_usage.copy(),
        }

        if self.shared_state:
            await self.shared_state.store_result(f"tests:{title}", test_results, self.agent_id)

        return test_results

    async def _tool_write_tests(self, filename: str, test_code: str) -> str:
        """Write test code to a file."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-tester")
        os.makedirs(workdir, exist_ok=True)
        filepath = os.path.join(workdir, filename)
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else workdir, exist_ok=True)
        with open(filepath, "w") as f:
            f.write(test_code)
        return f"Tests written to {filepath}"

    async def _tool_run_tests(self, test_file: str, framework: str = "pytest") -> str:
        """Run tests and capture results."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-tester")
        filepath = os.path.join(workdir, test_file)
        if not os.path.exists(filepath):
            return f"Error: Test file not found: {filepath}"

        try:
            if framework == "pytest":
                cmd = ["python3", "-m", "pytest", filepath, "-v", "--tb=short"]
            elif framework == "unittest":
                cmd = ["python3", "-m", "unittest", filepath, "-v"]
            else:
                cmd = ["python3", filepath]

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, cwd=workdir,
            )
            output = ""
            if result.stdout:
                output += f"STDOUT:\n{result.stdout}\n"
            if result.stderr:
                output += f"STDERR:\n{result.stderr}\n"
            output += f"Exit code: {result.returncode}"
            return output
        except subprocess.TimeoutExpired:
            return "Error: Test execution timed out (60s limit)"
        except Exception as exc:
            return f"Error running tests: {exc}"

    async def _tool_measure_coverage(self, target: str) -> str:
        """Measure code coverage."""
        workdir = self.llm_config.get("workdir", "/tmp/agent-swarm-tester")
        try:
            result = subprocess.run(
                ["python3", "-m", "pytest", "--cov=" + target, "--cov-report=term-missing", target],
                capture_output=True, text=True, timeout=60, cwd=workdir,
            )
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\n{result.stderr}"
            return output or "No coverage data produced."
        except Exception as exc:
            return f"Error measuring coverage: {exc}"
