"""Base agent class for the swarm framework.

All specialized agents inherit from BaseAgent, which provides:
- LLM communication via OpenAI-compatible API
- Tool registration and invocation
- Short-term and long-term memory
- Async message passing via shared state
- Token usage tracking
"""

import json
import uuid
import time
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)


class AgentMemory:
    """In-memory store for an agent's working context."""

    def __init__(self, max_short_term: int = 50):
        self.short_term: list[dict] = []  # recent conversation turns
        self.long_term: list[dict] = []   # persistent notes
        self.max_short_term = max_short_term

    def add_short_term(self, role: str, content: str) -> None:
        self.short_term.append({"role": role, "content": content, "ts": time.time()})
        if len(self.short_term) > self.max_short_term:
            self.short_term = self.short_term[-self.max_short_term:]

    def add_long_term(self, key: str, value: str) -> None:
        self.long_term.append({"key": key, "value": value, "ts": time.time()})

    def get_context_messages(self) -> list[dict]:
        """Return messages formatted for the LLM API."""
        msgs = []
        if self.long_term:
            notes = "\n".join(f"- {n['key']}: {n['value']}" for n in self.long_term[-10:])
            msgs.append({"role": "system", "content": f"Persistent notes:\n{notes}"})
        for entry in self.short_term:
            msgs.append({"role": entry["role"], "content": entry["content"]})
        return msgs

    def clear_short_term(self) -> None:
        self.short_term.clear()

    def to_dict(self) -> dict:
        return {"short_term": self.short_term, "long_term": self.long_term}

    def load_dict(self, data: dict) -> None:
        self.short_term = data.get("short_term", [])
        self.long_term = data.get("long_term", [])


class Tool:
    """A tool that an agent can invoke."""

    def __init__(self, name: str, description: str, func, parameters: dict | None = None):
        self.name = name
        self.description = description
        self.func = func
        self.parameters = parameters or {}

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class BaseAgent(ABC):
    """Abstract base class for all swarm agents."""

    def __init__(
        self,
        agent_id: str | None = None,
        role: str = "assistant",
        system_prompt: str = "",
        llm_config: dict | None = None,
        tools: list[Tool] | None = None,
        shared_state: Any = None,
        constraints: list[str] | None = None,
    ):
        self.agent_id = agent_id or f"{role}-{uuid.uuid4().hex[:8]}"
        self.role = role
        self.system_prompt = system_prompt
        self.llm_config = llm_config or {}
        self.tools: dict[str, Tool] = {}
        self.memory = AgentMemory()
        self.shared_state = shared_state
        self.constraints = constraints or []
        self.token_usage = {"prompt": 0, "completion": 0, "total": 0}
        self.status = "idle"  # idle, running, done, error
        self._session: aiohttp.ClientSession | None = None

        for tool in (tools or []):
            self.register_tool(tool)

        # Register built-in tools
        self.register_tool(Tool(
            name="send_message",
            description="Send a message to another agent via shared state.",
            func=self._tool_send_message,
            parameters={
                "type": "object",
                "properties": {
                    "target_agent": {"type": "string", "description": "Agent ID to message"},
                    "message": {"type": "string", "description": "Message content"},
                },
                "required": ["target_agent", "message"],
            },
        ))
        self.register_tool(Tool(
            name="store_result",
            description="Store a result in the shared results store.",
            func=self._tool_store_result,
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Result key"},
                    "value": {"type": "string", "description": "Result value (JSON string)"},
                },
                "required": ["key", "value"],
            },
        ))

    def register_tool(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _build_messages(self, user_prompt: str) -> list[dict]:
        messages = []
        if self.system_prompt:
            system_content = self.system_prompt
            if self.constraints:
                system_content += "\n\nConstraints:\n" + "\n".join(f"- {c}" for c in self.constraints)
            messages.append({"role": "system", "content": system_content})
        messages.extend(self.memory.get_context_messages())
        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def call_llm(
        self,
        prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_tools: bool = True,
    ) -> dict:
        """Call the LLM with the given prompt and return the response."""
        session = await self._ensure_session()
        base_url = self.llm_config.get("base_url", "https://api.openai.com/v1")
        api_key = self.llm_config.get("api_key", "")
        model = self.llm_config.get("model", "gpt-4o-mini")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages = self._build_messages(prompt)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature or self.llm_config.get("temperature", 0.7),
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        tool_schemas = [t.to_openai_schema() for t in self.tools.values()]
        if use_tools and tool_schemas:
            payload["tools"] = tool_schemas
            payload["tool_choice"] = "auto"

        url = f"{base_url}/chat/completions"

        try:
            async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"LLM API error {resp.status}: {body}")
                data = await resp.json()
        except aiohttp.ClientError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        # Track tokens
        usage = data.get("usage", {})
        self.token_usage["prompt"] += usage.get("prompt_tokens", 0)
        self.token_usage["completion"] += usage.get("completion_tokens", 0)
        self.token_usage["total"] += usage.get("total_tokens", 0)

        choice = data["choices"][0]
        message = choice["message"]

        # Handle tool calls
        if message.get("tool_calls"):
            tool_results = []
            for tc in message["tool_calls"]:
                func_name = tc["function"]["name"]
                func_args = json.loads(tc["function"]["arguments"])
                tool = self.tools.get(func_name)
                if tool:
                    result = await tool.func(**func_args) if asyncio.iscoroutinefunction(tool.func) else tool.func(**func_args)
                    tool_results.append({
                        "tool_call_id": tc["id"],
                        "role": "tool",
                        "content": str(result),
                    })
            return {
                "content": message.get("content", ""),
                "tool_calls": message["tool_calls"],
                "tool_results": tool_results,
                "finish_reason": choice.get("finish_reason", "stop"),
            }

        return {
            "content": message.get("content", ""),
            "tool_calls": None,
            "tool_results": None,
            "finish_reason": choice.get("finish_reason", "stop"),
        }

    async def call_llm_with_tools_loop(
        self, prompt: str, max_rounds: int = 5
    ) -> str:
        """Call LLM and process tool calls iteratively until done."""
        self.memory.add_short_term("user", prompt)
        current_prompt = prompt

        for _ in range(max_rounds):
            response = await self.call_llm(current_prompt)

            if response["content"]:
                self.memory.add_short_term("assistant", response["content"])

            if response["tool_calls"] is None:
                return response["content"]

            # Process tool results and continue
            for tr in response["tool_results"]:
                self.memory.add_short_term("tool", tr["content"])

            current_prompt = "Continue processing. Use the tool results above."

        return response.get("content", "Max tool rounds reached.")

    # ---- Built-in tool implementations ----

    async def _tool_send_message(self, target_agent: str, message: str) -> str:
        if self.shared_state:
            await self.shared_state.send_message(self.agent_id, target_agent, message)
            return f"Message sent to {target_agent}"
        return "No shared state available"

    async def _tool_store_result(self, key: str, value: str) -> str:
        if self.shared_state:
            await self.shared_state.store_result(key, value, self.agent_id)
            return f"Result stored under key '{key}'"
        return "No shared state available"

    @abstractmethod
    async def execute(self, task: dict) -> dict:
        """Execute a task and return the result. Must be implemented by subclasses."""
        ...

    def get_stats(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "status": self.status,
            "token_usage": self.token_usage.copy(),
        }

    async def run(self, task: dict) -> dict:
        """Run a task with status tracking."""
        self.status = "running"
        try:
            result = await self.execute(task)
            self.status = "done"
            return result
        except Exception as exc:
            self.status = "error"
            logger.error("Agent %s error: %s", self.agent_id, exc)
            return {"status": "error", "error": str(exc)}
