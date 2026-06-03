"""Researcher agent: researches topics, reads docs, extracts information."""

import json
import logging
from typing import Any

from .agent_base import BaseAgent, Tool

logger = logging.getLogger(__name__)

RESEARCHER_PROMPT = """You are a research specialist. Your job is to:
1. Investigate topics thoroughly
2. Find relevant documentation and resources
3. Extract key information and insights
4. Organize findings into clear, structured reports

When you receive a research task:
- Break it into sub-questions to investigate
- Use available tools to search and read
- Synthesize your findings into a comprehensive report
- Cite sources and note confidence levels
- Flag any uncertainties or conflicting information

Always produce structured, well-organized research output.
"""


class ResearcherAgent(BaseAgent):
    """Agent specialized in research and information gathering."""

    def __init__(self, agent_id: str = "researcher", **kwargs):
        defaults = {
            "role": "researcher",
            "system_prompt": RESEARCHER_PROMPT,
        }
        defaults.update(kwargs)
        super().__init__(agent_id=agent_id, **defaults)

        # Register research tools
        self.register_tool(Tool(
            name="web_search",
            description="Search the web for information on a topic.",
            func=self._tool_web_search,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        ))
        self.register_tool(Tool(
            name="read_document",
            description="Read and extract content from a document or URL.",
            func=self._tool_read_document,
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "URL or file path"},
                },
                "required": ["source"],
            },
        ))
        self.register_tool(Tool(
            name="summarize",
            description="Summarize a block of text, extracting key points.",
            func=self._tool_summarize,
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to summarize"},
                    "focus": {"type": "string", "description": "What aspects to focus on"},
                },
                "required": ["text"],
            },
        ))

    async def execute(self, task: dict) -> dict:
        """Execute a research task."""
        description = task.get("description", "")
        title = task.get("title", "Research Task")

        prompt = (
            f"Research Task: {title}\n\n"
            f"Details: {description}\n\n"
            f"Please conduct thorough research on this topic. "
            f"Use your tools to search, read documents, and gather information. "
            f"Produce a structured research report with findings, sources, and conclusions."
        )

        self.memory.add_long_term("current_task", title)
        result = await self.call_llm_with_tools_loop(prompt)

        findings = {
            "task_title": title,
            "report": result,
            "status": "completed",
            "token_usage": self.token_usage.copy(),
        }

        # Store in shared state
        if self.shared_state:
            await self.shared_state.store_result(f"research:{title}", findings, self.agent_id)

        return findings

    async def _tool_web_search(self, query: str) -> str:
        """Simulated web search tool."""
        logger.info("Researcher web search: %s", query)
        # In production, this would call a real search API
        return json.dumps({
            "query": query,
            "results": [
                {"title": f"Result for: {query}", "snippet": "Simulated search result.", "url": "https://example.com"},
            ],
            "note": "This is a simulated search result. Configure a real search API for production use.",
        })

    async def _tool_read_document(self, source: str) -> str:
        """Read a document or URL."""
        logger.info("Researcher reading document: %s", source)
        if source.startswith("http"):
            return f"Document content from {source}: [Simulated - configure aiohttp client for real URL fetching]"
        try:
            with open(source, "r") as f:
                return f.read()[:5000]
        except FileNotFoundError:
            return f"Error: File not found: {source}"
        except Exception as exc:
            return f"Error reading {source}: {exc}"

    async def _tool_summarize(self, text: str, focus: str = "") -> str:
        """Summarize text using the LLM."""
        prompt = f"Summarize the following text"
        if focus:
            prompt += f", focusing on {focus}"
        prompt += f":\n\n{text[:3000]}"
        response = await self.call_llm(prompt, use_tools=False)
        return response.get("content", "Unable to summarize.")
