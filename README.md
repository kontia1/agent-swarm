"""
    _                    _           ____                            _
   / \   __ _  ___ _ __ | |_ _   _ / ___|_      ____ _ _ __ ___ _| |__   __ ___      __
  / _ \ / _` |/ _ \ '_ \| __| | | | |  _\ \ /\ / / _` | '__/ __| '_ \ / _` \ \ /\ / /
 / ___ \ (_| |  __/ |_) | |_| |_| | |_| |\ V  V / (_| | | | (__| | | | (_| |\ V  V /
/_/   \_\__, |\___| .__/ \__|\__, |\____| \_/\_/ \__,_|_|  \___|_| |_|\__,_| \_/\_/
        |___/    |_|         |___/
=====================================================================================

A multi-agent coordination framework where specialized AI agents collaborate
to complete complex tasks through shared state, delegation, and synthesis.
"""


# Agent Swarm

Multi-agent coordination framework for LLM-powered task execution.

Specialized agents (Researcher, Coder, Reviewer, Tester, Analyst) collaborate
through an Orchestrator that decomposes tasks, manages dependencies, runs
subtasks in parallel, and synthesizes final results.


## Architecture

```
                        +------------------+
                        |   Orchestrator   |
                        | (task coordinator)|
                        +--------+---------+
                                 |
                    decomposes task into subtasks
                                 |
               +-----------------+-----------------+
               |                 |                 |
        +------+-----+   +------+------+   +------+------+
        | Researcher  |   |    Coder    |   |   Analyst   |
        | (research)  |   | (implement) |   |  (analyze)  |
        +------+------+   +------+------+   +------+------+
               |                 |                 |
               +--------+--------+--------+--------+
                        |  shared state   |
                        | (messages,      |
                        |  results,       |
                        |  task queue)    |
                        +--------+--------+
                                 |
                     +-----------+-----------+
                     |                       |
              +------+------+        +------+------+
              |   Reviewer  |        |   Tester    |
              | (code review)|       | (testing)   |
              +-------------+        +-------------+
                                 |
                        +--------+---------+
                        |   Synthesizer    |
                        | (combine output) |
                        +------------------+
```


## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy and edit configuration
cp .env.example .env
cp config.example.yaml config.yaml

# Set your API key
export SWARM_API_KEY=sk-your-key-here

# Run a task
python cli.py run "Build a REST API for managing a todo list with CRUD operations"

# Decompose a task without executing
python cli.py define "Create a web scraper for news articles"

# List available agents
python cli.py agents

# View task history
python cli.py history
```


## CLI Commands

```
agent-swarm run [TASK]       Execute a task with the agent swarm
agent-swarm define [TASK]    Decompose a task into subtasks (dry run)
agent-swarm agents           List available agents and their capabilities
agent-swarm tasks [--run-id] Show tasks for a specific run
agent-swarm history          Show past swarm runs with metrics
```

### Run Options

```bash
# Run with specific config
python cli.py run --config config.yaml "your task"

# Run with debug logging
python cli.py run --log-level DEBUG "your task"
```

### History Options

```bash
# Search past runs
python cli.py history --search "API"

# Show detailed run info
python cli.py history --detail RUN_ID

# Limit results
python cli.py history --limit 5
```


## Agents

| Agent      | Role                                      | Tools                              |
|------------|-------------------------------------------|------------------------------------|
| Researcher | Research topics, read docs, extract info  | web_search, read_document, summarize|
| Coder      | Write code, implement features, fix bugs  | write_code, run_code, read_code    |
| Reviewer   | Review code for bugs, security, style     | read_code_for_review, search_pattern|
| Tester     | Write and run tests, measure coverage     | write_tests, run_tests, measure_coverage|
| Analyst    | Analyze data, generate insights           | collect_data, compute_metrics      |


## Configuration

Configuration is loaded from (in order of priority):
1. CLI `--config` flag
2. `config.yaml` in current directory
3. `~/.agent-swarm/config.yaml`
4. Environment variables

### Environment Variables

| Variable           | Description                    | Default                    |
|--------------------|--------------------------------|----------------------------|
| `SWARM_API_KEY`    | API key for LLM provider      | (required)                 |
| `SWARM_BASE_URL`   | OpenAI-compatible API base URL | https://api.openai.com/v1  |
| `SWARM_MODEL`      | Default model for all agents   | gpt-4o-mini                |
| `SWARM_TEMPERATURE`| Default temperature            | 0.7                        |
| `SWARM_DB_PATH`    | SQLite database path           | swarm.db                   |
| `SWARM_LOG_LEVEL`  | Logging level                  | INFO                       |
| `SWARM_MAX_PARALLEL`| Max concurrent agents         | 4                          |

### YAML Configuration

See `config.example.yaml` for the full configuration reference. Key features:
- Per-agent model overrides
- Per-agent tool permissions
- Per-agent system prompt customization
- Per-agent constraints


## How It Works

1. **Decomposition**: The Orchestrator uses an LLM to break the task into subtasks
   with dependencies and agent assignments.

2. **Agent Spawning**: Only the agents needed for the task are created.

3. **Dependency-Aware Execution**: Tasks are executed respecting dependency order.
   Independent tasks run in parallel up to the configured concurrency limit.

4. **Shared State**: Agents communicate through a shared state that includes:
   - Task queue with priority
   - Results store
   - Message bus for agent-to-agent communication
   - Context passing

5. **Synthesis**: All agent outputs are combined into a coherent final deliverable
   by the Synthesizer.

6. **Persistence**: All runs, tasks, results, and token usage are stored in SQLite
   for history and analysis.


## Task Dependency Graph

Tasks can declare dependencies on other tasks. The orchestrator resolves these
and runs independent tasks in parallel:

```
[research:API-design] ----+
                          |
[research:patterns] ------+---> [code:implement] ---> [review:code] ---> [test:unit]
                          |                              |
                          +------------------------------+---> [analysis:quality]
```


## Token Tracking

Per-agent token usage is tracked and persisted:
- Prompt tokens per agent
- Completion tokens per agent
- Total cost attribution per run
- Historical token usage across runs

View with:
```bash
python cli.py history --detail RUN_ID
```


## Programmatic Usage

```python
import asyncio
from src.config import load_config
from src.orchestrator import Orchestrator

async def main():
    config = load_config("config.yaml")
    orchestrator = Orchestrator(config)
    result = await orchestrator.run("Build a calculator library with tests")
    print(result)

asyncio.run(main())
```


## Database Schema

SQLite tables:
- `runs` - Swarm execution runs with status and final output
- `agent_tasks` - Individual subtasks with agent assignments and results
- `agent_metrics` - Per-agent token usage and performance metrics
- `messages` - Inter-agent message history


## License

MIT
