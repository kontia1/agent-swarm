"""agent-swarm CLI: command-line interface for the multi-agent coordination framework.

Subcommands:
  run       - Execute a task with the swarm
  define    - Define a task from a file or stdin
  agents    - List available agents and their status
  tasks     - Show task decomposition for a run
  history   - Show past swarm runs and results
"""

import sys
import os
import json
import asyncio
import argparse
import logging
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config, Config
from src.orchestrator import Orchestrator
from src.database import Database
from src.shared_state import SharedState, TaskItem
from src.task_decomposer import TaskDecomposer


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> None:
    """Execute a task with the agent swarm."""
    config = load_config(args.config)
    setup_logging(args.log_level or config.get("swarm", "log_level", default="INFO"))

    task = args.task
    if not task:
        # Read from stdin
        print("Enter task description (Ctrl+D to finish):")
        task = sys.stdin.read().strip()
    if not task:
        print("Error: No task provided.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"AGENT SWARM - Starting Run")
    print(f"{'='*60}")
    print(f"Task: {task[:200]}{'...' if len(task) > 200 else ''}")
    print(f"{'='*60}\n")

    orchestrator = Orchestrator(config)
    result = asyncio.run(orchestrator.run(task))

    print(f"\n{'='*60}")
    print("FINAL OUTPUT")
    print(f"{'='*60}")
    print(result)
    print(f"{'='*60}")

    status = orchestrator.get_status()
    print(f"\nRun ID: {status['run_id']}")
    print(f"Elapsed: {status['elapsed']:.1f}s")
    for role, stats in status.get("agents", {}).items():
        tokens = stats.get("token_usage", {}).get("total", 0)
        print(f"  {role}: {stats['status']} | tokens: {tokens}")


def cmd_define(args: argparse.Namespace) -> None:
    """Define a task from a file and show decomposition."""
    config = load_config(args.config)
    setup_logging(args.log_level or "INFO")

    if args.file:
        with open(args.file, "r") as f:
            task = f.read().strip()
    elif args.task:
        task = args.task
    else:
        print("Enter task description (Ctrl+D to finish):")
        task = sys.stdin.read().strip()

    if not task:
        print("Error: No task provided.")
        sys.exit(1)

    print("Decomposing task...")
    state = SharedState()
    decomposer = TaskDecomposer(state, config.get_llm_config())
    subtasks = asyncio.run(decomposer.decompose(task))

    print(f"\nTask decomposed into {len(subtasks)} subtasks:\n")
    for i, st in enumerate(subtasks, 1):
        deps = ", ".join(st.dependencies) if st.dependencies else "none"
        print(f"  {i}. [{st.task_id}] {st.title}")
        print(f"     Agent: {st.assigned_agent} | Deps: {deps} | Priority: {st.priority}")
        print(f"     {st.description[:120]}")
        print()

    if args.json:
        output = [st.to_dict() for st in subtasks]
        print(json.dumps(output, indent=2))


def cmd_agents(args: argparse.Namespace) -> None:
    """List available agents and their capabilities."""
    config = load_config(args.config)

    from src.researcher import ResearcherAgent
    from src.coder import CoderAgent
    from src.reviewer import ReviewerAgent
    from src.tester import TesterAgent
    from src.analyst import AnalystAgent

    agents_info = {
        "researcher": {
            "class": ResearcherAgent,
            "description": "Researches topics, reads documentation, extracts information",
            "tools": ["web_search", "read_document", "summarize"],
        },
        "coder": {
            "class": CoderAgent,
            "description": "Writes code, implements features, fixes bugs",
            "tools": ["write_code", "run_code", "read_code"],
        },
        "reviewer": {
            "class": ReviewerAgent,
            "description": "Reviews code for bugs, security issues, style problems",
            "tools": ["read_code_for_review", "search_pattern"],
        },
        "tester": {
            "class": TesterAgent,
            "description": "Writes and runs tests, measures coverage, reports results",
            "tools": ["write_tests", "run_tests", "measure_coverage"],
        },
        "analyst": {
            "class": AnalystAgent,
            "description": "Analyzes data, generates insights, creates reports",
            "tools": ["collect_data", "compute_metrics"],
        },
    }

    enabled = config.get_enabled_agents()

    print(f"\n{'='*60}")
    print("AVAILABLE AGENTS")
    print(f"{'='*60}\n")

    for role, info in agents_info.items():
        agent_cfg = config.get_agent_config(role)
        is_enabled = role in enabled
        status = "ENABLED" if is_enabled else "DISABLED"
        model = agent_cfg.get("model") or config.get("llm", "model") or config.get("swarm", "default_model")

        print(f"  [{status}] {role.upper()}")
        print(f"    Description: {info['description']}")
        print(f"    Model: {model}")
        print(f"    Tools: {', '.join(info['tools'])}")
        if agent_cfg.get("constraints"):
            print(f"    Constraints: {', '.join(agent_cfg['constraints'])}")
        print()

    print(f"{'='*60}")
    print(f"Max parallel agents: {config.get('swarm', 'max_parallel_agents')}")


def cmd_tasks(args: argparse.Namespace) -> None:
    """Show tasks from a run."""
    config = load_config(args.config)
    db_path = config.get("swarm", "db_path", default="swarm.db")

    if not Path(db_path).exists():
        print(f"Error: Database not found at {db_path}")
        sys.exit(1)

    db = Database(db_path)
    db.connect()

    if args.run_id:
        tasks = db.get_tasks_for_run(args.run_id)
        run = db.get_run(args.run_id)
        if run:
            print(f"\nRun: {run['run_id']} | Status: {run['status']}")
            print(f"Task: {run['task_description'][:100]}")
        else:
            print(f"Run not found: {args.run_id}")
            db.close()
            sys.exit(1)
    else:
        # Show tasks from most recent run
        runs = db.get_runs(limit=1)
        if not runs:
            print("No runs found.")
            db.close()
            sys.exit(1)
        run = runs[0]
        tasks = db.get_tasks_for_run(run["run_id"])
        print(f"\nRun: {run['run_id']} | Status: {run['status']}")
        print(f"Task: {run['task_description'][:100]}")

    print(f"\nTasks ({len(tasks)}):\n")
    for t in tasks:
        deps = ", ".join(json.loads(t["dependencies"]) if isinstance(t["dependencies"], str) else t["dependencies"] or [])
        elapsed = ""
        if t.get("started_at") and t.get("completed_at"):
            elapsed = f" | {t['completed_at'] - t['started_at']:.1f}s"
        print(f"  [{t['status'].upper():^8}] {t['task_id']} -> {t['agent_id']}")
        print(f"           {t['title']}")
        if deps:
            print(f"           Depends on: {deps}")
        if elapsed:
            print(f"           Duration: {elapsed}")
        print()

    db.close()


def cmd_history(args: argparse.Namespace) -> None:
    """Show past swarm runs."""
    config = load_config(args.config)
    db_path = config.get("swarm", "db_path", default="swarm.db")

    if not Path(db_path).exists():
        print(f"Error: Database not found at {db_path}")
        sys.exit(1)

    db = Database(db_path)
    db.connect()

    limit = args.limit or 10
    if args.search:
        runs = db.search_runs(args.search, limit)
    else:
        runs = db.get_runs(limit)

    if not runs:
        print("No runs found.")
        db.close()
        sys.exit(0)

    print(f"\n{'='*60}")
    print(f"RUN HISTORY ({len(runs)} runs)")
    print(f"{'='*60}\n")

    for run in runs:
        elapsed = ""
        if run.get("started_at") and run.get("completed_at"):
            elapsed = f" | {run['completed_at'] - run['started_at']:.1f}s"
        tokens = f" | {run['total_tokens']} tokens" if run.get("total_tokens") else ""

        print(f"  [{run['status'].upper():^10}] {run['run_id']}{elapsed}{tokens}")
        print(f"             {run['task_description'][:120]}")
        print()

    if args.detail:
        run = db.get_run(args.detail)
        if run:
            tasks = db.get_tasks_for_run(args.detail)
            metrics = db.get_metrics_for_run(args.detail)
            messages = db.get_messages_for_run(args.detail)

            print(f"\nDetailed view: {args.detail}")
            print(f"Status: {run['status']}")
            print(f"Started: {run['started_at']}")
            print(f"Completed: {run.get('completed_at', 'N/A')}")
            print(f"\nTasks: {len(tasks)}")
            for t in tasks:
                print(f"  [{t['status']}] {t['title']} ({t['agent_id']})")

            print(f"\nAgent Metrics:")
            for m in metrics:
                print(f"  {m['agent_role']}: {m['total_tokens']} tokens ({m['prompt_tokens']} prompt + {m['completion_tokens']} completion)")

            print(f"\nMessages: {len(messages)}")
            for msg in messages[-10:]:
                print(f"  [{msg['sender']} -> {msg['receiver']}]: {msg['content'][:100]}")

    db.close()


def main():
    parser = argparse.ArgumentParser(
        prog="agent-swarm",
        description="Multi-agent coordination framework - specialized AI agents collaborating on complex tasks.",
    )
    parser.add_argument("--config", "-c", help="Path to config YAML file")
    parser.add_argument("--log-level", "-l", help="Log level (DEBUG, INFO, WARNING, ERROR)")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # run
    run_parser = subparsers.add_parser("run", help="Execute a task with the swarm")
    run_parser.add_argument("task", nargs="?", help="Task description")

    # define
    define_parser = subparsers.add_parser("define", help="Define and decompose a task")
    define_parser.add_argument("task", nargs="?", help="Task description")
    define_parser.add_argument("--file", "-f", help="Read task from file")
    define_parser.add_argument("--json", "-j", action="store_true", help="Output as JSON")

    # agents
    agents_parser = subparsers.add_parser("agents", help="List available agents")

    # tasks
    tasks_parser = subparsers.add_parser("tasks", help="Show tasks for a run")
    tasks_parser.add_argument("--run-id", "-r", help="Run ID to show tasks for")

    # history
    history_parser = subparsers.add_parser("history", help="Show past runs")
    history_parser.add_argument("--search", "-s", help="Search runs by keyword")
    history_parser.add_argument("--limit", type=int, default=10, help="Number of runs to show")
    history_parser.add_argument("--detail", "-d", help="Show detailed view of a run")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    commands = {
        "run": cmd_run,
        "define": cmd_define,
        "agents": cmd_agents,
        "tasks": cmd_tasks,
        "history": cmd_history,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
