"""Configuration module: YAML + env var configuration for the swarm."""

import os
import yaml
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "swarm": {
        "name": "agent-swarm",
        "max_parallel_agents": 4,
        "default_model": "gpt-4o-mini",
        "default_base_url": "https://api.openai.com/v1",
        "default_temperature": 0.7,
        "log_level": "INFO",
        "db_path": "swarm.db",
    },
    "agents": {
        "researcher": {
            "enabled": True,
            "model": None,  # uses default
            "system_prompt": None,  # uses built-in
            "tools": ["web_search", "read_document", "summarize"],
            "max_tokens": 4096,
            "constraints": [],
        },
        "coder": {
            "enabled": True,
            "model": None,
            "system_prompt": None,
            "tools": ["write_code", "run_code", "read_code"],
            "max_tokens": 4096,
            "workdir": "/tmp/agent-swarm-coder",
            "constraints": [],
        },
        "reviewer": {
            "enabled": True,
            "model": None,
            "system_prompt": None,
            "tools": ["read_code_for_review", "search_pattern"],
            "max_tokens": 4096,
            "constraints": [],
        },
        "tester": {
            "enabled": True,
            "model": None,
            "system_prompt": None,
            "tools": ["write_tests", "run_tests", "measure_coverage"],
            "max_tokens": 4096,
            "workdir": "/tmp/agent-swarm-tester",
            "constraints": [],
        },
        "analyst": {
            "enabled": True,
            "model": None,
            "system_prompt": None,
            "tools": ["collect_data", "compute_metrics"],
            "max_tokens": 4096,
            "constraints": [],
        },
    },
    "llm": {
        "provider": "openai",
        "base_url": None,
        "api_key": None,
        "model": None,
        "temperature": None,
        "timeout": 120,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base, returning a new dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class Config:
    """Swarm configuration loaded from YAML file and environment variables."""

    def __init__(self, config_path: str | None = None):
        self.data = DEFAULT_CONFIG.copy()
        if config_path and Path(config_path).exists():
            self.load_yaml(config_path)
        self._apply_env_vars()

    def load_yaml(self, path: str) -> None:
        """Load configuration from a YAML file."""
        try:
            with open(path, "r") as f:
                file_config = yaml.safe_load(f) or {}
            self.data = deep_merge(self.data, file_config)
            logger.info("Loaded config from %s", path)
        except Exception as exc:
            logger.warning("Failed to load config from %s: %s", path, exc)

    def _apply_env_vars(self) -> None:
        """Override config values with environment variables."""
        env_map = {
            "SWARM_API_KEY": ("llm", "api_key"),
            "SWARM_BASE_URL": ("llm", "base_url"),
            "SWARM_MODEL": ("llm", "model"),
            "SWARM_TEMPERATURE": ("llm", "temperature"),
            "SWARM_DB_PATH": ("swarm", "db_path"),
            "SWARM_LOG_LEVEL": ("swarm", "log_level"),
            "SWARM_MAX_PARALLEL": ("swarm", "max_parallel_agents"),
            "OPENAI_API_KEY": ("llm", "api_key"),
            "OPENAI_BASE_URL": ("llm", "base_url"),
        }
        for env_var, path in env_map.items():
            value = os.environ.get(env_var)
            if value is not None:
                section, key = path
                if section not in self.data:
                    self.data[section] = {}
                # Type coercion
                if key in ("temperature",):
                    try:
                        value = float(value)
                    except ValueError:
                        continue
                elif key in ("max_parallel_agents",):
                    try:
                        value = int(value)
                    except ValueError:
                        continue
                self.data[section][key] = value

    def get(self, *keys: str, default: Any = None) -> Any:
        """Get a nested config value by key path."""
        current = self.data
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def get_llm_config(self, agent_role: str | None = None) -> dict:
        """Get LLM configuration, optionally overridden for a specific agent."""
        llm = self.data.get("llm", {})
        config = {
            "base_url": llm.get("base_url") or self.data["swarm"]["default_base_url"],
            "api_key": llm.get("api_key", ""),
            "model": llm.get("model") or self.data["swarm"]["default_model"],
            "temperature": llm.get("temperature") or self.data["swarm"]["default_temperature"],
        }

        # Agent-specific overrides
        if agent_role:
            agent_cfg = self.data.get("agents", {}).get(agent_role, {})
            if agent_cfg.get("model"):
                config["model"] = agent_cfg["model"]
            if agent_cfg.get("workdir"):
                config["workdir"] = agent_cfg["workdir"]

        return config

    def get_agent_config(self, role: str) -> dict:
        """Get configuration for a specific agent role."""
        return self.data.get("agents", {}).get(role, {})

    def get_enabled_agents(self) -> list[str]:
        """Get list of enabled agent roles."""
        agents = self.data.get("agents", {})
        return [role for role, cfg in agents.items() if cfg.get("enabled", True)]

    def to_dict(self) -> dict:
        """Export config as dict (redacting sensitive values)."""
        export = self.data.copy()
        if "llm" in export and export["llm"].get("api_key"):
            key = export["llm"]["api_key"]
            export["llm"]["api_key"] = key[:8] + "..." if len(key) > 8 else "***"
        return export

    def save(self, path: str) -> None:
        """Save current config to a YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)


def load_config(config_path: str | None = None) -> Config:
    """Load configuration from file and environment."""
    # Try common paths
    if config_path is None:
        candidates = [
            "config.yaml",
            "config.yml",
            os.path.expanduser("~/.agent-swarm/config.yaml"),
        ]
        for candidate in candidates:
            if Path(candidate).exists():
                config_path = candidate
                break
    return Config(config_path)
