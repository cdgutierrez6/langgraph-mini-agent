"""Settings. Everything that changes between environments comes from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MAX_STEPS = 6
DEFAULT_DB_PATH = ".mini_agent/checkpoints.sqlite"
_TRUE = {"1", "true", "yes", "on"}


class ConfigError(RuntimeError):
    """A setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    model: str | None  # ANTHROPIC_MODEL; only required for live runs
    max_steps: int  # cap on agent<->tools round trips per user turn
    db_path: str  # SQLite file holding the checkpoints (durable, cross-process)
    trace_content: bool  # copy prompts / tool arguments into spans? Off by default (privacy)

    def require_model(self) -> str:
        """The model id is never hardcoded: ids are retired and replaced, the env var is the contract."""
        if not self.model:
            raise ConfigError(
                "ANTHROPIC_MODEL is not set. Export a Claude model id, or use --demo "
                "to run the offline scripted model."
            )
        return self.model


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    raw_steps = env.get("MINI_AGENT_MAX_STEPS", str(DEFAULT_MAX_STEPS))
    try:
        max_steps = int(raw_steps)
    except ValueError as exc:
        raise ConfigError(f"MINI_AGENT_MAX_STEPS must be an integer, got {raw_steps!r}") from exc
    if max_steps < 1:
        raise ConfigError("MINI_AGENT_MAX_STEPS must be >= 1")
    return Settings(
        model=env.get("ANTHROPIC_MODEL") or None,
        max_steps=max_steps,
        db_path=env.get("MINI_AGENT_DB", DEFAULT_DB_PATH),
        trace_content=env.get("MINI_AGENT_TRACE_CONTENT", "").strip().lower() in _TRUE,
    )
