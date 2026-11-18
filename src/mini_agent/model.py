"""The live model. Imported lazily so the offline demo and the tests never need an API key."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings


def build_live_model(settings: Settings) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    # No temperature/top_p/top_k: several current Claude models reject non-default values.
    # Bounded timeout and retries: a hung provider must not hang the agent.
    return ChatAnthropic(model=settings.require_model(), max_tokens=1024, timeout=30, max_retries=2)
