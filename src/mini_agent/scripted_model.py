"""A deterministic chat model for the offline demo and for tests.

It is a replay, not a model: it says nothing about how Claude would behave. What it gives is a way to
drive the graph through exact tool-call sequences, so routing, the approval gate, checkpoints and
traces can be tested without network, cost or flakiness.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ScriptItem = AIMessage | Callable[[list[BaseMessage]], AIMessage]


class ScriptExhausted(RuntimeError):
    """The agent asked the model for more turns than the script holds (fail loudly, never loop)."""


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


def tool_calls(
    *calls: tuple[str, dict[str, Any]], usage: dict[str, int] | None = None
) -> AIMessage:
    """One AI message that requests several tool calls (ids c1, c2, ...)."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"c{i}", "type": "tool_call"}
            for i, (name, args) in enumerate(calls, start=1)
        ],
        usage_metadata=usage,
    )


def tool_call(
    name: str, args: dict[str, Any], call_id: str = "c1", usage: dict[str, int] | None = None
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
        usage_metadata=usage,
    )


class ScriptedChatModel(BaseChatModel):
    """Replies with `script[n]`, where n is the number of AI messages already in the conversation.

    Being stateless matters: a fresh instance in a new process continues a checkpointed thread
    exactly where it stopped. Note that n also counts AI messages the graph wrote itself (the
    step-budget notice), so a script that crosses a budget stop needs a filler entry for it.
    """

    script: list[Any]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        # What LangChain reports to callbacks (and so to traces) as the provider and model name.
        return {"ls_provider": "scripted", "ls_model_name": "scripted", "ls_model_type": "chat"}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        turn = sum(isinstance(m, AIMessage) for m in messages)
        if turn >= len(self.script):
            raise ScriptExhausted(
                f"script has {len(self.script)} entries, turn {turn} was requested"
            )
        item = self.script[turn]
        message = item(messages) if callable(item) else item
        # A copy without an id: the same AIMessage object must not be written twice under one id,
        # because the messages reducer would treat the second write as an update of the first.
        return ChatResult(
            generations=[ChatGeneration(message=message.model_copy(deep=True, update={"id": None}))]
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self
