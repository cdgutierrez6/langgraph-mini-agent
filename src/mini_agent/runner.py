"""A small facade over the compiled graph: one call per user turn, one per human decision."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.types import Command


class PendingApprovalError(RuntimeError):
    """A new turn was requested while the thread is still waiting for a human decision."""


class NoPendingApprovalError(RuntimeError):
    """resume() was called on a thread that is not waiting for approval."""


@dataclass(frozen=True)
class ApprovalRequest:
    calls: tuple[dict[str, Any], ...]  # each: {"id", "name", "args"}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ApprovalRequest:
        return cls(calls=tuple(payload["calls"]))


@dataclass(frozen=True)
class Turn:
    thread_id: str
    reply: str | None  # None while the turn is paused for approval
    approval: ApprovalRequest | None


def _text(content: Any) -> str:
    """Claude returns either a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


class AgentRunner:
    def __init__(
        self, graph: Any, *, max_steps: int, callbacks: Sequence[BaseCallbackHandler] = ()
    ) -> None:
        self._graph = graph
        self._max_steps = max_steps
        self._callbacks = list(callbacks)

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "callbacks": self._callbacks,
            # Each loop is at most agent + approval + tools; leave room for the final answer.
            "recursion_limit": self._max_steps * 3 + 6,
        }

    def pending_approval(self, thread_id: str) -> ApprovalRequest | None:
        snapshot = self._graph.get_state(self._config(thread_id))
        for task in snapshot.tasks:
            for pending in task.interrupts:
                return ApprovalRequest.from_payload(pending.value)
        return None

    def history(self, thread_id: str) -> list[AnyMessage]:
        return list(self._graph.get_state(self._config(thread_id)).values.get("messages", []))

    def ask(self, thread_id: str, text: str) -> Turn:
        if self.pending_approval(thread_id) is not None:
            raise PendingApprovalError(
                f"thread {thread_id!r} is waiting for an approval decision; resume() it first"
            )
        # `steps` is passed on every turn so the budget is per user turn, not per thread.
        result = self._graph.invoke(
            {"messages": [HumanMessage(text)], "steps": 0, "rejected": []}, self._config(thread_id)
        )
        return self._turn(thread_id, result)

    def resume(self, thread_id: str, approved: bool) -> Turn:
        if self.pending_approval(thread_id) is None:
            raise NoPendingApprovalError(f"thread {thread_id!r} is not waiting for approval")
        result = self._graph.invoke(Command(resume={"approved": approved}), self._config(thread_id))
        return self._turn(thread_id, result)

    @staticmethod
    def _turn(thread_id: str, result: dict[str, Any]) -> Turn:
        interrupts = result.get("__interrupt__")
        if interrupts:
            return Turn(thread_id, None, ApprovalRequest.from_payload(interrupts[0].value))
        return Turn(thread_id, _text(result["messages"][-1].content), None)
