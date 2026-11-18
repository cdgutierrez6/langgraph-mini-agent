"""The agent graph: an LLM <-> tools loop with a human approval gate and a step budget.

    START -> agent --(no tool calls)--------------------------> END
                |--(read-only calls)--> tools -------------------> agent
                |--(a write call)-----> approval -> tools -------> agent
                |--(budget spent)-----> budget -----------------> END

Why this shape:
- `approval` is its own node and does nothing but ask. LangGraph re-runs a node from its first line
  when it resumes after an interrupt, so any side effect placed before `interrupt()` would be
  repeated. Keeping the question isolated makes the resume safe by construction.
- `tools` is the only node with side effects, and it runs after the decision is in the state.
- The step budget is checked in the router, so a runaway loop stops without a model call.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .tools import requires_approval

SYSTEM_PROMPT = (
    "You are a fleet-telemetry incident triage assistant. Answer in the language the user writes in.\n"
    "- Use the tools to look at real data; never invent vehicle data.\n"
    "- Open an incident ticket only with evidence (e.g. offline for more than 30 minutes, repeated "
    "overspeed above 110 km/h) and say why.\n"
    "- Write actions need human approval: call the tool directly; the system asks the human. "
    "Do not ask for permission in plain text.\n"
    "- If a tool call is rejected or fails, explain it briefly and do not retry the same call."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # model calls in the current user turn (reset by the runner on every turn)
    rejected: list[str]  # tool_call ids the human refused in the current round


def build_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver,
    max_steps: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> Any:
    if checkpointer is None:
        raise ValueError(
            "a checkpointer is required: the approval gate pauses the run and resumes it"
        )
    tool_map = {tool.name: tool for tool in tools}
    model_with_tools = model.bind_tools(list(tools))

    def needs_approval(call: dict[str, Any]) -> bool:
        tool = tool_map.get(call["name"])
        return tool is not None and requires_approval(tool)

    def agent(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        reply = model_with_tools.invoke([SystemMessage(system_prompt), *state["messages"]], config)
        return {"messages": [reply], "steps": state.get("steps", 0) + 1, "rejected": []}

    def route(state: AgentState) -> str:
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if not calls:
            return END
        if state["steps"] >= max_steps:
            return "budget"
        return "approval" if any(needs_approval(call) for call in calls) else "tools"

    def approval(state: AgentState) -> dict[str, Any]:
        pending = [c for c in state["messages"][-1].tool_calls if needs_approval(c)]
        decision = interrupt(
            {
                "kind": "approval_required",
                "calls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in pending],
            }
        )
        # Fail closed: only a literal `True` approves. bool("no") is True, so anything that is not
        # exactly {"approved": True} (a typo, a string, None) counts as a rejection.
        approved = isinstance(decision, dict) and decision.get("approved") is True
        return {"rejected": [] if approved else [c["id"] for c in pending]}

    def run_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        results: list[ToolMessage] = []
        for call in state["messages"][-1].tool_calls:
            if call["id"] in state.get("rejected", []):
                content, status = "Rejected by the human operator. Not executed.", "error"
            elif call["name"] not in tool_map:
                content, status = f"Unknown tool: {call['name']}.", "error"
            else:
                try:
                    content, status = (
                        str(tool_map[call["name"]].invoke(call["args"], config)),
                        "success",
                    )
                except Exception as exc:  # noqa: BLE001 - tool failures go back to the model, not up
                    content, status = f"Tool error ({type(exc).__name__}): {exc}", "error"
            results.append(
                ToolMessage(
                    content=content, tool_call_id=call["id"], name=call["name"], status=status
                )
            )
        return {"messages": results}

    def budget(state: AgentState) -> dict[str, Any]:
        # Every tool call the model emitted needs an answer, otherwise the next turn on this thread
        # sends a dangling tool_use to the API and it is rejected.
        skipped = [
            ToolMessage(
                content="Not executed: step budget exceeded.",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
            for call in state["messages"][-1].tool_calls
        ]
        stop = AIMessage(
            content=f"I stopped after {max_steps} steps without finishing. "
            "Please narrow the request or try again."
        )
        return {"messages": [*skipped, stop]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("approval", approval)
    graph.add_node("tools", run_tools)
    graph.add_node("budget", budget)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["approval", "tools", "budget", END])
    graph.add_edge("approval", "tools")
    graph.add_edge("tools", "agent")
    graph.add_edge("budget", END)
    return graph.compile(checkpointer=checkpointer)
