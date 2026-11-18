import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mini_agent import AgentRunner, TicketStore, build_graph, build_tools
from mini_agent.scripted_model import ScriptedChatModel


@pytest.fixture
def store() -> TicketStore:
    return TicketStore()


@pytest.fixture
def ticket_args() -> dict:
    return {
        "vehicle_id": "VH-102",
        "severity": "high",
        "summary": "VH-102 offline for 47 min after ignition off and GPS loss.",
    }


@pytest.fixture
def make_graph(store):
    def _make(script, *, max_steps=6, checkpointer=None):
        return build_graph(
            ScriptedChatModel(script=script),
            build_tools(store),
            checkpointer=checkpointer or InMemorySaver(),
            max_steps=max_steps,
        )

    return _make


@pytest.fixture
def make_runner(make_graph):
    def _make(script, *, max_steps=6, callbacks=(), checkpointer=None):
        graph = make_graph(script, max_steps=max_steps, checkpointer=checkpointer)
        return AgentRunner(graph, max_steps=max_steps, callbacks=callbacks)

    return _make
