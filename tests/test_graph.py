import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from mini_agent import (
    AgentRunner,
    NoPendingApprovalError,
    PendingApprovalError,
    TicketStore,
    build_graph,
    build_tools,
)
from mini_agent.scripted_model import ScriptedChatModel, ScriptExhausted, say, tool_call, tool_calls


def kinds(runner, thread):
    return [type(m).__name__ for m in runner.history(thread)]


# ---- the happy path ------------------------------------------------------------------------
def test_read_only_flow_answers_without_asking_anyone(make_runner, store):
    runner = make_runner([tool_call("get_fleet_summary", {}), say("4 vehicles, 1 offline")])
    turn = runner.ask("t1", "fleet overview?")
    assert turn.reply == "4 vehicles, 1 offline" and turn.approval is None
    assert kinds(runner, "t1") == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert store.tickets == {}


# ---- the approval gate -----------------------------------------------------------------------
def test_a_write_call_pauses_BEFORE_any_side_effect(make_runner, store, ticket_args):
    runner = make_runner([tool_call("open_incident_ticket", ticket_args), say("done")])
    turn = runner.ask("t1", "open a ticket")
    assert turn.reply is None and turn.approval is not None
    assert [c["name"] for c in turn.approval.calls] == ["open_incident_ticket"]
    assert turn.approval.calls[0]["args"] == ticket_args
    assert store.tickets == {}  # the invariant: nothing has happened yet
    assert runner.pending_approval("t1") == turn.approval


def test_approving_runs_the_write_exactly_once(make_runner, store, ticket_args):
    runner = make_runner([tool_call("open_incident_ticket", ticket_args), say("ticket opened")])
    runner.ask("t1", "open a ticket")
    turn = runner.resume("t1", True)
    assert turn.reply == "ticket opened" and turn.approval is None
    assert len(store.tickets) == 1
    assert runner.pending_approval("t1") is None


def test_rejecting_never_runs_the_write_and_tells_the_model(make_runner, store, ticket_args):
    runner = make_runner([tool_call("open_incident_ticket", ticket_args), say("ok, no ticket")])
    runner.ask("t1", "open a ticket")
    turn = runner.resume("t1", False)
    assert turn.reply == "ok, no ticket"
    assert store.tickets == {}
    refusal = next(m for m in runner.history("t1") if isinstance(m, ToolMessage))
    assert refusal.status == "error" and "Rejected" in refusal.content


@pytest.mark.parametrize("decision", ["yes", "true", 1, {"approved": "yes"}, {"approved": 1}, {}])
def test_only_a_literal_true_approves_everything_else_fails_closed(
    make_graph, store, ticket_args, decision
):
    graph = make_graph([tool_call("open_incident_ticket", ticket_args), say("done")])
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [HumanMessage("x")], "steps": 0, "rejected": []}, config)
    graph.invoke(Command(resume=decision), config)
    assert store.tickets == {}


def test_a_rejection_still_runs_the_read_only_calls_of_the_same_message(
    make_runner, store, ticket_args
):
    runner = make_runner(
        [tool_calls(("get_fleet_summary", {}), ("open_incident_ticket", ticket_args)), say("ok")]
    )
    runner.ask("t1", "look and ticket")
    runner.resume("t1", False)
    results = [m for m in runner.history("t1") if isinstance(m, ToolMessage)]
    assert [m.status for m in results] == ["success", "error"]
    assert store.tickets == {}


def test_a_new_turn_is_refused_while_an_approval_is_pending(make_runner, ticket_args):
    runner = make_runner([tool_call("open_incident_ticket", ticket_args), say("done")])
    runner.ask("t1", "open a ticket")
    with pytest.raises(PendingApprovalError):
        runner.ask("t1", "something else")


def test_resume_without_a_pending_approval_is_an_error(make_runner):
    runner = make_runner([say("hi")])
    runner.ask("t1", "hello")
    with pytest.raises(NoPendingApprovalError):
        runner.resume("t1", True)


# ---- durability --------------------------------------------------------------------------------
def test_a_paused_run_survives_a_brand_new_process(tmp_path, ticket_args):
    db = str(tmp_path / "checkpoints.sqlite")
    script = [tool_call("open_incident_ticket", ticket_args), say("ticket opened")]

    def runner_on(saver, store):
        graph = build_graph(
            ScriptedChatModel(script=script), build_tools(store), checkpointer=saver, max_steps=6
        )
        return AgentRunner(graph, max_steps=6)

    before = TicketStore()
    with SqliteSaver.from_conn_string(db) as saver:
        assert runner_on(saver, before).ask("t1", "open a ticket").approval is not None

    # "New process": new store, new model, new graph, same file and same thread id.
    after = TicketStore()
    with SqliteSaver.from_conn_string(db) as saver:
        resumed = runner_on(saver, after)
        assert resumed.pending_approval("t1") is not None
        turn = resumed.resume("t1", True)

    assert turn.reply == "ticket opened"
    assert before.tickets == {} and len(after.tickets) == 1


def test_threads_do_not_share_state(make_runner):
    runner = make_runner([say("one"), say("two")])
    runner.ask("a", "hi from a")
    assert [type(m).__name__ for m in runner.history("b")] == []
    assert len(runner.history("a")) == 2


# ---- budget and bad model output ------------------------------------------------------------------
def test_the_step_budget_stops_a_runaway_loop_and_answers_every_tool_call(make_runner):
    calls = [tool_call("get_fleet_summary", {}, call_id=f"c{i}") for i in range(10)]
    runner = make_runner(calls, max_steps=3)
    turn = runner.ask("t1", "loop forever")
    assert "stopped after 3 steps" in turn.reply
    history = runner.history("t1")
    requested = {c["id"] for m in history if isinstance(m, AIMessage) for c in m.tool_calls}
    answered = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
    assert requested == answered  # no dangling tool_use that would break the next API call


def test_the_budget_is_per_turn_not_per_thread(make_runner):
    # entries: 3 tool-call turns, 1 filler for the budget notice (an AIMessage the graph writes), then the answer
    script = [tool_call("get_fleet_summary", {}, call_id=f"c{i}") for i in range(3)] + [
        say("filler"),
        say("fine now"),
    ]
    runner = make_runner(script, max_steps=3)
    runner.ask("t1", "loop")
    assert runner.ask("t1", "try again").reply == "fine now"


def test_a_hallucinated_tool_and_invalid_arguments_become_errors_not_crashes(make_runner):
    runner = make_runner(
        [
            tool_calls(("delete_everything", {}), ("get_vehicle_events", {"vehicle_id": "NOPE"})),
            say("sorry, that failed"),
        ]
    )
    turn = runner.ask("t1", "do something odd")
    assert turn.reply == "sorry, that failed"
    results = [m for m in runner.history("t1") if isinstance(m, ToolMessage)]
    assert [m.status for m in results] == ["error", "error"]
    assert "Unknown tool" in results[0].content
    assert "ValidationError" in results[1].content


def test_the_scripted_model_fails_loudly_instead_of_looping(make_runner):
    runner = make_runner([tool_call("get_fleet_summary", {})])
    with pytest.raises(ScriptExhausted):
        runner.ask("t1", "needs a second model turn")


def test_a_graph_without_a_checkpointer_is_refused(store):
    with pytest.raises(ValueError, match="checkpointer"):
        build_graph(
            ScriptedChatModel(script=[say("x")]), build_tools(store), checkpointer=None, max_steps=3
        )
