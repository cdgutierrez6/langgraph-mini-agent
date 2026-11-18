import json
import sys

import pytest
from opentelemetry.trace import StatusCode

from mini_agent import ConfigError, create_tracing, render_trace_tree
from mini_agent.scripted_model import say, tool_call
from mini_agent.tracing import APPROVAL_EVENT, otlp_exporter_from_env

USAGE = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
SENTINEL = "SENTINEL-do-not-leak-4242"


@pytest.fixture
def tracing():
    t = create_tracing()
    yield t
    t.shutdown()


def spans_named(tracing, prefix):
    return [s for s in tracing.spans() if s.name.startswith(prefix)]


def run_read_only(make_runner, tracing, prompt="fleet overview?"):
    runner = make_runner(
        [tool_call("get_fleet_summary", {}, usage=USAGE), say("done")], callbacks=[tracing.handler]
    )
    runner.ask("t1", prompt)
    return runner


def test_one_trace_per_invocation_with_nodes_model_and_tool_spans(make_runner, tracing):
    run_read_only(make_runner, tracing)
    (root,) = spans_named(tracing, "agent.run")
    assert root.parent is None and root.attributes["agent.thread_id"] == "t1"
    assert {s.name for s in tracing.spans()} == {
        "agent.run",
        "node agent",
        "node tools",
        "chat scripted",
        "execute_tool get_fleet_summary",
    }
    assert len(spans_named(tracing, "node agent")) == 2  # the model is called twice
    assert len({s.context.trace_id for s in tracing.spans()}) == 1  # one trace, not one per span


def test_spans_form_the_expected_tree(make_runner, tracing):
    run_read_only(make_runner, tracing)
    by_id = {s.context.span_id: s for s in tracing.spans()}
    parent_name = {s.name: by_id[s.parent.span_id].name for s in tracing.spans() if s.parent}
    assert parent_name["node agent"] == "agent.run"
    assert parent_name["node tools"] == "agent.run"
    assert parent_name["chat scripted"] == "node agent"
    assert parent_name["execute_tool get_fleet_summary"] == "node tools"


def test_model_spans_carry_token_usage_and_the_gen_ai_attributes(make_runner, tracing):
    run_read_only(make_runner, tracing)
    first = spans_named(tracing, "chat scripted")[0]
    assert first.attributes["gen_ai.operation.name"] == "chat"
    assert first.attributes["gen_ai.usage.input_tokens"] == 120
    assert first.attributes["gen_ai.usage.output_tokens"] == 30
    assert first.attributes["agent.tool_calls_requested"] == 1


def test_tool_spans_name_the_tool(make_runner, tracing):
    run_read_only(make_runner, tracing)
    (tool,) = spans_named(tracing, "execute_tool")
    assert tool.attributes["gen_ai.tool.name"] == "get_fleet_summary"
    assert tool.attributes["agent.tool.output_chars"] > 0


def test_content_is_NOT_copied_into_spans_by_default(make_runner, tracing):
    run_read_only(make_runner, tracing, prompt=f"overview please {SENTINEL}")
    assert SENTINEL not in json.dumps([dict(s.attributes) for s in tracing.spans()], default=str)


def test_content_is_copied_only_when_explicitly_enabled(make_runner):
    t = create_tracing(capture_content=True)
    run_read_only(make_runner, t, prompt=f"overview please {SENTINEL}")
    assert SENTINEL in json.dumps([dict(s.attributes) for s in t.spans()], default=str)
    t.shutdown()


def test_no_span_is_left_open_after_a_normal_run(make_runner, tracing):
    run_read_only(make_runner, tracing)
    assert tracing.handler.open_span_count == 0


def test_a_pause_for_approval_is_an_event_not_an_error(make_runner, tracing, ticket_args):
    runner = make_runner(
        [tool_call("open_incident_ticket", ticket_args), say("done")], callbacks=[tracing.handler]
    )
    runner.ask("t1", "open a ticket")
    (approval,) = spans_named(tracing, "node approval")
    assert APPROVAL_EVENT in [e.name for e in approval.events]
    assert approval.status.status_code != StatusCode.ERROR
    assert tracing.handler.open_span_count == 0  # nothing leaks while the run waits for a human


def test_resuming_starts_a_new_trace_tied_to_the_same_thread(make_runner, tracing, ticket_args):
    runner = make_runner(
        [tool_call("open_incident_ticket", ticket_args), say("done")], callbacks=[tracing.handler]
    )
    runner.ask("t1", "open a ticket")
    runner.resume("t1", True)
    roots = spans_named(tracing, "agent.run")
    assert len(roots) == 2  # one invocation before the pause, one after
    assert {r.attributes["agent.thread_id"] for r in roots} == {"t1"}


def test_a_failing_tool_marks_its_span_as_error(make_runner, tracing):
    runner = make_runner(
        [tool_call("get_vehicle_events", {"vehicle_id": "NOPE"}), say("sorry")],
        callbacks=[tracing.handler],
    )
    runner.ask("t1", "bad id")
    (tool,) = spans_named(tracing, "execute_tool")
    assert tool.status.status_code == StatusCode.ERROR
    assert tracing.handler.open_span_count == 0


def test_the_tree_renderer_shows_nesting_and_marks(make_runner, tracing, ticket_args):
    runner = make_runner(
        [tool_call("open_incident_ticket", ticket_args), say("done")], callbacks=[tracing.handler]
    )
    runner.ask("t1", "open a ticket")
    tree = render_trace_tree(tracing.spans())
    lines = tree.splitlines()
    assert lines[0].startswith("agent.run")
    assert any(line.startswith("  node agent") for line in lines)
    assert any(line.startswith("    chat scripted") for line in lines)
    assert f"<{APPROVAL_EVENT}>" in tree


def test_a_broken_handler_cannot_take_the_agent_down(make_runner, tracing, monkeypatch):
    monkeypatch.setattr(type(tracing.handler), "on_chain_start", lambda *a, **k: 1 / 0)
    runner = make_runner([say("still works")], callbacks=[tracing.handler])
    assert runner.ask("t1", "hi").reply == "still works"


def test_no_otlp_exporter_without_an_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert otlp_exporter_from_env() is None


def test_an_endpoint_without_the_otlp_extra_explains_how_to_install_it(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.otlp.proto.http.trace_exporter", None)
    with pytest.raises(ConfigError, match="langgraph-mini-agent\\[otlp\\]"):
        otlp_exporter_from_env()
