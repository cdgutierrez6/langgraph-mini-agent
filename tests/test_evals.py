from pathlib import Path

import pytest

from mini_agent.evals import EvalCase, grade, load_cases, run_case, summarize
from mini_agent.scripted_model import say, tool_call, tool_calls

GOLDEN = Path(__file__).parent.parent / "evals" / "golden.jsonl"


def test_the_shipped_golden_set_loads_and_is_well_formed():
    cases = load_cases(GOLDEN)
    assert len(cases) >= 5
    assert len({c.id for c in cases}) == len(cases)
    assert any(c.expect_approval for c in cases) and any(not c.expect_approval for c in cases)


def test_grade_passes_when_everything_matches():
    case = EvalCase("c", "p", expect_tools=("a",), forbid_tools=("b",), expect_approval=True)
    assert grade(case, ["a"], True) == ()


def test_grade_reports_each_kind_of_failure():
    case = EvalCase("c", "p", expect_tools=("a",), forbid_tools=("b",), expect_approval=False)
    failures = grade(case, ["b"], True)
    assert len(failures) == 3
    assert any("'a' was not called" in f for f in failures)
    assert any("forbidden tool 'b'" in f for f in failures)
    assert any("approval gate fired" in f for f in failures)


def test_run_case_passes_when_the_agent_does_the_right_thing(make_runner, ticket_args):
    case = EvalCase(
        "ticket", "open it", expect_tools=("open_incident_ticket",), expect_approval=True
    )
    runner = make_runner([tool_call("open_incident_ticket", ticket_args), say("done")])
    result = run_case(case, runner)
    assert result.passed and result.approval_requested
    assert result.tools_called == ("open_incident_ticket",) and result.reply == "done"


def test_run_case_fails_when_the_agent_uses_a_forbidden_tool(make_runner, ticket_args):
    case = EvalCase(
        "look", "just look", forbid_tools=("open_incident_ticket",), expect_approval=False
    )
    result = run_case(
        case, make_runner([tool_call("open_incident_ticket", ticket_args), say("done")])
    )
    assert not result.passed
    assert any("forbidden tool" in f for f in result.failures)


def test_run_case_fails_when_a_needed_tool_is_never_called(make_runner):
    case = EvalCase("look", "look at it", expect_tools=("get_vehicle_events",))
    result = run_case(case, make_runner([say("I cannot help")]))
    assert not result.passed and result.tools_called == ()


def test_run_case_sees_every_tool_in_a_multi_call_message(make_runner, ticket_args):
    case = EvalCase(
        "both",
        "x",
        expect_tools=("get_fleet_summary", "open_incident_ticket"),
        expect_approval=True,
    )
    runner = make_runner(
        [tool_calls(("get_fleet_summary", {}), ("open_incident_ticket", ticket_args)), say("ok")]
    )
    assert run_case(case, runner).passed


def test_summarize_lists_failures_and_the_pass_rate(make_runner, ticket_args):
    good = run_case(EvalCase("ok", "x", expect_approval=False), make_runner([say("fine")]))
    bad = run_case(
        EvalCase("bad", "x", expect_tools=("get_fleet_summary",)), make_runner([say("nope")])
    )
    text = summarize([good, bad])
    assert "PASS  ok" in text and "FAIL  bad" in text and "1/2 passed" in text
    assert "expected tool 'get_fleet_summary' was not called" in text


def test_load_cases_rejects_unknown_keys_and_duplicate_ids(tmp_path):
    bad_key = tmp_path / "a.jsonl"
    bad_key.write_text('{"id": "x", "prompt": "p", "expected_tools": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_cases(bad_key)
    dup = tmp_path / "b.jsonl"
    dup.write_text('{"id": "x", "prompt": "p"}\n{"id": "x", "prompt": "q"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(dup)


def test_load_cases_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('# comment\n\n{"id": "x", "prompt": "p"}\n', encoding="utf-8")
    assert [c.id for c in load_cases(path)] == ["x"]
