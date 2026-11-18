import json

import pytest
from pydantic import ValidationError

from mini_agent import build_tools, requires_approval


def by_name(tools):
    return {tool.name: tool for tool in tools}


def test_only_the_write_tool_requires_approval(store):
    tools = by_name(build_tools(store))
    assert {name for name, tool in tools.items() if requires_approval(tool)} == {
        "open_incident_ticket"
    }


def test_read_tools_return_fixture_data(store):
    tools = by_name(build_tools(store))
    offline = json.loads(
        tools["get_vehicle_events"].invoke({"vehicle_id": "VH-102", "minutes": 60})
    )
    assert offline["status"] == "offline" and len(offline["events"]) == 2
    summary = json.loads(tools["get_fleet_summary"].invoke({}))
    assert summary == {"vehicles": 4, "by_status": {"moving": 2, "offline": 1, "idle": 1}}


def test_events_respect_the_look_back_window(store):
    tool = by_name(build_tools(store))["get_vehicle_events"]
    recent = json.loads(tool.invoke({"vehicle_id": "VH-205", "minutes": 3}))["events"]
    assert [e["minutes_ago"] for e in recent] == [2]


def test_unknown_vehicle_is_data_not_a_crash(store):
    tool = by_name(build_tools(store))["get_vehicle_events"]
    assert json.loads(tool.invoke({"vehicle_id": "VH-999"}))["error"] == "vehicle_not_found"


@pytest.mark.parametrize(
    "args",
    [
        {"vehicle_id": "VH-1"},
        {"vehicle_id": "vh-102"},
        {"vehicle_id": "VH-102; DROP TABLE"},
        {"vehicle_id": "VH-102", "minutes": 0},
        {"vehicle_id": "VH-102", "minutes": 99999},
    ],
)
def test_the_schema_rejects_bad_arguments_before_the_tool_runs(store, args):
    with pytest.raises(ValidationError):
        by_name(build_tools(store))["get_vehicle_events"].invoke(args)


@pytest.mark.parametrize(
    "patch",
    [{"severity": "urgent"}, {"summary": "short"}, {"summary": "x" * 281}, {"vehicle_id": "car-1"}],
)
def test_ticket_arguments_are_validated(store, ticket_args, patch):
    with pytest.raises(ValidationError):
        by_name(build_tools(store))["open_incident_ticket"].invoke({**ticket_args, **patch})
    assert store.tickets == {}


def test_opening_the_same_ticket_twice_is_idempotent(store):
    first = store.open("VH-102", "high", "offline for 47 minutes")
    again = store.open("VH-102", "high", "offline for 47 minutes")
    assert first["id"] == again["id"]
    assert (first["duplicate"], again["duplicate"]) == (False, True)
    assert len(store.tickets) == 1


def test_a_different_ticket_gets_a_different_id(store):
    a = store.open("VH-102", "high", "offline for 47 minutes")
    b = store.open("VH-102", "low", "offline for 47 minutes")
    assert a["id"] != b["id"] and len(store.tickets) == 2
