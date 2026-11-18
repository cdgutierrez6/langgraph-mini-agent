"""Offline demo scenarios: a prompt plus the scripted model replies that answer it."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .scripted_model import ScriptItem, say, tool_call


@dataclass(frozen=True)
class Scenario:
    prompt: str
    script: list[ScriptItem]


def _ticket_outcome(messages: list[BaseMessage]) -> AIMessage:
    """The last turn depends on what the human decided, so it reads the last tool result."""
    last_tool = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
    if last_tool.status == "error":
        return say(
            "Understood, I did not open a ticket. VH-102 has been offline for 47 minutes "
            "(ignition off, GPS lost)."
        )
    return say(
        "I opened a high-severity ticket for VH-102: it has been offline for 47 minutes after "
        "ignition off and GPS loss."
    )


SCENARIOS: dict[str, Scenario] = {
    "read": Scenario(
        prompt="How is vehicle VH-101 doing?",
        script=[
            tool_call("get_vehicle_events", {"vehicle_id": "VH-101", "minutes": 30}),
            say("VH-101 is moving normally: last position 1 minute ago at 58 km/h."),
        ],
    ),
    "ticket": Scenario(
        prompt="VH-102 stopped reporting. Investigate it and open a ticket if it is critical.",
        script=[
            tool_call("get_vehicle_events", {"vehicle_id": "VH-102", "minutes": 60}),
            tool_call(
                "open_incident_ticket",
                {
                    "vehicle_id": "VH-102",
                    "severity": "high",
                    "summary": "VH-102 offline for 47 min after ignition off and GPS loss.",
                },
                call_id="c2",
            ),
            _ticket_outcome,
        ],
    ),
}
