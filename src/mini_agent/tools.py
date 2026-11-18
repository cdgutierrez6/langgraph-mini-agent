"""Fleet-telemetry tools.

The data is simulated and deterministic on purpose: this project is about the agent architecture
(graph, approval gate, durability, tracing), not about telemetry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

VEHICLE_ID_PATTERN = r"^VH-\d{3}$"
REQUIRES_APPROVAL = "requires_approval"  # tool metadata key; the graph's router reads it

FLEET: dict[str, dict[str, Any]] = {
    "VH-101": {
        "status": "moving",
        "last_seen_min": 1,
        "events": [
            {"minutes_ago": 3, "type": "position", "speed_kmh": 62},
            {"minutes_ago": 1, "type": "position", "speed_kmh": 58},
        ],
    },
    "VH-102": {
        "status": "offline",
        "last_seen_min": 47,
        "events": [
            {"minutes_ago": 47, "type": "ignition_off", "speed_kmh": 0},
            {"minutes_ago": 47, "type": "gps_lost", "speed_kmh": 0},
        ],
    },
    "VH-205": {
        "status": "moving",
        "last_seen_min": 0,
        "events": [
            {"minutes_ago": 5, "type": "overspeed", "speed_kmh": 118},
            {"minutes_ago": 2, "type": "overspeed", "speed_kmh": 124},
        ],
    },
    "VH-310": {
        "status": "idle",
        "last_seen_min": 12,
        "events": [{"minutes_ago": 12, "type": "ignition_off", "speed_kmh": 0}],
    },
}


class VehicleEventsArgs(BaseModel):
    vehicle_id: str = Field(pattern=VEHICLE_ID_PATTERN, description="Vehicle id, e.g. VH-102")
    minutes: int = Field(default=60, ge=1, le=1440, description="Look-back window in minutes")


class NoArgs(BaseModel):
    """The tool takes no arguments."""


class TicketArgs(BaseModel):
    vehicle_id: str = Field(pattern=VEHICLE_ID_PATTERN, description="Vehicle id, e.g. VH-102")
    severity: Literal["low", "medium", "high"]
    summary: str = Field(
        min_length=10, max_length=280, description="What happened and the evidence"
    )


@dataclass
class TicketStore:
    """In-memory tickets. Injected into build_tools so every run or test owns its own store."""

    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)

    def open(self, vehicle_id: str, severity: str, summary: str) -> dict[str, Any]:
        # The id is a hash of the content, so repeating the same call returns the existing ticket
        # instead of creating a second one. Delivery here is at-least-once (a node can re-run after a
        # crash or a resume), exactly like a Kafka consumer, so the side effect has to be idempotent.
        digest = hashlib.sha256(f"{vehicle_id}|{severity}|{summary}".encode()).hexdigest()[:8]
        ticket_id = f"TCK-{digest.upper()}"
        if ticket_id in self.tickets:
            return {**self.tickets[ticket_id], "duplicate": True}
        ticket = {
            "id": ticket_id,
            "vehicle_id": vehicle_id,
            "severity": severity,
            "summary": summary,
            "status": "open",
        }
        self.tickets[ticket_id] = ticket
        return {**ticket, "duplicate": False}


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def build_tools(store: TicketStore) -> list[BaseTool]:
    def get_vehicle_events(vehicle_id: str, minutes: int = 60) -> str:
        vehicle = FLEET.get(vehicle_id)
        if vehicle is None:
            return _dump({"error": "vehicle_not_found", "vehicle_id": vehicle_id})
        events = [e for e in vehicle["events"] if e["minutes_ago"] <= minutes]
        return _dump(
            {
                "vehicle_id": vehicle_id,
                "status": vehicle["status"],
                "last_seen_min_ago": vehicle["last_seen_min"],
                "events": events,
            }
        )

    def get_fleet_summary() -> str:
        by_status: dict[str, int] = {}
        for vehicle in FLEET.values():
            by_status[vehicle["status"]] = by_status.get(vehicle["status"], 0) + 1
        return _dump({"vehicles": len(FLEET), "by_status": by_status})

    def open_incident_ticket(vehicle_id: str, severity: str, summary: str) -> str:
        return _dump(store.open(vehicle_id, severity, summary))

    return [
        StructuredTool.from_function(
            get_vehicle_events,
            name="get_vehicle_events",
            description="Read-only. Recent telemetry events and status of one vehicle.",
            args_schema=VehicleEventsArgs,
        ),
        StructuredTool.from_function(
            get_fleet_summary,
            name="get_fleet_summary",
            description="Read-only. Vehicle counts by status for the whole fleet.",
            args_schema=NoArgs,
        ),
        StructuredTool.from_function(
            open_incident_ticket,
            name="open_incident_ticket",
            description=(
                "WRITE action: opens an incident ticket. A human must approve it before it runs; "
                "call it directly, the system asks for the approval."
            ),
            args_schema=TicketArgs,
            metadata={REQUIRES_APPROVAL: True},
        ),
    ]


def requires_approval(tool: BaseTool) -> bool:
    return bool((tool.metadata or {}).get(REQUIRES_APPROVAL))
