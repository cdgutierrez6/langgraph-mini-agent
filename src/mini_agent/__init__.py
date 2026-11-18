"""Mini LangGraph agent: human-approved side effects, durable checkpoints and OpenTelemetry traces."""

from .config import ConfigError, Settings, load_settings
from .graph import SYSTEM_PROMPT, AgentState, build_graph
from .runner import (
    AgentRunner,
    ApprovalRequest,
    NoPendingApprovalError,
    PendingApprovalError,
    Turn,
)
from .tools import TicketStore, build_tools, requires_approval
from .tracing import Tracing, create_tracing, render_trace_tree

__version__ = "0.1.0"

__all__ = [
    "SYSTEM_PROMPT",
    "AgentRunner",
    "AgentState",
    "ApprovalRequest",
    "ConfigError",
    "NoPendingApprovalError",
    "PendingApprovalError",
    "Settings",
    "TicketStore",
    "Tracing",
    "Turn",
    "build_graph",
    "build_tools",
    "create_tracing",
    "load_settings",
    "render_trace_tree",
    "requires_approval",
]
