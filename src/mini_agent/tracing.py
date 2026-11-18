"""OpenTelemetry traces for the agent.

One trace per graph invocation (`agent.run`), with a span per graph node, per model call and per tool
call. The handler plugs into LangChain's callback system, so it sees everything LangGraph runs without
touching the graph code. Span attributes follow the (experimental) OpenTelemetry GenAI conventions.

Privacy: prompts, tool arguments and outputs are NOT copied into spans unless `capture_content` is on.
Traces usually go to a shared backend, and a conversation is the most sensitive thing in them.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from .config import ConfigError

APPROVAL_EVENT = "human_approval_requested"


def _clean(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """OpenTelemetry rejects None values."""
    return {k: v for k, v in attributes.items() if v is not None}


class OtelCallbackHandler(BaseCallbackHandler):
    # A failure inside observability must never take the agent down.
    raise_error = False

    def __init__(self, tracer: Tracer, *, capture_content: bool = False) -> None:
        self._tracer = tracer
        self._capture = capture_content
        self._spans: dict[UUID, Span] = {}
        # Every run (spanned or not) -> its parent run. LangGraph wraps nodes in internal runs that
        # get no span of their own; this lets a child find its nearest ancestor that has one.
        self._parents: dict[UUID, UUID | None] = {}

    @property
    def open_span_count(self) -> int:
        """Spans started and not yet ended. Must be 0 after any run, even a failed or paused one."""
        return len(self._spans)

    # ---- plumbing -------------------------------------------------------------------------
    def _register(self, run_id: UUID, parent_run_id: UUID | None) -> None:
        self._parents[run_id] = parent_run_id

    def _nearest_span(self, run_id: UUID | None) -> Span | None:
        while run_id is not None:
            if run_id in self._spans:
                return self._spans[run_id]
            run_id = self._parents.get(run_id)
        return None

    def _start(
        self, run_id: UUID, parent_run_id: UUID | None, name: str, attrs: Mapping[str, Any]
    ) -> None:
        parent = self._nearest_span(parent_run_id)
        context = trace.set_span_in_context(parent) if parent is not None else None
        self._spans[run_id] = self._tracer.start_span(
            name, context=context, attributes=_clean(attrs)
        )

    def _end(
        self,
        run_id: UUID,
        attrs: Mapping[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self._parents.pop(run_id, None)
        span = self._spans.pop(run_id, None)
        if span is None:
            return
        for key, value in _clean(attrs or {}).items():
            span.set_attribute(key, value)
        if isinstance(error, GraphInterrupt):
            # Pausing for a human is the design working, not a failure.
            span.add_event(APPROVAL_EVENT)
        elif error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)[:200]))
        span.end()

    # ---- graph (chains) -------------------------------------------------------------------
    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        self._register(run_id, parent_run_id)
        md = metadata or {}
        name = kwargs.get("name")
        if parent_run_id is None:
            self._start(run_id, None, "agent.run", {"agent.thread_id": md.get("thread_id")})
        elif name and name == md.get("langgraph_node"):
            # Only real nodes: LangGraph also runs internal helpers (routers, channel writes) that
            # inherit the node's metadata but carry their own name.
            self._start(
                run_id,
                parent_run_id,
                f"node {name}",
                {"langgraph.node": name, "langgraph.step": md.get("langgraph_step")},
            )

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # ---- model ----------------------------------------------------------------------------
    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        self._register(run_id, parent_run_id)
        md = metadata or {}
        model = md.get("ls_model_name") or md.get("ls_provider") or "model"
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": md.get("ls_provider"),
            "gen_ai.request.model": md.get("ls_model_name"),
            "gen_ai.request.message_count": sum(len(batch) for batch in messages),
        }
        if self._capture:
            attrs["gen_ai.input.messages"] = json.dumps(
                [{"role": m.type, "content": m.content} for batch in messages for m in batch],
                ensure_ascii=False,
                default=str,
            )
        self._start(run_id, parent_run_id, f"chat {model}", attrs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        attrs: dict[str, Any] = {
            "gen_ai.usage.input_tokens": usage.get("input_tokens"),
            "gen_ai.usage.output_tokens": usage.get("output_tokens"),
            "agent.tool_calls_requested": len(getattr(message, "tool_calls", None) or []),
        }
        if self._capture and message is not None:
            attrs["gen_ai.output.messages"] = json.dumps(
                [{"role": message.type, "content": message.content}],
                ensure_ascii=False,
                default=str,
            )
        self._end(run_id, attrs)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    # ---- tools ----------------------------------------------------------------------------
    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs
    ):
        self._register(run_id, parent_run_id)
        name = (serialized or {}).get("name", "unknown")
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "agent.tool.arg_count": len(inputs or {}),
        }
        if self._capture:
            attrs["gen_ai.tool.call.arguments"] = json.dumps(
                inputs, ensure_ascii=False, default=str
            )
        self._start(run_id, parent_run_id, f"execute_tool {name}", attrs)

    def on_tool_end(self, output, *, run_id, **kwargs):
        content = getattr(output, "content", output)
        attrs: dict[str, Any] = {"agent.tool.output_chars": len(str(content))}
        if self._capture:
            attrs["gen_ai.tool.call.result"] = str(content)
        self._end(run_id, attrs)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)


@dataclass
class Tracing:
    handler: OtelCallbackHandler
    provider: TracerProvider
    memory: InMemorySpanExporter | None  # set when no external exporter was given

    def spans(self) -> tuple[ReadableSpan, ...]:
        return tuple(self.memory.get_finished_spans()) if self.memory else ()

    def shutdown(self) -> None:
        self.provider.shutdown()  # flushes a batching exporter


def create_tracing(
    *,
    exporter: SpanExporter | None = None,
    capture_content: bool = False,
    service_name: str = "mini-agent",
) -> Tracing:
    """Own provider per call (no global state), so tests and CLI runs never share spans."""
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    memory: InMemorySpanExporter | None = None
    if exporter is None:
        memory = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(memory))
    else:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    handler = OtelCallbackHandler(
        provider.get_tracer("mini_agent"), capture_content=capture_content
    )
    return Tracing(handler=handler, provider=provider, memory=memory)


def otlp_exporter_from_env() -> SpanExporter | None:
    """An OTLP/HTTP exporter when OTEL_EXPORTER_OTLP_ENDPOINT is set; None otherwise."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError as exc:
        raise ConfigError(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but the OTLP exporter is not installed: "
            "pip install 'langgraph-mini-agent[otlp]'"
        ) from exc
    return OTLPSpanExporter()  # endpoint and headers come from the standard OTEL_* variables


def render_trace_tree(spans: Sequence[ReadableSpan]) -> str:
    """The finished spans as an indented tree: what ran, in what order, for how long."""
    known = {s.context.span_id for s in spans}
    children: dict[int | None, list[ReadableSpan]] = {}
    for span in spans:
        parent = span.parent.span_id if span.parent and span.parent.span_id in known else None
        children.setdefault(parent, []).append(span)

    lines: list[str] = []

    def walk(parent_id: int | None, depth: int) -> None:
        for span in sorted(children.get(parent_id, []), key=lambda s: s.start_time or 0):
            millis = ((span.end_time or 0) - (span.start_time or 0)) / 1e6
            marks = [e.name for e in span.events if e.name != "exception"]
            if span.status.status_code == StatusCode.ERROR:
                marks.append("ERROR")
            suffix = f"  <{', '.join(marks)}>" if marks else ""
            lines.append(f"{'  ' * depth}{span.name}  {millis:.1f} ms{suffix}")
            walk(span.context.span_id, depth + 1)

    walk(None, 0)
    return "\n".join(lines)
