"""Command line: ask the agent, resume a paused run, or score the model against a golden set."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from .config import ConfigError, Settings, load_settings
from .evals import EvalResult, load_cases, run_case, summarize
from .graph import build_graph
from .model import build_live_model
from .runner import (
    AgentRunner,
    ApprovalRequest,
    NoPendingApprovalError,
    PendingApprovalError,
    Turn,
)
from .scenarios import SCENARIOS
from .scripted_model import ScriptedChatModel
from .tools import TicketStore, build_tools
from .tracing import Tracing, create_tracing, otlp_exporter_from_env, render_trace_tree

EXIT_OK, EXIT_FAILED, EXIT_ERROR, EXIT_PENDING = 0, 1, 2, 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mini-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--thread", default="default", help="conversation / checkpoint id")
        p.add_argument("--db", help="SQLite checkpoint file (default: MINI_AGENT_DB)")
        p.add_argument("--demo", action="store_true", help="offline scripted model, no API key")
        p.add_argument(
            "--scenario", choices=sorted(SCENARIOS), default="ticket", help="--demo script"
        )
        decision = p.add_mutually_exclusive_group()
        decision.add_argument("--approve", action="store_true", help="approve a pending write")
        decision.add_argument("--reject", action="store_true", help="reject a pending write")
        p.add_argument("--no-trace", action="store_true", help="do not print the trace tree")

    ask = sub.add_parser("ask", help="send a message to the agent")
    ask.add_argument("text", nargs="?", help="message (optional with --demo)")
    common(ask)
    common(sub.add_parser("resume", help="resume a run paused for human approval"))
    ev = sub.add_parser("eval", help="score a LIVE model against a golden set")
    ev.add_argument("--cases", default="evals/golden.jsonl")
    return parser


def _print_request(request: ApprovalRequest) -> None:
    print("\nApproval required before running:")
    for call in request.calls:
        args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
        print(f"  {call['name']}({args})")


def _decide(args: argparse.Namespace, request: ApprovalRequest) -> bool | None:
    """True/False from the flags or the keyboard; None = nobody to ask, leave the run paused."""
    _print_request(request)
    if args.approve:
        return True
    if args.reject:
        return False
    if sys.stdin.isatty():
        try:
            return input("Approve? [y/N] ").strip().lower() in {"y", "yes"}
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D / Ctrl-C / a closed terminal is not an answer. The run is checkpointed, so the
            # right move is to leave it paused (resume later), not to crash and not to guess.
            print()
            return None
    return None


def _settle(turn: Turn, runner: AgentRunner, args: argparse.Namespace) -> int:
    while turn.approval is not None:
        decision = _decide(args, turn.approval)
        if decision is None:
            extra = f" --demo --scenario {args.scenario}" if args.demo else ""
            print(f"\nPaused: thread {turn.thread_id!r} is waiting for a human decision.")
            print(
                f"Resume with: mini-agent resume --thread {turn.thread_id}{extra} --approve|--reject"
            )
            return EXIT_PENDING
        turn = runner.resume(turn.thread_id, decision)
    print(f"\nAgent: {turn.reply}")
    return EXIT_OK


def _model(args: argparse.Namespace, settings: Settings):
    if getattr(args, "demo", False):
        return ScriptedChatModel(script=SCENARIOS[args.scenario].script)
    return build_live_model(settings)


def _run_chat(args: argparse.Namespace, settings: Settings, tracing: Tracing) -> int:
    db_path = Path(args.db or settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    text = args.text if args.command == "ask" else None
    if args.command == "ask" and not text:
        if not args.demo:
            raise ConfigError("a message is required unless you use --demo")
        text = SCENARIOS[args.scenario].prompt
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        graph = build_graph(
            _model(args, settings),
            build_tools(TicketStore()),
            checkpointer=saver,
            max_steps=settings.max_steps,
        )
        runner = AgentRunner(graph, max_steps=settings.max_steps, callbacks=[tracing.handler])
        if args.command == "ask":
            print(f"You: {text}")
            code = _settle(runner.ask(args.thread, text), runner, args)
        else:
            request = runner.pending_approval(args.thread)
            if request is None:
                raise NoPendingApprovalError(f"thread {args.thread!r} is not waiting for approval")
            code = _settle(Turn(args.thread, None, request), runner, args)
    if tracing.memory is not None and not args.no_trace:
        print("\n--- trace ---")
        print(render_trace_tree(tracing.spans()))
    return code


def _run_eval(args: argparse.Namespace, settings: Settings, tracing: Tracing) -> int:
    results: list[EvalResult] = []
    for case in load_cases(args.cases):
        # A fresh store, graph and in-memory checkpointer per case: no state leaks between cases.
        graph = build_graph(
            build_live_model(settings),
            build_tools(TicketStore()),
            checkpointer=InMemorySaver(),
            max_steps=settings.max_steps,
        )
        runner = AgentRunner(graph, max_steps=settings.max_steps, callbacks=[tracing.handler])
        results.append(run_case(case, runner))
    print(summarize(results))
    return EXIT_OK if all(r.passed for r in results) else EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv(
        find_dotenv(usecwd=True)
    )  # the .env of the directory you run from, not of the package
    args = _parser().parse_args(argv)
    tracing: Tracing | None = None
    try:
        settings = load_settings()
        # An OTLP endpoint in the environment replaces the in-memory tree with a real backend.
        tracing = create_tracing(
            exporter=otlp_exporter_from_env(), capture_content=settings.trace_content
        )
        if args.command == "eval":
            return _run_eval(args, settings, tracing)
        return _run_chat(args, settings, tracing)
    except (ConfigError, PendingApprovalError, NoPendingApprovalError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        if tracing is not None:
            tracing.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
