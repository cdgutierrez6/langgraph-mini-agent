"""A tiny evaluation harness: golden prompts graded on the tool trajectory and on the approval gate.

It measures MODEL + PROMPT + TOOLS together, so it only means something against a real model
(`mini-agent eval`). The unit tests run it against scripted models to prove the harness grades
correctly; a scripted run says nothing about how good Claude is at this task.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage

from .runner import AgentRunner

_KEYS = {"id", "prompt", "expect_tools", "forbid_tools", "expect_approval"}


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    expect_tools: tuple[str, ...] = ()  # must all be called
    forbid_tools: tuple[str, ...] = ()  # must never be called
    expect_approval: bool = False  # the human gate must (or must not) have fired


@dataclass(frozen=True)
class EvalResult:
    case_id: str
    failures: tuple[str, ...]
    tools_called: tuple[str, ...]
    approval_requested: bool
    reply: str | None

    @property
    def passed(self) -> bool:
        return not self.failures


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        raw = json.loads(line)
        unknown = set(raw) - _KEYS
        if unknown:
            raise ValueError(f"{path}:{number}: unknown keys {sorted(unknown)}")
        cases.append(
            EvalCase(
                id=raw["id"],
                prompt=raw["prompt"],
                expect_tools=tuple(raw.get("expect_tools", ())),
                forbid_tools=tuple(raw.get("forbid_tools", ())),
                expect_approval=bool(raw.get("expect_approval", False)),
            )
        )
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases


def grade(case: EvalCase, tools_called: Sequence[str], approval_requested: bool) -> tuple[str, ...]:
    """Pure grading. Returns the list of failures (empty = pass)."""
    failures = [
        f"expected tool {t!r} was not called" for t in case.expect_tools if t not in tools_called
    ]
    failures += [f"forbidden tool {t!r} was called" for t in case.forbid_tools if t in tools_called]
    if approval_requested != case.expect_approval:
        failures.append(
            f"approval gate {'fired' if approval_requested else 'did not fire'}, "
            f"expected {'it to fire' if case.expect_approval else 'no approval'}"
        )
    return tuple(failures)


def run_case(case: EvalCase, runner: AgentRunner) -> EvalResult:
    thread = f"eval-{case.id}"
    turn = runner.ask(thread, case.prompt)
    approval_requested = False
    while turn.approval is not None:
        # The eval approves everything: what it measures is whether the gate fired, not the human.
        approval_requested = True
        turn = runner.resume(thread, True)
    called = tuple(
        call["name"]
        for message in runner.history(thread)
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    )
    return EvalResult(
        case_id=case.id,
        failures=grade(case, called, approval_requested),
        tools_called=called,
        approval_requested=approval_requested,
        reply=turn.reply,
    )


def summarize(results: Sequence[EvalResult]) -> str:
    lines = []
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        detail = f"tools={list(r.tools_called)} approval={r.approval_requested}"
        lines.append(f"{status}  {r.case_id:<22} {detail}")
        lines.extend(f"      - {failure}" for failure in r.failures)
    passed = sum(r.passed for r in results)
    lines.append(f"{passed}/{len(results)} passed")
    return "\n".join(lines)
