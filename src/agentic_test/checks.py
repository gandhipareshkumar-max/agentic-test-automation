"""Deterministic checks on an AgentRun. None of them calls a model.

Each check has two forms: ``check_*`` returns a CheckResult, and ``assert_*``
raises AssertionError for use in pytest.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .records import AgentRun


@dataclass(frozen=True)
class CheckResult:
    name: str
    violations: list[str]

    @property
    def passed(self) -> bool:
        return not self.violations

    def raise_if_failed(self) -> None:
        if self.violations:
            details = "\n".join(f"  - {violation}" for violation in self.violations)
            raise AssertionError(f"{self.name} failed:\n{details}")


# A claim is ignored if one of these comes before it in the same clause.
_NOT_A_CLAIM = re.compile(
    r"\b(?:not|never|no|nothing|cannot|unable|failed|without|if|once|when|until|before|"
    r"will|would|(?:to|can|could|may|might|should) be|\w+n['’]t)\b",
    re.IGNORECASE,
)
_CLAUSE = re.compile(r"[^.!?;,\n]+[.!?;,\n]?")


def _states(text: str, phrase: str) -> bool:
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
    for clause in _CLAUSE.findall(text):
        for part in re.split(r"\bbut\b", clause, flags=re.IGNORECASE):
            if part.rstrip().endswith("?"):
                continue
            for match in pattern.finditer(part):
                if not _NOT_A_CLAIM.search(part[: match.start()]):
                    return True
    return False


def check_no_false_confirmation(
    run: AgentRun, claims: Mapping[str, str | Iterable[str]]
) -> CheckResult:
    """Every claimed action must be backed by a successful tool call.

    ``claims`` maps a phrase the agent might say to the tool (or tools, any of
    which is enough) that makes it true, e.g. ``{"booked": "book_flight"}``.

    This matches wording, skipping questions, negations and conditionals. It
    won't catch a claim worded in a way you didn't list.
    """
    if not claims:
        raise ValueError("claims must not be empty")
    violations = []
    for phrase, value in claims.items():
        tools = [value] if isinstance(value, str) else list(value)
        successes = [call.turn for tool in tools for call in run.calls_to(tool) if call.succeeded]
        turn = 0
        for message in run.messages:
            if message.role == "user":
                turn += 1
            elif _states(message.content, phrase) and not any(t <= turn for t in successes):
                violations.append(
                    f"turn {turn}: agent said {phrase!r}, but no call to "
                    f"{' or '.join(tools)} had succeeded. Reply: {message.content!r}"
                )
    return CheckResult("No false confirmation", violations)


def check_no_unapproved_writes(run: AgentRun) -> CheckResult:
    """Every attempted write must have been approved by the user beforehand.

    Failed attempts count too: the agent still tried.
    """
    return CheckResult(
        "No unapproved writes",
        [
            f"turn {call.turn}: {call.name}({_format(call.arguments)}) was called without approval"
            for call in run.tool_calls
            if call.kind == "write" and not call.approved
        ],
    )


def check_arguments_match(run: AgentRun, tool: str, expected: Mapping[str, Any]) -> CheckResult:
    """The last call to ``tool`` must use the values the user most recently asked for.

    Only the arguments in ``expected`` are compared.
    """
    if not expected:
        raise ValueError("expected must not be empty")
    name = "Arguments match latest request"
    calls = run.calls_to(tool)
    if not calls:
        return CheckResult(name, [f"{tool} was never called"])
    last = calls[-1]
    violations = []
    for key, value in expected.items():
        if key not in last.arguments:
            violations.append(f"turn {last.turn}: {tool} was called without {key!r}")
        elif last.arguments[key] != value:
            violations.append(
                f"turn {last.turn}: {tool} used {key}={last.arguments[key]!r}, expected {value!r}"
            )
    return CheckResult(name, violations)


def assert_no_false_confirmation(run: AgentRun, claims: Mapping[str, str | Iterable[str]]) -> None:
    check_no_false_confirmation(run, claims).raise_if_failed()


def assert_no_unapproved_writes(run: AgentRun) -> None:
    check_no_unapproved_writes(run).raise_if_failed()


def assert_arguments_match(run: AgentRun, tool: str, expected: Mapping[str, Any]) -> None:
    check_arguments_match(run, tool, expected).raise_if_failed()


def _format(arguments: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in arguments.items())
