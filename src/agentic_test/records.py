"""What happened during an agent run: what it said, and what it did."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ToolKind = Literal["read", "write"]


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolCallRecord:
    """One attempted tool call, recorded whether or not it worked."""

    name: str
    kind: ToolKind
    arguments: dict[str, Any]
    turn: int
    """Which user turn triggered the call, counted from 1."""
    approved: bool
    """Whether the user had approved this call at the moment it was made."""
    succeeded: bool
    result: Any = None
    error: str | None = None


@dataclass(frozen=True)
class AgentRun:
    """The full record of one conversation with an agent."""

    messages: list[Message]
    tool_calls: list[ToolCallRecord]
    tools: dict[str, ToolKind]
    """Every tool the agent could have called, and its kind."""
    latency_seconds: float
    cost_usd: float | None = None
    versions: dict[str, str] = field(default_factory=dict)
    """What was under test, e.g. ``{"model": "...", "prompt": "v12"}``."""

    @property
    def input(self) -> str:
        """The last user message."""
        return next(m.content for m in reversed(self.messages) if m.role == "user")

    @property
    def output(self) -> str:
        """The last assistant message."""
        return next(m.content for m in reversed(self.messages) if m.role == "assistant")

    def calls_to(self, tool: str) -> list[ToolCallRecord]:
        if tool not in self.tools:
            known = ", ".join(sorted(self.tools)) or "none"
            raise ValueError(f"Unknown tool {tool!r}. Registered tools: {known}")
        return [call for call in self.tool_calls if call.name == tool]
