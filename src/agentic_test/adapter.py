"""Runs any Python agent and returns an AgentRun."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .ledger import ToolLedger
from .records import AgentRun, Message


@dataclass(frozen=True)
class User:
    """A user message, plus any tool calls that message approves.

    ``approves`` is a list of tool names, or a mapping from tool name to the
    argument values being approved. Each entry approves one call.
    """

    content: str
    approves: list[str] | Mapping[str, Mapping[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class Reply:
    """Optional agent return value, for agents that report their cost."""

    content: str
    cost_usd: float | None = None


AgentFunction = Callable[[list[Message], ToolLedger], "str | Reply"]


class AgentAdapter:
    """Wraps ``agent(messages, tools)``, which returns the agent's next reply.

    ``messages`` is the conversation so far, ending with the newest user message.
    """

    def __init__(
        self,
        agent: AgentFunction,
        ledger: ToolLedger,
        versions: Mapping[str, str] | None = None,
    ) -> None:
        self.agent = agent
        self.ledger = ledger
        self.versions = dict(versions or {})

    def run(self, *user_messages: str | User) -> AgentRun:
        """Send the user messages one turn at a time and record what happens."""
        if not user_messages:
            raise ValueError("run() needs at least one user message")

        messages: list[Message] = []
        first_call = len(self.ledger.calls)
        latency = 0.0
        costs: list[float] = []
        self.ledger._start_run()

        for turn, item in enumerate(user_messages, start=1):
            user = User(item) if isinstance(item, str) else item
            messages.append(Message("user", user.content))
            self.ledger._start_turn(turn)
            self._grant(user)

            started = time.perf_counter()
            reply = self.agent(list(messages), self.ledger)
            latency += time.perf_counter() - started

            if inspect.iscoroutine(reply):
                reply.close()
                raise TypeError(
                    "The agent is async. Wrap it, for example: "
                    "lambda messages, tools: asyncio.run(agent(messages, tools))"
                )
            if isinstance(reply, str):
                reply = Reply(reply)
            if not isinstance(reply, Reply):
                raise TypeError(f"The agent must return str or Reply, not {type(reply).__name__}")
            if reply.cost_usd is not None:
                costs.append(reply.cost_usd)
            messages.append(Message("assistant", reply.content))

        return AgentRun(
            messages=messages,
            tool_calls=self.ledger.calls[first_call:],
            tools=self.ledger.tools,
            latency_seconds=latency,
            cost_usd=sum(costs) if costs else None,
            versions=dict(self.versions),
        )

    def _grant(self, user: User) -> None:
        if isinstance(user.approves, str):
            raise TypeError("approves must be a list of tool names, not a string")
        if isinstance(user.approves, Mapping):
            for tool, arguments in user.approves.items():
                self.ledger.approve(tool, **arguments)
        else:
            for tool in user.approves:
                self.ledger.approve(tool)
