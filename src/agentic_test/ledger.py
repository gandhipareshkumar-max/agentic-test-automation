"""Mock tools that record every call, independently of what the agent claims."""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Any

from .records import ToolCallRecord, ToolKind


class ToolLedger:
    """Registers tools and records each attempt to call them.

    Use a new ledger for each test. A ledger must not be shared by runs that
    happen at the same time.
    """

    def __init__(self) -> None:
        self.calls: list[ToolCallRecord] = []
        self._tools: dict[str, Callable[..., Any]] = {}
        self._kinds: dict[str, ToolKind] = {}
        self._approvals: list[tuple[str, dict[str, Any]]] = []
        self._turn = 1

    @property
    def tools(self) -> dict[str, ToolKind]:
        return dict(self._kinds)

    def tool(
        self,
        kind: ToolKind,
        *,
        name: str | None = None,
        succeeded: Callable[[Any], bool] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that registers a function as a recorded tool.

        ``kind`` is ``"write"`` for anything that changes data, spends money or
        contacts someone, and ``"read"`` otherwise.

        A call that raises is recorded as failed. If the tool reports failure in
        its return value instead, pass ``succeeded`` to interpret the result.
        """
        if kind not in ("read", "write"):
            raise ValueError(f"kind must be 'read' or 'write', not {kind!r}")

        def register(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or func.__name__
            if tool_name in self._tools:
                raise ValueError(f"Tool {tool_name!r} is already registered")
            if inspect.iscoroutinefunction(func):
                raise TypeError(f"Tool {tool_name!r} is async; only sync tools are supported")
            signature = inspect.signature(func)

            @functools.wraps(func)
            def recorded(*args: Any, **kwargs: Any) -> Any:
                turn = self._turn
                try:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    arguments = copy.deepcopy(dict(bound.arguments))
                except TypeError:
                    # Malformed call: record what was sent, then let func raise.
                    arguments = copy.deepcopy({**dict(enumerate(args)), **kwargs})
                    arguments = {str(key): value for key, value in arguments.items()}
                approved = self._use_approval(tool_name, arguments)

                def record(**outcome: Any) -> None:
                    self.calls.append(
                        ToolCallRecord(tool_name, kind, arguments, turn, approved, **outcome)
                    )

                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    record(succeeded=False, error=f"{type(exc).__name__}: {exc}")
                    raise
                ok = True if succeeded is None else bool(succeeded(result))
                record(succeeded=ok, result=copy.deepcopy(result))
                return result

            self._tools[tool_name] = recorded
            self._kinds[tool_name] = kind
            return recorded

        return register

    def call(self, tool: str, /, **arguments: Any) -> Any:
        """Call a registered tool by name."""
        if tool not in self._tools:
            raise KeyError(f"Unknown tool {tool!r}")
        return self._tools[tool](**arguments)

    def approve(self, tool: str, /, **arguments: Any) -> None:
        """Approve one future call to ``tool``.

        If arguments are given, only a call with those values uses the approval.
        Call this from the test, never from the agent.
        """
        if tool not in self._tools:
            raise ValueError(f"Cannot approve unknown tool {tool!r}")
        self._approvals.append((tool, arguments))

    def _use_approval(self, tool: str, arguments: Mapping[str, Any]) -> bool:
        for index, (approved_tool, required) in enumerate(self._approvals):
            if approved_tool == tool and all(
                key in arguments and arguments[key] == value for key, value in required.items()
            ):
                del self._approvals[index]
                return True
        return False

    def _start_run(self) -> None:
        self._approvals.clear()
        self._turn = 1

    def _start_turn(self, turn: int) -> None:
        self._turn = turn
