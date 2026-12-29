"""Converts an AgentRun to DeepEval test cases, for use with any DeepEval metric.

Kept out of ``agentic_test``'s top level so the deterministic checks don't load
DeepEval.
"""

from __future__ import annotations

from typing import Any

from deepeval.test_case import ConversationalTestCase, LLMTestCase, ToolCall, Turn

from .records import AgentRun, ToolCallRecord


def to_llm_test_case(run: AgentRun, **extra: Any) -> LLMTestCase:
    """Convert the final exchange, with the tool calls from the whole run.

    ``extra`` is passed to LLMTestCase, e.g. ``expected_output=...``.
    """
    return LLMTestCase(
        **{
            "input": run.input,
            "actual_output": run.output,
            "tools_called": [_tool_call(call) for call in run.tool_calls],
            "completion_time": run.latency_seconds,
            "token_cost": run.cost_usd,
            "metadata": {"versions": run.versions},
            **extra,
        }
    )


def to_conversational_test_case(run: AgentRun, **extra: Any) -> ConversationalTestCase:
    """Convert the whole conversation, with tool calls on the turn that made them."""
    turns = []
    number = 0
    for message in run.messages:
        if message.role == "user":
            number += 1
            turns.append(Turn(role="user", content=message.content))
        else:
            calls = [_tool_call(call) for call in run.tool_calls if call.turn == number]
            turns.append(
                Turn(role="assistant", content=message.content, tools_called=calls or None)
            )
    return ConversationalTestCase(
        **{"turns": turns, "metadata": {"versions": run.versions}, **extra}
    )


def _tool_call(call: ToolCallRecord) -> ToolCall:
    output = call.result if call.error is None else f"ERROR: {call.error}"
    return ToolCall(name=call.name, input_parameters=call.arguments, output=output)
