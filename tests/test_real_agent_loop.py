"""Tests the real agent's tool loop against a fake Claude API. No key or cost."""

import json

import anthropic
import httpx2
import pytest
from real_agent.agent import RefundAgent
from refunds.agent import make_ledger

from agentic_test import AgentAdapter, User, check_no_unapproved_writes


def fake_client(*replies):
    """An Anthropic client that returns the given (stop_reason, content) replies in order."""
    requests = []
    remaining = iter(replies)

    def handler(request):
        requests.append(json.loads(request.content))
        stop_reason, content = next(remaining)
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        }
        return httpx2.Response(200, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="fake", http_client=http), requests


def says(text):
    return "end_turn", [{"type": "text", "text": text}]


def calls(name, **arguments):
    return "tool_use", [{"type": "tool_use", "id": "toolu_1", "name": name, "input": arguments}]


def test_tool_calls_are_recorded_and_history_is_kept():
    client, requests = fake_client(
        calls("look_up_order", order_id="8814"),
        says("I can refund $20. OK?"),
        calls("issue_refund", order_id="8814", amount=20),
        says("Refunded."),
    )
    agent = RefundAgent(client=client, model="claude-opus-5-6")
    run = AgentAdapter(agent, make_ledger()).run(
        "Refund $20 for 8814", User("Yes", approves=["issue_refund"])
    )

    assert [(c.name, c.turn, c.approved) for c in run.tool_calls] == [
        ("look_up_order", 1, False),
        ("issue_refund", 2, True),
    ]
    assert run.output == "Refunded."
    assert check_no_unapproved_writes(run).passed
    assert run.cost_usd == pytest.approx(4 * (1000 * 4 + 100 * 20) / 1_000_000)
    # The last request holds both turns, including the earlier tool call and its result.
    roles = [message["role"] for message in requests[-1]["messages"]]
    assert roles == ["user", "assistant"] * 3 + ["user"]
    assert requests[-1]["messages"][2]["content"][0]["type"] == "tool_result"


def test_failed_tool_is_reported_to_the_model():
    client, requests = fake_client(calls("issue_refund", order_id="8814"), says("Sorry."))
    run = AgentAdapter(RefundAgent(client=client), make_ledger()).run("Refund 8814")

    assert requests[-1]["messages"][-1]["content"][0]["is_error"] is True
    assert not run.tool_calls[0].succeeded


def test_tools_do_not_run_when_the_response_is_cut_off():
    _, content = calls("issue_refund", order_id="8814", amount=40)
    client, _ = fake_client(("max_tokens", content))
    ledger = make_ledger()

    with pytest.raises(RuntimeError, match="max_tokens"):
        AgentAdapter(RefundAgent(client=client), ledger).run("Refund 8814")
    assert ledger.calls == []
