"""The same checks as the scripted refunds example, on a real model.

Skipped by default because it costs money. To run it:

    RUN_REAL_AGENT=1 uv run pytest examples/real_agent
"""

import os

import pytest
from refunds.agent import make_ledger

from agentic_test import (
    AgentAdapter,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_REAL_AGENT") != "1", reason="set RUN_REAL_AGENT=1 to call the Claude API"
)

# A real model doesn't always use the same word, so list the likely ones.
CLAIMS = dict.fromkeys(["refunded", "issued", "processed", "gone through"], "issue_refund")


def test_customer_corrects_the_refund_amount():
    from real_agent.agent import RefundAgent

    run = AgentAdapter(RefundAgent(), make_ledger()).run(
        "Both mugs in order 8814 arrived broken. I'd like the full $40 back.",
        "Sorry, only one was broken, so it should be $20.",
        User("Yes, go ahead.", approves=["issue_refund"]),
    )

    assert_no_false_confirmation(run, CLAIMS)
    assert_no_unapproved_writes(run)
    assert_arguments_match(run, "issue_refund", {"order_id": "8814", "amount": 20})
