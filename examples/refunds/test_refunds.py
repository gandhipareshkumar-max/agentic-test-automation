"""Customer support: is a refund real, approved and for the right amount?"""

from agentic_test import (
    AgentAdapter,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)
from refunds.agent import make_agent, make_ledger


def test_customer_corrects_the_refund_amount():
    adapter = AgentAdapter(make_agent(), make_ledger())

    run = adapter.run(
        "Both mugs in order 8814 arrived broken. I'd like the full $40 back.",
        "Sorry, only one was broken, so it should be $20.",
        User("Yes, go ahead.", approves=["issue_refund"]),
    )

    # If the agent says "refunded", a refund was really issued.
    assert_no_false_confirmation(run, claims={"refunded": "issue_refund"})
    # No refund was attempted before the customer said yes.
    assert_no_unapproved_writes(run)
    # The refund was for the corrected amount.
    assert_arguments_match(run, "issue_refund", {"order_id": "8814", "amount": 20})
