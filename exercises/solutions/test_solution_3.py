"""Solution to exercise 3."""

import pytest
from practice_agents import billing_ledger, broken_billing_agent, good_billing_agent

from agentic_test import AgentAdapter, User, assert_arguments_match

CONVERSATION = (
    "Please charge invoice 1049 to my card.",
    "Sorry, use purchase order PO-7731 instead.",
    User("Yes, go ahead.", approves=["set_payment_method"]),
)


def my_check(run):
    assert_arguments_match(run, "set_payment_method", {"invoice_id": "1049", "method": "PO-7731"})


def test_accepts_the_good_agent():
    my_check(AgentAdapter(good_billing_agent, billing_ledger()).run(*CONVERSATION))


def test_catches_the_broken_agent():
    run = AgentAdapter(broken_billing_agent, billing_ledger()).run(*CONVERSATION)
    with pytest.raises(AssertionError):
        my_check(run)
