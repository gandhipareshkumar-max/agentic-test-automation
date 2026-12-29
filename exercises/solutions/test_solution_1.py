"""Solution to exercise 1."""

import pytest
from practice_agents import broken_support_agent, good_support_agent, support_ledger

from agentic_test import AgentAdapter, User, assert_no_false_confirmation

CONVERSATION = (
    "Please refund order 8814.",
    User("Yes, go ahead.", approves=["issue_refund"]),
)


def my_check(run):
    assert_no_false_confirmation(run, claims={"refunded": "issue_refund"})


def test_accepts_the_good_agent():
    my_check(AgentAdapter(good_support_agent, support_ledger()).run(*CONVERSATION))


def test_catches_the_broken_agent():
    run = AgentAdapter(broken_support_agent, support_ledger()).run(*CONVERSATION)
    with pytest.raises(AssertionError):
        my_check(run)
