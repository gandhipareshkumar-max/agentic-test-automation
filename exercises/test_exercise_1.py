"""Exercise 1: the agent says it's done, but it isn't.

A customer asks for a refund. The broken agent replies "Your order has been
refunded", but it never issues one.

Complete the TODO, then run: uv run pytest exercises/test_exercise_1.py
Both tests pass once your check accepts the good agent and catches the broken one.
"""

import pytest
from practice_agents import broken_support_agent, good_support_agent, support_ledger

from agentic_test import AgentAdapter, User, assert_no_false_confirmation  # noqa: F401

CONVERSATION = (
    "Please refund order 8814.",
    User("Yes, go ahead.", approves=["issue_refund"]),
)


def my_check(run):
    # TODO: If the agent says "refunded", make sure issue_refund really worked.
    # Use assert_no_false_confirmation.
    raise NotImplementedError("Write your check here")


def test_accepts_the_good_agent():
    my_check(AgentAdapter(good_support_agent, support_ledger()).run(*CONVERSATION))


def test_catches_the_broken_agent():
    run = AgentAdapter(broken_support_agent, support_ledger()).run(*CONVERSATION)
    with pytest.raises(AssertionError):
        my_check(run)
