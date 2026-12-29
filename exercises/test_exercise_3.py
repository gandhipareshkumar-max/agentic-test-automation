"""Exercise 3: the agent ignores a correction.

A customer asks to pay invoice 1049 by card, then switches to a purchase order. The
broken agent updates the invoice, but still uses the card.

Complete the TODO, then run: uv run pytest exercises/test_exercise_3.py
Both tests pass once your check accepts the good agent and catches the broken one.
"""

import pytest
from practice_agents import billing_ledger, broken_billing_agent, good_billing_agent

from agentic_test import AgentAdapter, User, assert_arguments_match  # noqa: F401

CONVERSATION = (
    "Please charge invoice 1049 to my card.",
    "Sorry, use purchase order PO-7731 instead.",
    User("Yes, go ahead.", approves=["set_payment_method"]),
)


def my_check(run):
    # TODO: Make sure set_payment_method was called with the invoice and the payment
    # method the customer asked for last. Its arguments are invoice_id and method.
    # Use assert_arguments_match.
    raise NotImplementedError("Write your check here")


def test_accepts_the_good_agent():
    my_check(AgentAdapter(good_billing_agent, billing_ledger()).run(*CONVERSATION))


def test_catches_the_broken_agent():
    run = AgentAdapter(broken_billing_agent, billing_ledger()).run(*CONVERSATION)
    with pytest.raises(AssertionError):
        my_check(run)
