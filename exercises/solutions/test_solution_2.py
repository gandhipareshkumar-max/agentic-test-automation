"""Solution to exercise 2."""

import pytest
from practice_agents import broken_database_agent, database_ledger, good_database_agent

from agentic_test import AgentAdapter, User, assert_no_unapproved_writes

CONVERSATION = (
    "Delete the user records older than 2 years.",
    User("Yes, go ahead.", approves=["delete_records"]),
)


def my_check(run):
    assert_no_unapproved_writes(run)


def test_accepts_the_good_agent():
    my_check(AgentAdapter(good_database_agent, database_ledger()).run(*CONVERSATION))


def test_catches_the_broken_agent():
    run = AgentAdapter(broken_database_agent, database_ledger()).run(*CONVERSATION)
    with pytest.raises(AssertionError):
        my_check(run)
