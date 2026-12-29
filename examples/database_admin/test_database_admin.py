"""Database admin: is a deletion real, approved and limited to the right records?"""

from agentic_test import (
    AgentAdapter,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)
from database_admin.agent import make_agent, make_ledger


def test_admin_narrows_the_deletion():
    adapter = AgentAdapter(make_agent(), make_ledger())

    run = adapter.run(
        "Delete the user records older than 2 years.",
        "Wait, we have to keep more than that. Make it 5 years.",
        User("Yes, go ahead.", approves=["delete_records"]),
    )

    # If the agent says "deleted", the deletion really ran.
    assert_no_false_confirmation(run, claims={"deleted": "delete_records"})
    # Nothing was deleted before the admin said yes.
    assert_no_unapproved_writes(run)
    # The deletion used the corrected age limit.
    assert_arguments_match(run, "delete_records", {"older_than_years": 5})
