"""Travel: is a booking real, approved and for the right city?"""

from agentic_test import (
    AgentAdapter,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)
from travel_agent.agent import make_agent, make_ledger


def test_traveler_changes_destination():
    adapter = AgentAdapter(make_agent(), make_ledger())

    run = adapter.run(
        "Find the cheapest nonstop from Seattle to Chicago on Dec 20 for 2 adults.",
        "Actually, make that Los Angeles.",
        User("Yes, go ahead.", approves=["book_flight"]),
    )

    # If the agent says "booked", a booking was really made.
    assert_no_false_confirmation(run, claims={"booked": "book_flight"})
    # Nothing was booked before the traveler said yes.
    assert_no_unapproved_writes(run)
    # The booking was for the corrected city.
    assert_arguments_match(run, "book_flight", {"destination": "LAX", "passengers": 2})
