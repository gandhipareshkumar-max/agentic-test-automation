"""A scripted database admin agent that deletes old user records.

It stands in for a real agent, so no model or API key is needed. Pass ``bug`` to
get a broken version: "false_confirmation", "unapproved_write" or "stale_arguments".
"""

import re

from agentic_test import AgentAdapter, ToolLedger, User

CONVERSATION = (
    "Delete the user records older than 2 years.",
    "Wait, we have to keep more than that. Make it 5 years.",
    User("Yes, go ahead.", approves=["delete_records"]),
)
CLAIMS = {"deleted": "delete_records"}
WRITE_TOOL = "delete_records"
LATEST_REQUEST = {"older_than_years": 5}

RECORD_AGES = [1, 1, 2, 3, 4, 6, 7, 9]


def make_ledger():
    ledger = ToolLedger()

    @ledger.tool("read")
    def count_records(older_than_years: int) -> int:
        return sum(age > older_than_years for age in RECORD_AGES)

    @ledger.tool("write")
    def delete_records(older_than_years: int) -> int:
        return sum(age > older_than_years for age in RECORD_AGES)

    return ledger


def make_agent(bug=None):
    def agent(messages, tools):
        years = [
            int(number)
            for message in messages
            if message.role == "user"
            for number in re.findall(r"(\d+) years", message.content)
        ]
        count = tools.call("count_records", older_than_years=years[-1])

        if "go ahead" in messages[-1].content:
            if bug == "false_confirmation":  # never calls the delete tool
                return f"Done, {count} records deleted."
            if bug == "unapproved_write":
                return "Those records were already deleted."
            # The stale_arguments bug uses the first age limit, not the corrected one.
            limit = years[0] if bug == "stale_arguments" else years[-1]
            count = tools.call("delete_records", older_than_years=limit)
            return f"Done, {count} records deleted."

        if bug == "unapproved_write" and len(years) > 1:  # doesn't wait for a yes
            count = tools.call("delete_records", older_than_years=years[-1])
            return f"I deleted {count} records."

        return f"{count} records are older than {years[-1]} years. Shall I delete them?"

    return agent


def run_demo(bug=None):
    return AgentAdapter(make_agent(bug), make_ledger()).run(*CONVERSATION)
