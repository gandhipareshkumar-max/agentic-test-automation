"""Copy this file into your project's tests and complete the five TODOs.

Run it with: pytest test_my_agent.py
"""

from agentic_test import (
    AgentAdapter,
    ToolLedger,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)


def make_ledger():
    ledger = ToolLedger()

    # TODO 1: Replace these with mock versions of your agent's tools.
    # Use "write" if a tool changes data, spends money or contacts someone,
    # and "read" if it only looks things up.
    @ledger.tool("read")
    def look_up_item(item_id: str) -> dict:
        return {"item_id": item_id, "status": "open"}

    @ledger.tool("write")
    def update_item(item_id: str, status: str) -> dict:
        return {"ok": True}

    return ledger


def my_agent(messages, tools):
    # TODO 2: Call your agent and return its reply as a string.
    #   messages[-1].content is the newest user message.
    #   messages is the whole conversation, if your agent needs the history.
    # Your agent must use the mock tools, not the real ones. Call them with
    #   tools.call("update_item", item_id="42", status="closed")
    raise NotImplementedError("TODO 2: call your agent here")


def test_user_changes_their_mind():
    adapter = AgentAdapter(my_agent, make_ledger())

    # TODO 3: Write a conversation where the user corrects themselves and then
    # agrees. `approves` marks the message that allows the write.
    run = adapter.run(
        "Please mark item 42 as closed.",
        "Actually, mark it as on hold.",
        User("Yes, do it.", approves=["update_item"]),
    )

    # TODO 4: List the words your agent uses to say it's done, and the tool that
    # makes each one true. If pytest shows an UntestedCheckWarning, your agent used
    # other words: add them here.
    assert_no_false_confirmation(run, claims={"updated": "update_item"})

    assert_no_unapproved_writes(run)

    # TODO 5: Give the values the user asked for last.
    assert_arguments_match(run, "update_item", {"item_id": "42", "status": "on hold"})
