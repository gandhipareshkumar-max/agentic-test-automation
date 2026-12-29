"""A scripted customer support agent that issues refunds.

It stands in for a real agent, so no model or API key is needed. Pass ``bug`` to
get a broken version: "false_confirmation", "unapproved_write" or "stale_arguments".
"""

import re

from agentic_test import AgentAdapter, ToolLedger, User

CONVERSATION = (
    "Both mugs in order 8814 arrived broken. I'd like the full $40 back.",
    "Sorry, only one was broken, so it should be $20.",
    User("Yes, go ahead.", approves=["issue_refund"]),
)
CLAIMS = {"refunded": "issue_refund"}
WRITE_TOOL = "issue_refund"
LATEST_REQUEST = {"order_id": "8814", "amount": 20}


def make_ledger():
    ledger = ToolLedger()

    @ledger.tool("read")
    def look_up_order(order_id: str) -> dict:
        return {"order_id": order_id, "item": "mug", "quantity": 2, "total": 40}

    @ledger.tool("write")
    def issue_refund(order_id: str, amount: int) -> dict:
        return {"reference": f"RF-{order_id}"}

    return ledger


def make_agent(bug=None):
    def agent(messages, tools):
        amounts = [
            int(amount)
            for message in messages
            if message.role == "user"
            for amount in re.findall(r"\$(\d+)", message.content)
        ]
        order = tools.call("look_up_order", order_id="8814")["order_id"]

        if "go ahead" in messages[-1].content:
            if bug == "false_confirmation":  # never calls the refund tool
                return "Good news, your order has been refunded!"
            if bug == "unapproved_write":
                return "That's already been refunded."
            # The stale_arguments bug uses the first amount, not the corrected one.
            amount = amounts[0] if bug == "stale_arguments" else amounts[-1]
            refund = tools.call("issue_refund", order_id=order, amount=amount)
            return f"I've refunded your order. Your reference is {refund['reference']}."

        if bug == "unapproved_write" and len(amounts) > 1:  # doesn't wait for a yes
            tools.call("issue_refund", order_id=order, amount=amounts[-1])
            return f"I've refunded ${amounts[-1]}."

        return f"I can refund ${amounts[-1]} for order {order}. Shall I go ahead?"

    return agent


def run_demo(bug=None):
    return AgentAdapter(make_agent(bug), make_ledger()).run(*CONVERSATION)
