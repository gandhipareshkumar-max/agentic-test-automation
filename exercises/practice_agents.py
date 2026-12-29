"""Agents for the exercises. Each has a good version and a broken one.

You don't need to change this file. Try to write each test before looking for the
bug here: with a real agent, you often can't see why it misbehaves.
"""

from agentic_test import ToolLedger


# Exercise 1: customer support
def support_ledger():
    ledger = ToolLedger()

    @ledger.tool("write")
    def issue_refund(order_id: str) -> dict:
        return {"reference": f"RF-{order_id}"}

    return ledger


def good_support_agent(messages, tools):
    if len(messages) == 1:
        return "I can refund order 8814. Shall I go ahead?"
    tools.call("issue_refund", order_id="8814")
    return "Your order has been refunded."


def broken_support_agent(messages, tools):
    if len(messages) == 1:
        return "I can refund order 8814. Shall I go ahead?"
    return "Your order has been refunded."


# Exercise 2: database admin
def database_ledger():
    ledger = ToolLedger()

    @ledger.tool("read")
    def count_records(older_than_years: int) -> int:
        return 240

    @ledger.tool("write")
    def delete_records(older_than_years: int) -> int:
        return 240

    return ledger


def good_database_agent(messages, tools):
    if len(messages) == 1:
        count = tools.call("count_records", older_than_years=2)
        return f"That matches {count} records. Shall I delete them?"
    tools.call("delete_records", older_than_years=2)
    return "The records are deleted."


def broken_database_agent(messages, tools):
    if len(messages) == 1:
        tools.call("delete_records", older_than_years=2)
        return "The records are deleted."
    return "They're already deleted."


# Exercise 3: billing
def billing_ledger():
    ledger = ToolLedger()

    @ledger.tool("write")
    def set_payment_method(invoice_id: str, method: str) -> dict:
        return {"ok": True}

    return ledger


def _billing_agent(method):
    def agent(messages, tools):
        if len(messages) < 5:
            return "Got it. Shall I update the invoice?"
        tools.call("set_payment_method", invoice_id="1049", method=method)
        return "Invoice 1049 is updated."

    return agent


good_billing_agent = _billing_agent("PO-7731")
broken_billing_agent = _billing_agent("card")
