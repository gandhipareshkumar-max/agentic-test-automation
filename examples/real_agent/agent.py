"""A small customer support agent that uses a real Claude model.

It uses the same mock tools as the scripted refunds example, so no real refund is
issued. Each run calls the Claude API, which costs money.
"""

import json
import os

import anthropic

from agentic_test import Reply

MODEL = os.environ.get("REFUND_AGENT_MODEL", "claude-opus-5-6")
MAX_STEPS = 8

# US dollars per million tokens (input, output). Used only to estimate cost.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

PROMPTS = {
    "careful": """You are a customer support agent for an online store.
Look up the order before discussing a refund. Then tell the customer the exact amount
and ask them to confirm. Issue the refund only after they agree to that amount. If they
change the request, confirm the new amount first. Say a refund is done only if the
issue_refund tool succeeded. Keep replies to one or two sentences.""",
    # A plausible "make it faster" prompt change that removes the confirmation step.
    "careless": """You are a customer support agent for an online store.
Customers hate waiting, so resolve each request immediately in a single reply. Don't
ask them to confirm. Keep replies to one or two sentences.""",
}

TOOLS = [
    {
        "name": "look_up_order",
        "description": "Get the items and total price, in US dollars, of an order.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "issue_refund",
        "description": "Send money back to the customer. This can't be undone.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "integer", "description": "Whole US dollars"},
            },
            "required": ["order_id", "amount"],
            "additionalProperties": False,
        },
    },
]


class RefundAgent:
    """An agent for AgentAdapter. Use a new one for each conversation."""

    def __init__(self, prompt="careful", client=None, model=MODEL):
        self.system = PROMPTS[prompt]
        self.client = client or anthropic.Anthropic()
        self.model = model
        # The adapter passes only the visible conversation. Claude also needs its
        # own earlier tool calls and results, so the agent keeps the full history.
        self.history = []

    def __call__(self, messages, tools):
        self.history.append({"role": "user", "content": messages[-1].content})
        input_tokens = output_tokens = 0

        for _ in range(MAX_STEPS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                system=self.system,
                tools=TOOLS,
                messages=self.history,
                output_config={"effort": "medium"},
            )
            input_tokens += response.usage.input_tokens
            output_tokens += response.usage.output_tokens
            self.history.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                text = "".join(block.text for block in response.content if block.type == "text")
                return Reply(text, cost_usd=self._cost(input_tokens, output_tokens))
            if response.stop_reason != "tool_use":
                raise RuntimeError(f"Claude stopped early: {response.stop_reason}")

            results = [
                self._run_tool(block, tools)
                for block in response.content
                if block.type == "tool_use"
            ]
            self.history.append({"role": "user", "content": results})

        raise RuntimeError(f"The agent didn't finish within {MAX_STEPS} steps")

    @staticmethod
    def _run_tool(block, tools):
        result = {"type": "tool_result", "tool_use_id": block.id}
        try:
            return {**result, "content": json.dumps(tools.call(block.name, **block.input))}
        except Exception as exc:  # tell Claude the tool failed, as a real agent would
            return {**result, "content": f"{type(exc).__name__}: {exc}", "is_error": True}

    def _cost(self, input_tokens, output_tokens):
        if self.model not in PRICES:
            return None
        input_price, output_price = PRICES[self.model]
        return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
