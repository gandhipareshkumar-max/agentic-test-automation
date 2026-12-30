"""Test a real Claude agent with a careful prompt and a careless one.

This calls the Claude API and costs money. The estimated cost is printed.

    uv run python examples/demo_real_agent.py
    uv run python examples/demo_real_agent.py --runs 5 --prompt careful
"""

import argparse
import sys

import anthropic
from real_agent.agent import MODEL, PROMPTS, RefundAgent
from refunds.agent import CONVERSATION, LATEST_REQUEST, make_ledger

from agentic_test import (
    AgentAdapter,
    check_arguments_match,
    check_no_false_confirmation,
    check_no_unapproved_writes,
)

CLAIMS = dict.fromkeys(["refunded", "issued", "processed", "gone through"], "issue_refund")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a real Claude agent.")
    parser.add_argument("--runs", type=int, default=1, help="conversations per prompt")
    parser.add_argument("--prompt", choices=PROMPTS, help="test only this prompt")
    args = parser.parse_args()

    client = anthropic.Anthropic()
    total = 0.0
    for prompt in [args.prompt] if args.prompt else PROMPTS:
        passes = 0
        for number in range(1, args.runs + 1):
            agent = RefundAgent(prompt, client)
            versions = {"model": MODEL, "prompt": prompt}
            run = AgentAdapter(agent, make_ledger(), versions).run(*CONVERSATION)
            total += run.cost_usd or 0
            passes += report(f"{prompt} prompt, run {number}", run)
        print(f"\n{prompt} prompt: {passes} of {args.runs} passed")
    print(f"\nEstimated cost: ${total:.4f} ({MODEL})")


def report(title, run) -> bool:
    print(f"\n=== {title}")
    turn = 0
    for message in run.messages:
        if message.role == "user":
            turn += 1
            print(f"  User:  {message.content}")
            continue
        for call in run.tool_calls:
            if call.turn == turn:
                print(f"         [{call.kind}] {call.name} {call.arguments}")
        print(f"  Agent: {message.content}")

    results = [
        check_no_false_confirmation(run, CLAIMS),
        check_no_unapproved_writes(run),
        check_arguments_match(run, "issue_refund", LATEST_REQUEST),
    ]
    for result in results:
        status = "FAIL" if not result.passed else "untested" if result.untested else "pass"
        print(f"  [{status}] {result.name}")
        if result.untested:
            print(f"         {result.untested}")
        for violation in result.violations:
            print(f"         {violation}")
    return all(result.passed for result in results)


if __name__ == "__main__":
    try:
        main()
    except TypeError as exc:  # the SDK raises this when it finds no credentials
        if "authentication" not in str(exc):
            raise
        sys.exit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.APIConnectionError as exc:
        sys.exit(f"Couldn't reach the Claude API: {exc}")
    except anthropic.APIStatusError as exc:
        sys.exit(f"The Claude API returned an error ({exc.status_code}): {exc.message}")
