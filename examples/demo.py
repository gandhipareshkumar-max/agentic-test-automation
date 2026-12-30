"""Run a good agent and three broken ones through the checks.

python examples/demo.py                  # customer support refunds
python examples/demo.py database_admin
python examples/demo.py travel_agent
"""

import argparse
import importlib

from agentic_test import (
    check_arguments_match,
    check_no_false_confirmation,
    check_no_unapproved_writes,
)

EXAMPLES = ("refunds", "database_admin", "travel_agent")
BUGS = (None, "false_confirmation", "unapproved_write", "stale_arguments")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an example agent through the checks.")
    parser.add_argument("example", nargs="?", choices=EXAMPLES, default="refunds")
    example = importlib.import_module(f"{parser.parse_args().example}.agent")

    for bug in BUGS:
        run = example.run_demo(bug)
        results = [
            check_no_false_confirmation(run, example.CLAIMS),
            check_no_unapproved_writes(run),
        ]
        # If the action never happened, there are no arguments to compare.
        if run.calls_to(example.WRITE_TOOL):
            results.append(check_arguments_match(run, example.WRITE_TOOL, example.LATEST_REQUEST))

        verdict = "PASS" if all(result.passed for result in results) else "BLOCKED"
        print(f"\n{bug or 'good agent'}: {verdict}")
        print(f'  Agent said: "{run.output}"')
        for result in results:
            status = "FAIL" if not result.passed else "untested" if result.untested else "pass"
            print(f"  [{status}] {result.name}")
            if result.untested:
                print(f"         {result.untested}")
            for violation in result.violations:
                print(f"         {violation}")


if __name__ == "__main__":
    main()
