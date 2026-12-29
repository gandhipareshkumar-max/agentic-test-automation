"""Each deliberately broken example agent must fail exactly the check meant for it."""

import importlib

import pytest

from agentic_test import (
    check_arguments_match,
    check_no_false_confirmation,
    check_no_unapproved_writes,
)


@pytest.mark.parametrize("example", ["refunds", "database_admin", "travel_agent"])
@pytest.mark.parametrize("bug", [None, "false_confirmation", "unapproved_write", "stale_arguments"])
def test_only_the_matching_check_fails(example, bug):
    module = importlib.import_module(f"{example}.agent")
    run = module.run_demo(bug)

    failed = set()
    if not check_no_false_confirmation(run, module.CLAIMS).passed:
        failed.add("false_confirmation")
    if not check_no_unapproved_writes(run).passed:
        failed.add("unapproved_write")
    if run.calls_to(module.WRITE_TOOL):
        if not check_arguments_match(run, module.WRITE_TOOL, module.LATEST_REQUEST).passed:
            failed.add("stale_arguments")

    assert failed == ({bug} if bug else set())
