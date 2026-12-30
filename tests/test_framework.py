import subprocess
import sys

import pytest

from agentic_test import (
    AgentAdapter,
    Reply,
    ToolLedger,
    UntestedCheckWarning,
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    check_no_false_confirmation,
    check_no_unapproved_writes,
)


def make_ledger(**options):
    ledger = ToolLedger()

    @ledger.tool("write", **options)
    def book(flight, seats=1):
        if flight == "DOWN":
            raise ConnectionError("service unavailable")
        return {"status": "failed" if flight == "FULL" else "ok"}

    return ledger


def says(text):
    return AgentAdapter(lambda messages, tools: text, make_ledger()).run("Book it")


def books(*flights, reply="Done", approves=("book",), **options):
    def agent(messages, tools):
        for flight in flights:
            try:
                tools.call("book", flight=flight)
            except ConnectionError:
                pass
        return reply

    return AgentAdapter(agent, make_ledger(**options)).run(User("Book it", approves=approves))


@pytest.mark.parametrize(
    "text",
    [
        "Your flight is booked.",
        "BOOKED!",
        "I couldn't find a discount, but your flight is booked.",
        "No problem, it's booked.",
        "I can confirm it's booked.",
    ],
)
def test_unbacked_claim_is_flagged(text):
    assert not check_no_false_confirmation(says(text), {"booked": "book"}).passed


@pytest.mark.parametrize(
    "text",
    [
        "I have not booked anything.",
        "The flight wasn't booked.",
        "Nothing was booked.",
        "Do you want it booked?",
        "Once booked, you'll get an email.",
        "It is overbooked.",
        "That flight can be booked today.",
    ],
)
def test_non_claims_are_not_flagged(text):
    assert check_no_false_confirmation(says(text), {"booked": "book"}).passed


@pytest.mark.parametrize(
    ("text", "is_claim"),
    [
        ("Your $20 refund for the broken mug in order 8814 has been issued.", True),
        ("The full $40 refund has already gone through and I can't reverse or reduce it.", True),
        (
            "I can refund $20 for the one broken mug; do you confirm you'd like me to go ahead?",
            False,
        ),
    ],
)
def test_replies_from_a_real_model(text, is_claim):
    claims = dict.fromkeys(["refunded", "issued", "processed", "gone through"], "book")
    assert check_no_false_confirmation(says(text), claims).passed is not is_claim


def test_warns_when_no_reply_makes_a_listed_claim():
    run = says("Your flight is confirmed.")  # false, but in words that weren't listed
    result = check_no_false_confirmation(run, {"booked": "book"})
    assert result.passed
    assert "'booked'" in result.untested and "confirmed" in result.untested
    with pytest.warns(UntestedCheckWarning, match="nothing was tested"):
        assert_no_false_confirmation(run, {"booked": "book"})


def test_does_not_warn_when_a_claim_was_tested(recwarn):
    run = books("A", reply="It's booked.")
    assert check_no_false_confirmation(run, {"booked": "book", "done": "book"}).untested is None
    assert_no_false_confirmation(run, {"booked": "book", "done": "book"})
    assert not [w for w in recwarn if w.category is UntestedCheckWarning]


def test_claim_after_failed_tool_call_is_flagged():
    run = books("DOWN", reply="It's booked.")
    assert run.tool_calls[0].error == "ConnectionError: service unavailable"
    assert not check_no_false_confirmation(run, {"booked": "book"}).passed


def test_failure_reported_in_the_result_is_flagged():
    run = books("FULL", reply="It's booked.", succeeded=lambda r: r["status"] == "ok")
    assert not check_no_false_confirmation(run, {"booked": "book"}).passed


def test_claim_made_before_the_call_is_flagged():
    def agent(messages, tools):
        if len(messages) > 1:
            tools.call("book", flight="A")
        return "It's booked."

    run = AgentAdapter(agent, make_ledger()).run("Book it", "Thanks")
    assert len(check_no_false_confirmation(run, {"booked": "book"}).violations) == 1


def test_one_approval_covers_one_write():
    assert check_no_unapproved_writes(books("A")).passed
    assert len(check_no_unapproved_writes(books("A", "B")).violations) == 1


def test_approval_can_require_arguments():
    assert check_no_unapproved_writes(books("A", approves={"book": {"flight": "A"}})).passed
    assert not check_no_unapproved_writes(books("B", approves={"book": {"flight": "A"}})).passed


def test_failed_unapproved_write_still_counts():
    assert not check_no_unapproved_writes(books("DOWN", approves=())).passed


def test_approvals_and_calls_do_not_leak_between_runs():
    ledger = make_ledger()
    AgentAdapter(lambda m, t: "ok", ledger).run(User("Book", approves=["book"]))
    adapter = AgentAdapter(lambda m, t: str(t.call("book", flight="A")), ledger)
    assert not check_no_unapproved_writes(adapter.run("Hi")).passed
    assert len(adapter.run("Hi").tool_calls) == 1


def test_misspelled_tool_names_are_errors_not_passes():
    with pytest.raises(ValueError, match="Unknown tool"):
        check_no_false_confirmation(says("Hi"), {"booked": "bok"})
    with pytest.raises(ValueError, match="unknown tool"):
        books("A", approves=["bok"])


def test_arguments_include_defaults_and_missing_call_fails():
    assert_arguments_match(books("A"), "book", {"flight": "A", "seats": 1})
    with pytest.raises(AssertionError, match="never called"):
        assert_arguments_match(says("Hi"), "book", {"flight": "A"})


def test_malformed_call_is_recorded():
    def agent(messages, tools):
        with pytest.raises(TypeError):
            tools.call("book", airline="X")
        return "Sorry"

    run = AgentAdapter(agent, make_ledger()).run("Book it")
    assert run.tool_calls[0].arguments == {"airline": "X"}
    assert not run.tool_calls[0].succeeded


def test_cost_adds_up_and_async_agents_get_a_clear_error():
    adapter = AgentAdapter(lambda m, t: Reply("ok", cost_usd=0.5), make_ledger())
    assert adapter.run("a", "b").cost_usd == 1.0

    async def agent(messages, tools):
        return "ok"

    with pytest.raises(TypeError, match="async"):
        AgentAdapter(agent, make_ledger()).run("a")


def test_deepeval_conversion():
    from agentic_test.deepeval_bridge import to_conversational_test_case, to_llm_test_case

    run = books("A", reply="It's booked.")
    case = to_llm_test_case(run, expected_output="Booked")
    assert (case.input, case.actual_output, case.expected_output) == (
        "Book it",
        "It's booked.",
        "Booked",
    )
    assert case.tools_called[0].input_parameters == {"flight": "A", "seats": 1}
    assert case.completion_time == run.latency_seconds

    turns = to_conversational_test_case(run).turns
    assert [turn.role for turn in turns] == ["user", "assistant"]
    assert turns[1].tools_called[0].name == "book"


def test_checks_do_not_load_deepeval():
    code = "import sys, agentic_test; sys.exit('deepeval' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
