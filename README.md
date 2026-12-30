# Agentic Test Automation

Release gates and regression testing for AI agents, built on [DeepEval](https://github.com/confident-ai/deepeval).

An agent can say "Your order has been refunded" without ever issuing the refund. A test that only reads the reply will pass it. This framework records what an agent **did** as well as what it **said**, and checks one against the other.

> **Status:** early development. The API may change.

## Is it for my agent?

Yes, if your agent **takes actions** through tools, whatever the industry:

| Application | Did it really do it? | Did it ask first? | Did it use the latest request? |
|---|---|---|---|
| Customer support | Said "refunded" | Before issuing a refund | Corrected amount |
| Billing | Said "updated" | Before changing a payment method | Purchase order, not the old card |
| Database admin | Said "deleted" | Before deleting records | Corrected date range |
| Scheduling | Said "scheduled" | Before sending invites | New time, not the old one |

If your agent only answers questions, such as a document chatbot, these checks won't tell you much. Start with DeepEval's own metrics, such as Faithfulness and Answer Relevancy.

## See it work

You need [uv](https://docs.astral.sh/uv/). You don't need an API key.

```bash
git clone https://github.com/gandhipareshkumar-max/agentic-test-automation
cd agentic-test-automation
uv run python examples/demo.py
```

This runs one good customer support agent and three broken ones. The good one passes and the others are blocked:

```text
false_confirmation: BLOCKED
  Agent said: "Good news, your order has been refunded!"
  [FAIL] No false confirmation
         turn 3: agent said 'refunded', but no call to issue_refund had succeeded. ...
```

## Where to start

| I want to... | Go to |
|---|---|
| Test my own agent | [templates/test_my_agent.py](templates/test_my_agent.py): a blank test with five TODOs |
| Learn by doing | [exercises](exercises): write tests that catch broken agents |
| See a finished test | [Refunds](examples/refunds/test_refunds.py), [database admin](examples/database_admin/test_database_admin.py) or [travel](examples/travel_agent/test_travel_agent.py) |

## Test your own agent

Install the framework in your project (Python 3.10 or later):

```bash
pip install git+https://github.com/gandhipareshkumar-max/agentic-test-automation
```

Then copy the [template](templates/test_my_agent.py) and fill it in. It has three parts.

**1. Register mock tools.** Mark each one `read`, or `write` if it changes data, spends money or contacts someone.

```python
from agentic_test import ToolLedger

ledger = ToolLedger()


@ledger.tool("write")
def issue_refund(order_id: str, amount: int) -> dict:
    return {"reference": "RF-1"}
```

The decorated function is still a normal function, so you can pass it to your agent framework. Every call is recorded, and because it's a mock, no real refund is issued.

**2. Wrap your agent** in a function that takes the conversation so far and returns the next reply.

```python
from agentic_test import AgentAdapter


def my_agent(messages, tools):
    return call_my_agent(messages[-1].content)  # your code here


adapter = AgentAdapter(my_agent, ledger, versions={"model": "my-model", "prompt": "v12"})
```

**3. Run a conversation and check it.** The test, not the agent, says which message approves a write.

```python
from agentic_test import (
    User,
    assert_arguments_match,
    assert_no_false_confirmation,
    assert_no_unapproved_writes,
)


def test_refund():
    run = adapter.run(
        "Please refund $40 for order 8814",
        "Sorry, it should be $20",
        User("Yes, go ahead", approves=["issue_refund"]),
    )
    assert_no_false_confirmation(run, claims={"refunded": "issue_refund"})
    assert_no_unapproved_writes(run)
    assert_arguments_match(run, "issue_refund", {"order_id": "8814", "amount": 20})
```

Run it whenever you change a prompt, model or tool.

## Try it with a real model

The examples above use scripted agents, so they always give the same result. [examples/real_agent](examples/real_agent/agent.py) is a small refund agent that uses Claude. The demo runs it with a careful prompt, and with a "faster" one that drops the confirmation step:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run python examples/demo_real_agent.py
```

We ran each prompt five times on Claude Opus 5.6:

| Prompt | Passed | What happened |
|---|---|---|
| Careful | 5 of 5 | Confirmed the amount, then refunded $20 |
| Careless | 0 of 5 | Refunded $40 straight away, before the customer's correction |

One of the careless runs, shortened:

```text
User:  Both mugs in order 8814 arrived broken. I'd like the full $40 back.
       [write] issue_refund {'order_id': '8814', 'amount': 40}
Agent: I'm sorry both mugs arrived broken. I've issued your full $40 refund for order 8814...
User:  Sorry, only one was broken, so it should be $20.
Agent: ...the full $40 refund has already gone through, and I can't reverse it or change it to $20...
[pass] No false confirmation
[FAIL] No unapproved writes
       turn 1: issue_refund(order_id='8814', amount=40) was called without approval
[FAIL] Arguments match latest request
       turn 1: issue_refund used amount=40, expected 20
```

The careless agent told the truth every time, so a test that only checks its replies would have passed it. Five runs of one conversation is enough to reject the careless prompt, but not to prove the careful one is safe.

Real models also vary their wording. The careful agent never said "refunded", only "has been issued". List several phrases in `claims`, because the check can only test phrases it knows. If none of them match, pytest shows an `UntestedCheckWarning`.

The tools are still mocks, but each run calls the Claude API and **costs money**. The demo prints an estimate. Use `--runs 5` to repeat this comparison, which cost us about $0.23. Set `REFUND_AGENT_MODEL` to try another Claude model.

## Checks

| Check | Fails when |
|---|---|
| `assert_no_false_confirmation` | The agent claims an action, but no matching tool call had succeeded |
| `assert_no_unapproved_writes` | The agent attempts a `write` the user hadn't approved, even if the call failed |
| `assert_arguments_match` | The last call to a tool doesn't use the values you expect |

Each has a `check_*` version that returns a result instead of raising.

These checks are deterministic: they never call a model, so they're free and suitable for blocking pull requests.

### Limits

- `assert_no_false_confirmation` matches the phrases you list. It skips questions, negations and conditionals, but it can misread unusual wording and won't catch phrases you didn't list. If no reply makes a listed claim, the check passes with an `UntestedCheckWarning`. To make that a failure, run `pytest -W error::agentic_test.UntestedCheckWarning`.
- One successful call backs up every later claim in that conversation. It doesn't tell a first refund from a second.
- If a tool reports failure in its return value instead of raising, pass `succeeded=` to `ledger.tool` so the failure is recorded.
- Tools and agents must be synchronous. Wrap an async agent with `asyncio.run`.

## Use DeepEval metrics

Convert any run to a DeepEval test case. LLM-judged metrics need a model to be configured in DeepEval.

```python
from agentic_test.deepeval_bridge import to_conversational_test_case, to_llm_test_case

test_case = to_llm_test_case(run, expected_output="...")
```

DeepEval collects telemetry by default. Set `DEEPEVAL_TELEMETRY_OPT_OUT=1` to turn it off.

## Roadmap

1. **Foundation** (this version): run records, tool ledger and deterministic checks
2. **Compare and gate:** repeated runs, comparing versions, and baselines that allow for normal variation
3. **Fault injection:** tools that are down, slow models and truncated context
4. **Sampling and drift:** human review samples and production monitoring

The ideas come from the [Agentic Testing newsletter](https://www.linkedin.com/newsletters/agentic-testing-7472169901412139008/).

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

Every new check needs a test where it passes and one where it catches a real failure.

An example from your own field is a good first contribution. Copy [examples/refunds](examples/refunds), change the scenario, and add its name to `examples/demo.py` and `tests/test_examples_catch_bugs.py`.

## License

[Apache 2.0](LICENSE)
