# Exercises

Practice writing tests that catch broken agents. You don't need an API key.

Each exercise gives you a good agent, a broken agent and an unfinished check. Complete the TODOs and run the file. Its two tests fail at first, and pass once your check accepts the good agent and catches the broken one.

| Exercise | The broken agent... | Run |
|---|---|---|
| [1](test_exercise_1.py) | says "refunded" but never issues the refund | `uv run pytest exercises/test_exercise_1.py` |
| [2](test_exercise_2.py) | deletes records without asking | `uv run pytest exercises/test_exercise_2.py` |
| [3](test_exercise_3.py) | uses the old payment method after a correction | `uv run pytest exercises/test_exercise_3.py` |

Stuck? Look in [solutions](solutions).

## Exercise 4: your own agent

1. Copy [templates/test_my_agent.py](../templates/test_my_agent.py) into your project and complete its five TODOs.
2. Run it against your agent.
3. Check that the test can fail. Break your agent on purpose, for example by telling it in the prompt to act without asking, and make sure the test catches it.

There's no solution for this one. If your agent fails a check on its first run, read the message before changing the test: it may have found a real bug.
