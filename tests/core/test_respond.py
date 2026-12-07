"""What respond() does when the loop cannot continue.

The budget handler is the case that bites hardest: it only runs once real money
has already been spent, so a defect in it is invisible until the worst moment.
"""

from types import SimpleNamespace
from unittest import mock

import litellm
import pytest

import interpreter.core.respond as respond_module
from interpreter.core.respond import respond


def _budget_exhausted_interpreter(max_budget):
    """An interpreter whose first LLM call reports the budget is already spent.

    max_budget is set on `llm`, which is where the real object carries it: the
    --max_budget flag (arguments.py) and the profile migrator both write
    interpreter.llm.max_budget, and OpenInterpreter.__init__ never defines a
    top-level one. A fake that carried it at the top level would mirror the bug
    instead of the product.
    """

    def _run(messages):
        raise litellm.exceptions.BudgetExceededError(current_cost=9.99, max_budget=max_budget)
        yield  # unreachable; makes _run a generator like the real llm.run

    return SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "hi"}],
        llm=SimpleNamespace(run=_run, max_budget=max_budget),
        display_message=mock.Mock(),
        _last_rendered_system_message=None,
        loop=False,
        loop_message=None,
        loop_breakers=[],
        verbose=False,
        debug=False,
    )


@pytest.fixture(autouse=True)
def _stub_system_message(monkeypatch):
    """The system message is assembled from the whole product; not under test here."""
    monkeypatch.setattr(respond_module, "assemble_system_message", lambda interpreter: "SYSTEM")


def test_the_budget_message_reports_the_limit_that_was_set():
    """Hitting the budget shows the configured limit instead of crashing.

    max_budget lives on interpreter.llm, but the handler read
    interpreter.max_budget. Building the message therefore raised AttributeError
    from inside the except block -- so the moment the budget was actually
    reached, the user got a traceback instead of the explanation, and because
    litellm._current_cost is process-global every later chat() in the process
    failed the same way until the budget was raised.
    """
    interpreter = _budget_exhausted_interpreter(max_budget=1.25)

    list(respond(interpreter))

    interpreter.display_message.assert_called()
    shown = "\n".join(str(call.args[0]) for call in interpreter.display_message.call_args_list)
    assert "Max budget exceeded" in shown
    assert "1.25" in shown, shown


# --- provider errors --------------------------------------------------------


def _failing_interpreter(error, prompter):
    """An interpreter whose every LLM call raises `error`; counts the attempts."""
    attempts = []

    def _run(messages):
        attempts.append(1)
        raise error
        yield  # unreachable; makes _run a generator like the real llm.run

    interpreter = SimpleNamespace(
        messages=[{"role": "user", "type": "message", "content": "hi"}],
        llm=SimpleNamespace(run=_run, max_budget=None, model="x", api_key=None),
        display_message=mock.Mock(),
        prompter=prompter,
        offline=True,
        os=False,
        _last_rendered_system_message=None,
        loop=False,
        loop_message=None,
        loop_breakers=[],
        verbose=False,
        debug=False,
    )
    return interpreter, attempts


def _unavailable():
    return litellm.exceptions.ServiceUnavailableError(
        message="503 service temporarily unavailable", llm_provider="x", model="x"
    )


def _nobody_to_ask(*args, **kwargs):
    raise respond_module.NoInteractiveInput("prompt", ("y", "a", "n"))


def test_a_temporary_provider_error_is_retried_a_bounded_number_of_times(monkeypatch, capsys):
    """"Try again later" is retried with growing waits, then stops being automatic.

    It used to be retried every two seconds forever. With nobody watching, the
    session never ended and never reported anything, and a rate-limited key
    was hit thirty times a minute.
    """
    waits = []
    monkeypatch.setattr(respond_module.time, "sleep", waits.append)
    interpreter, attempts = _failing_interpreter(_unavailable(), _nobody_to_ask)

    with pytest.raises(litellm.exceptions.ServiceUnavailableError):
        list(respond(interpreter))

    assert len(attempts) == respond_module.MAX_TEMPORARY_RETRIES + 1
    assert waits == [2, 4, 8, 16, 30, 30]


def test_with_nobody_to_ask_a_provider_error_is_raised_not_swallowed(monkeypatch, capsys):
    """A headless turn that could not reach the model fails loudly.

    The handler printed an error panel and returned, which ended the turn as if
    it had succeeded. A server or sub-agent caller saw an empty reply and no
    exception.
    """
    monkeypatch.setattr(respond_module.time, "sleep", lambda seconds: None)
    error = litellm.exceptions.BadRequestError(message="model rejected the request", llm_provider="x", model="x")
    interpreter, attempts = _failing_interpreter(error, _nobody_to_ask)

    with pytest.raises(litellm.exceptions.BadRequestError):
        list(respond(interpreter))

    assert len(attempts) == 1, "a non-temporary error must not be retried on its own"


def test_a_person_can_still_stop_after_a_provider_error(monkeypatch, capsys):
    """Answering "n" at the retry prompt ends the turn quietly and flags that it was stopped."""
    monkeypatch.setattr(respond_module.time, "sleep", lambda seconds: None)
    error = litellm.exceptions.BadRequestError(message="model rejected the request", llm_provider="x", model="x")
    interpreter, attempts = _failing_interpreter(error, lambda prompt, choices: "n")

    list(respond(interpreter))

    assert len(attempts) == 1
    assert interpreter._stopped_retrying is True
