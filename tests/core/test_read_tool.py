"""The `read` tool end to end: how a call is parsed, approved, run, declined and sent back.

The engine (tests/core/tools/test_read_file.py) is the easy half. What can go
wrong around it is policy and plumbing: a read slipping past an approval mode
that would have stopped `cat`, line numbers stored under the keys the stream
reads as block boundaries, a decline that leaves the loop waiting.
"""

import json
from types import SimpleNamespace

import pytest

import interpreter.terminal_interface.approval as approval
from interpreter.core import session
from interpreter.core.llm.read_call import read_call_message
from interpreter.core.llm.tool_dispatch import dispatch_function_call
from interpreter.core.llm.tool_schema import build_request_tools, read_tool_schema
from interpreter.core.llm.utils.convert_to_openai_messages import convert_to_openai_messages
from interpreter.core.run_read import run_pending_read
from interpreter.core.session import RUN, SKIP, drive
from interpreter.core.utils.execution_allowlist import should_require_execution_confirmation
from interpreter.core.utils.prompt_choice import NoInteractiveInput
from interpreter.terminal_interface.approval import NO_APPROVER_NOTICE, handle_confirmation

# --- turning a call into a stored message -----------------------------------


def test_a_good_call_becomes_a_read_message():
    """A path with a range is stored as an assistant `read` message the loop can run."""
    message, error = read_call_message({"path": "/tmp/a.py", "start": 3, "end": 9})

    assert error is None
    assert message == {"role": "assistant", "type": "read", "content": "/tmp/a.py", "line_start": 3, "line_end": 9}


def test_line_numbers_are_never_stored_under_the_stream_boundary_keys():
    """The message must not carry `start` or `end`: message_stream reads those as block flags.

    A chunk with `"start": 3` would be taken for the start of a new block, and
    `"end": 9` for its end, corrupting how the terminal draws everything after.
    """
    message, _ = read_call_message({"path": "/tmp/a.py", "start": 3, "end": 9})

    assert "start" not in message and "end" not in message


@pytest.mark.parametrize(
    "arguments",
    [{"path": "/tmp/a.py", "start": "3", "end": "9"}, {"path": "/tmp/a.py", "start": 3.0, "end": 9.0}],
)
def test_line_numbers_sent_as_strings_or_floats_are_accepted(arguments):
    """A model that quotes a number, or sends 3.0, still gets its read.

    Failing the call over this costs a whole turn and teaches the model nothing
    it needs to know.
    """
    message, error = read_call_message(arguments)

    assert error is None and (message["line_start"], message["line_end"]) == (3, 9)


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({}, "'path' is required"),
        ({"path": "a.py"}, "absolute path"),
        ({"path": 5}, "must be a string"),
        ({"path": "/tmp/a.py", "start": "ten"}, "'start' must be a whole number"),
        ({"path": "/tmp/a.py", "end": True}, "'end' must be a whole number"),
        ("not an object", "must be a JSON object"),
    ],
)
def test_bad_arguments_get_an_error_naming_the_fix(arguments, fragment):
    """Each way of getting the arguments wrong is answered with what to change."""
    message, error = read_call_message(arguments)

    assert message is None and fragment in error


def test_dispatch_turns_a_read_call_into_the_stored_message():
    """The tool-call dispatcher recognises `read` and does not call it unsupported."""
    llm = SimpleNamespace(interpreter=SimpleNamespace(_view_image_approval="n"))

    chunks = list(
        dispatch_function_call(
            llm,
            {"function_call": {"name": "read", "arguments": json.dumps({"path": "/tmp/a.py"})}},
            {"messages": []},
            "call_1",
            False,
            None,
        )
    )

    assert [c["type"] for c in chunks] == ["read"] and chunks[0]["content"] == "/tmp/a.py"


def test_a_malformed_read_call_comes_back_as_a_tool_response():
    """A bad read is answered like any bad tool call: the model reads the error and retries."""
    llm = SimpleNamespace(interpreter=SimpleNamespace(_view_image_approval="n"))

    chunks = list(
        dispatch_function_call(
            llm,
            {"function_call": {"name": "read", "arguments": json.dumps({"path": "relative.py"})}},
            {"messages": []},
            "call_1",
            False,
            None,
        )
    )

    responses = [c for c in chunks if c.get("role") == "tool"]
    assert len(responses) == 1 and "absolute path" in responses[0]["content"]


# --- what the model is offered and what it sees back ------------------------


def test_the_tool_is_offered_and_warns_that_line_numbers_are_not_file_text():
    """`read` is in the request, and its description says the numbers are not part of the file.

    Without that sentence a model copies `    41<TAB>x = 1` into an edit's
    SEARCH text, and the edit fails on text that was never in the file.
    """
    interpreter = SimpleNamespace(terminal=SimpleNamespace(languages=[]), llm=SimpleNamespace(supports_vision=False))

    names = [tool["function"]["name"] for tool in build_request_tools(interpreter)]

    assert "read" in names
    assert "not part of the file" in read_tool_schema["function"]["description"]
    assert read_tool_schema["function"]["parameters"]["required"] == ["path"]


def test_a_read_and_its_result_reach_the_provider_as_a_named_tool_exchange():
    """The model sees its own `read` call, then a result attributed to `read`.

    Attributing the result to `execute` (the default) would show the model a
    call it never made.
    """
    stub = SimpleNamespace(
        always_apply_user_message_template=False,
        user_message_template="{content}",
        code_output_sender="computer",
        code_output_template="{content}",
        empty_code_output_template="",
        debug=False,
    )
    messages = [
        {"role": "user", "type": "message", "content": "look at it"},
        {"role": "assistant", "type": "read", "content": "/tmp/a.py", "line_start": 2, "line_end": None},
        {"role": "computer", "type": "console", "format": "output", "content": "     2\tx = 1"},
    ]

    out = convert_to_openai_messages(messages, function_calling=True, interpreter=stub)

    call = next(m for m in out if m.get("function_call"))
    assert call["function_call"]["name"] == "read"
    assert json.loads(call["function_call"]["arguments"]) == {"path": "/tmp/a.py", "start": 2}
    assert out[-1]["role"] == "function" and out[-1]["name"] == "read"


# --- running it -------------------------------------------------------------


def _pending(path, **extra):
    return SimpleNamespace(
        debug=False,
        messages=[{"role": "assistant", "type": "read", "content": str(path), **extra}],
    )


def test_the_step_asks_first_then_yields_the_numbered_file(tmp_path):
    """Confirmation comes before the file is read, and the result is console output."""
    target = tmp_path / "a.txt"
    target.write_text("one\ntwo\n", encoding="utf-8")
    steps = run_pending_read(_pending(target), SimpleNamespace())

    confirmation = next(steps)
    assert confirmation["type"] == "confirmation" and confirmation["format"] == "read"
    assert confirmation["content"]["content"] == str(target)

    output = next(steps)
    assert output["format"] == "output" and output["content"] == "     1\tone\n     2\ttwo"
    assert next(steps)["format"] == "active_line"


def test_closing_at_the_confirmation_reads_nothing(tmp_path, monkeypatch):
    """If the user quits at the prompt the file is never read.

    The approval is only a gate if the read really waits behind it.
    """
    read_calls = []
    monkeypatch.setattr("interpreter.core.run_read.run_read", lambda *a: read_calls.append(a))
    steps = run_pending_read(_pending(tmp_path / "a.txt"), SimpleNamespace())
    next(steps)

    steps.close()

    assert read_calls == []


def test_an_unreadable_path_becomes_output_the_model_can_act_on(tmp_path):
    """A missing file is reported as the tool's result, not raised out of the loop."""
    steps = run_pending_read(_pending(tmp_path / "missing.txt"), SimpleNamespace())
    next(steps)

    assert "not found" in next(steps)["content"]


# --- approval policy: the same as `cat` -------------------------------------


def _chunk(path):
    return {
        "role": "computer",
        "type": "confirmation",
        "format": "read",
        "content": {"format": "read", "content": path},
    }


def _policy(mode, tmp_path, **extra):
    return SimpleNamespace(
        auto_run_mode=mode,
        auto_run_allowlist_file=str(tmp_path / "allow.yaml"),
        auto_run_denylist_file=str(tmp_path / "deny.yaml"),
        **extra,
    )


def test_a_read_asks_in_prompt_mode_and_not_in_yolo_mode(tmp_path):
    """The default mode asks before reading; `all` does not.

    Reading `~/.ssh/id_rsa` through a tool must not be easier than through
    `cat`, which `prompt` mode already stops for.
    """
    assert should_require_execution_confirmation(_policy("prompt", tmp_path), _chunk("/etc/hosts")) is True
    assert should_require_execution_confirmation(_policy("all", tmp_path), _chunk("/etc/hosts")) is False


def test_an_allowlist_rule_for_read_lets_that_one_path_through(tmp_path):
    """In allowlist mode only a matching `read` rule skips the prompt, and only for its own path."""
    rule = {"language": "read", "match": "exact", "pattern": "/etc/hosts"}
    policy = _policy("allowlist", tmp_path, auto_run_allowlist_rules=[rule])

    assert should_require_execution_confirmation(policy, _chunk("/etc/hosts")) is False
    assert should_require_execution_confirmation(policy, _chunk("/etc/shadow")) is True


def test_a_denylist_rule_for_read_stops_only_the_paths_it_names(tmp_path):
    """In denylist mode a read runs unless a rule catches its path, like any other command."""
    rule = {"language": "read", "match": "regex", "pattern": r"\.ssh/"}
    policy = _policy("denylist", tmp_path, auto_run_denylist_rules=[rule])

    assert should_require_execution_confirmation(policy, _chunk("/home/u/.ssh/id_rsa")) is True
    assert should_require_execution_confirmation(policy, _chunk("/home/u/notes.txt")) is False


# --- the terminal prompt ----------------------------------------------------


@pytest.fixture
def prompt(monkeypatch):
    """Script the y/n answer and record what was asked."""
    state = SimpleNamespace(response="y", asked=[])

    def _prompt_choice(text, choices):
        state.asked.append(text)
        if isinstance(state.response, Exception):
            raise state.response
        return state.response

    monkeypatch.setattr(approval, "prompt_choice", _prompt_choice)
    return state


def _terminal(messages=None):
    return SimpleNamespace(
        auto_run_mode="prompt",
        plain_text_display=True,
        messages=messages if messages is not None else [],
        auto_run_allowlist_file="/nonexistent",
        auto_run_denylist_file="/nonexistent",
    )


def test_the_prompt_names_the_file_and_range_and_offers_only_yes_or_no(prompt):
    """What is being approved is the path and range, so the prompt says both."""
    chunk = _chunk("/etc/hosts")
    chunk["content"].update(line_start=5, line_end=40)

    block, outcome = handle_confirmation(_terminal(), chunk, None)

    assert outcome == "continue"
    assert "/etc/hosts" in prompt.asked[0] and "lines 5-40" in prompt.asked[0]


def test_declining_a_read_ends_the_turn_with_its_own_notice(prompt):
    """A 'no' records that the user declined to read, and the turn stops."""
    prompt.response = "n"
    terminal = _terminal()

    _, outcome = handle_confirmation(terminal, _chunk("/etc/hosts"), None)

    assert outcome == "break"
    assert terminal.messages[-1]["content"] == "[User declined to read this file.]"


def test_with_nobody_to_ask_a_read_is_declined_not_run(prompt):
    """No terminal to answer means no read, with the notice that says nobody was asked."""
    prompt.response = NoInteractiveInput("prompt", ("y", "n"))
    terminal = _terminal()

    _, outcome = handle_confirmation(terminal, _chunk("/etc/hosts"), None)

    assert outcome == "break" and terminal.messages[-1]["content"] == NO_APPROVER_NOTICE


# --- the whole loop ---------------------------------------------------------


def _read_pending(interpreter, path):
    interpreter.messages = [
        {"role": "user", "type": "message", "content": "show me the file"},
        {"role": "assistant", "type": "read", "content": str(path), "line_start": None, "line_end": None},
    ]


def test_a_pending_read_runs_through_the_real_loop_and_the_model_is_called_again(offline_interpreter, tmp_path):
    """Approve a stored read: the file's numbered lines are recorded and the model gets its next turn.

    This is the path a real tool call takes after dispatch, so it covers the
    message type, the confirmation, the result and the re-prompt together.
    """
    target = tmp_path / "a.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")
    fake = offline_interpreter.script(["It has two lines."])
    offline_interpreter.auto_run = False
    _read_pending(offline_interpreter, target)

    chunks = list(drive(offline_interpreter, None, approve=lambda chunk: RUN))

    assert any(c.get("content") == "     1\talpha\n     2\tbeta" for c in chunks)
    assert offline_interpreter.messages[-1]["content"] == "It has two lines."
    assert len(fake.calls) == 1


def test_declining_a_read_in_a_headless_session_records_the_decline(offline_interpreter, tmp_path):
    """The server path: SKIP stores the read-specific notice and does not call the model."""
    target = tmp_path / "a.txt"
    target.write_text("secret\n", encoding="utf-8")
    fake = offline_interpreter.script(["should not be used"])
    offline_interpreter.auto_run = False
    _read_pending(offline_interpreter, target)

    chunks = list(drive(offline_interpreter, None, approve=lambda chunk: SKIP))

    assert not any("secret" in str(c.get("content")) for c in chunks if c.get("type") == "console")
    assert offline_interpreter.messages[-1]["content"] == session.READ_DECLINED_NOTICE
    assert fake.calls == []
