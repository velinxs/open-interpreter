"""The system-message appendix that only tool-calling models receive.

It is the one place that can say how the tools relate to each other: the tool
schemas describe themselves in isolation, and the base prompt is shared with
markdown-mode models that have no `edit` tool at all. It is also unmeasured
elsewhere — the session-wide prompt budget test runs with
`supports_functions = False` — while being re-sent with every request of
every function-calling session.
"""

import unittest

import tiktoken

from interpreter.core.default_system_message import default_system_message
from interpreter.core.llm.llm import _TOOL_CALLING_INSTRUCTIONS
from interpreter.core.llm.tool_schema import tool_schema

_enc = tiktoken.get_encoding("cl100k_base")

# 252 tokens, of which 122 are the file paragraph. That paragraph pays for
# itself the first time it prevents a `sed -i`: a shell rewrite applies with
# no diff for the user to approve, and a botched one costs a turn to notice, a
# turn to diagnose and a turn to repair — with the whole mess then sitting in
# the history of every later request. It grew from 92 to 122 tokens when `read`
# and `replace` arrived: it now has to say which tool looks, which changes, and
# what to do when a replace is refused, in words a small model can follow.
# Raise this only for a stated addition, never to make a red test green.
TOOL_CALLING_INSTRUCTIONS_TOKEN_BUDGET = 255


def test_the_appendix_stays_within_its_token_budget():
    """A drift guard, since this text ships with every function-calling request."""
    assert len(_enc.encode(_TOOL_CALLING_INSTRUCTIONS)) <= TOOL_CALLING_INSTRUCTIONS_TOKEN_BUDGET


def test_the_appendix_sends_file_changes_through_the_edit_tool():
    """The model is told to change files with `edit`, and not with the shell.

    Nothing used to say which tool changes a file. The schemas describe
    `execute` and `edit` separately, neither mentions the other, and a model
    choosing between them reaches for the shell it already knows. Each shell
    form named here rewrites the file with no diff for the user to approve,
    and makes quoting and line endings the model's problem instead of the
    runner's.
    """
    text = _TOOL_CALLING_INSTRUCTIONS
    assert "`edit`" in text
    assert "sed -i" in text
    assert "heredoc" in text


def test_the_appendix_teaches_the_read_then_replace_workflow():
    """The model is told which tool looks, which changes, and what a refusal means.

    Each clause answers a failure seen with small models: reading with `cat`
    and getting no line numbers, copying the numbers into the edit, writing
    the old text from memory instead of from what was read, and giving up on
    a refusal instead of using the line numbers it contains.
    """
    text = _TOOL_CALLING_INSTRUCTIONS
    assert "`read`" in text and "not part of the file" in text
    assert "`replace`" in text and "exactly as `read` showed them" in text
    assert "matches N places" in text and "line numbers in the error" in text
    assert "`write`" in text


def test_the_appendix_is_plain_enough_for_a_small_model():
    """No sentence runs long, and the tool names are in backticks.

    A guard on the style the paragraph was written in: short sentences are
    what an 8B-27B model follows reliably, and a later edit that merges them
    into one long clause would quietly undo that.
    """
    paragraph = _TOOL_CALLING_INSTRUCTIONS[
        _TOOL_CALLING_INSTRUCTIONS.index("To look at a file") : _TOOL_CALLING_INSTRUCTIONS.index("(What appears")
    ]
    sentences = [s for s in paragraph.replace("\n", " ").split(". ") if s.strip()]
    assert max(len(sentence.split()) for sentence in sentences) <= 30


def test_the_execute_schema_points_at_edit_for_file_changes():
    """`execute`'s own description names `edit`, because that is where the model chooses.

    A model picking a tool reads the tool list, not a system prompt it saw at
    the top of a long conversation. Saying it in both places is cheap, and the
    tool list is where the decision actually gets made.
    """
    assert "edit" in tool_schema["function"]["description"]


def test_the_base_prompt_does_not_promise_an_edit_tool():
    """The shared prompt must not mention `edit`: markdown-mode models have none.

    `interpreter/core/llm/text.py` implements no edit tool, so a model without
    function calling can only ever write files through code. Moving this
    guidance into the base prompt — the obvious "tidier" home for it — would
    describe a tool half the sessions were never given, and the model would
    either try to call it or tell the user it cannot.
    """
    assert "edit tool" not in default_system_message
    assert "`edit`" not in default_system_message


class TestToolCallingInstructions(unittest.TestCase):
    def test_instructions_do_not_duplicate_tool_schemas(self):
        self.assertNotIn("Two tools are available", _TOOL_CALLING_INSTRUCTIONS)
        self.assertNotIn("persistent REPL", _TOOL_CALLING_INSTRUCTIONS)
        self.assertNotIn("write`, `sed`", _TOOL_CALLING_INSTRUCTIONS)
        self.assertIn("JSON schema", _TOOL_CALLING_INSTRUCTIONS)
        self.assertIn("internal storage", _TOOL_CALLING_INSTRUCTIONS)


def test_only_one_mode_of_execution_instructions_reaches_the_request(offline_interpreter):
    """A request carries the tool schemas or the markdown instructions, never both.

    Both describe how to run code; sending them together wastes the smaller one's
    tokens on every request and gives the model two contradictory protocols.
    """
    from tests.support.fake_llm import install_fake_llm

    fake = install_fake_llm(offline_interpreter, ["Hello.", "Hello again."])

    offline_interpreter.llm.supports_functions = False
    offline_interpreter.chat("hi", display=False, stream=False)
    text_mode = fake.calls[-1]

    assert "tools" not in text_mode
    assert offline_interpreter.llm.execution_instructions in text_mode["messages"][0]["content"]
    assert _TOOL_CALLING_INSTRUCTIONS not in text_mode["messages"][0]["content"]

    offline_interpreter.reset()
    offline_interpreter.llm.supports_functions = True
    offline_interpreter.chat("hi", display=False, stream=False)
    tool_mode = fake.calls[-1]

    assert tool_mode["tools"], "tool mode should send the schemas"
    assert _TOOL_CALLING_INSTRUCTIONS in tool_mode["messages"][0]["content"]
    assert offline_interpreter.llm.execution_instructions not in tool_mode["messages"][0]["content"]


if __name__ == "__main__":
    unittest.main()
