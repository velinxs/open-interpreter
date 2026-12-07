"""Reading and editing files as Python actions, for models that act through code blocks.

A model without tool calling has no `read` or `edit` tool, only the kernel.
These tests cover the path it actually takes: the instruction it is given, and
the real kernel running `toolbox.files.*` and printing something it can use.
"""

import tiktoken

from interpreter.core.llm.llm import _TOOL_CALLING_INSTRUCTIONS
from interpreter.core.llm.text import FILE_ACTION_INSTRUCTIONS

_enc = tiktoken.get_encoding("cl100k_base")


def _system_prompt(interpreter, **settings):
    fake = interpreter.script(["Hello."])
    for name, value in settings.items():
        setattr(interpreter.toolbox, name, value)
    interpreter.chat("hi", display=False)
    return fake.calls[0]["messages"][0]["content"]


def test_a_text_mode_model_is_told_to_read_and_edit_through_the_toolbox(offline_interpreter):
    """With the toolbox in the kernel, the prompt names the three file calls.

    Nothing used to tell a code-block model how to change a file, so it wrote a
    heredoc or `sed -i`: no check that the text it replaced was the text that
    was there, and no line numbers to say where anything is.
    """
    prompt = _system_prompt(offline_interpreter, import_toolbox_api=True)

    for call in ("toolbox.files.read(path)", "toolbox.files.edit(path, old_text, new_text)", "toolbox.files.write("):
        assert call in prompt
    assert "sed -i" in prompt and "not part of the file" in prompt


def test_the_file_instructions_are_left_out_when_the_toolbox_is_not_there(offline_interpreter):
    """Without the toolbox in the kernel the calls do not exist, so they are not advertised."""
    prompt = _system_prompt(offline_interpreter, import_toolbox_api=False)

    assert "toolbox.files" not in prompt


def test_the_file_instructions_are_cheap_and_never_sent_with_the_tool_version(offline_interpreter):
    """About a hundred tokens, and not combined with the tool-calling paragraph.

    Measured at 106. The two paragraphs say the same thing for two ways of
    working. Sending both would tell a model to use a tool it does not have,
    or pay twice.
    """
    assert len(_enc.encode(FILE_ACTION_INSTRUCTIONS)) <= 110
    prompt = _system_prompt(offline_interpreter, import_toolbox_api=True)

    assert _TOOL_CALLING_INSTRUCTIONS not in prompt


def test_the_kernel_reads_a_file_with_numbers_and_no_escapes(offline_interpreter, tmp_path):
    """`toolbox.files.read(...)` as the last line of a block prints clean numbered lines.

    This runs in the real kernel, because that is where the REPL echo happens:
    a plain string would be shown as one quoted line full of `\\n` and `\\t`.
    """
    target = tmp_path / "app.py"
    target.write_text("def f():\n    return 1\n")
    offline_interpreter.toolbox.import_toolbox_api = True

    chunks = offline_interpreter.terminal.run("python", f"toolbox.files.read({str(target)!r})")
    output = "".join(str(c.get("content", "")) for c in chunks if c.get("format") == "output")

    assert "     1\tdef f():\n     2\t    return 1" in output
    assert "\\n" not in output.split("[Python REPL State")[0]


def test_the_kernel_edits_a_file_and_reports_the_new_lines(offline_interpreter, tmp_path):
    """An edit made from a code block changes the file and echoes the changed line, numbered."""
    target = tmp_path / "app.py"
    target.write_text("def f():\n    return 1\n")
    offline_interpreter.toolbox.import_toolbox_api = True

    code = f"toolbox.files.edit({str(target)!r}, '    return 1', '    return 2')"
    chunks = offline_interpreter.terminal.run("python", code)
    output = "".join(str(c.get("content", "")) for c in chunks if c.get("format") == "output")

    assert target.read_text() == "def f():\n    return 2\n"
    assert "     2\t    return 2" in output


def test_a_refused_edit_reaches_the_model_with_its_line_numbers(offline_interpreter, tmp_path):
    """An ambiguous edit raises in the kernel, and the traceback carries the lines to choose between."""
    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 2\nx = 1\n")
    offline_interpreter.toolbox.import_toolbox_api = True

    chunks = offline_interpreter.terminal.run("python", f"toolbox.files.edit({str(target)!r}, 'x = 1', 'x = 9')")
    output = "".join(str(c.get("content", "")) for c in chunks if c.get("format") == "output")

    assert "matches 2 places" in output and "lines 1, 3" in output
    assert target.read_text() == "x = 1\ny = 2\nx = 1\n"
