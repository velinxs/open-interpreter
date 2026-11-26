"""The `read` engine: numbered lines out, an instruction for the next piece, and refusals that say why.

The point of numbering is that the model can quote a line, ask for the lines
after it, and tell two matching lines apart when it edits. So the tests pin the
exact format, that a long file continues cleanly, and that the numbers here
agree with the ones `replace` quotes in its errors.
"""

import pytest

from interpreter.core.tools.read_file import DEFAULT_LINES, MAX_LINE_CHARS, MAX_LINES, run_read
from interpreter.core.tools.replace import ReplaceError, run_replace


def make(tmp_path, text, name="f.txt"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return str(path)


def many(count):
    return "".join(f"line {n}\n" for n in range(1, count + 1))


def test_lines_come_back_with_their_numbers_in_a_fixed_format(tmp_path):
    """Each line is a right-aligned number, a tab, then the line exactly as it is.

    The tab keeps the number unambiguous from the line's own leading spaces,
    which matter in Python and YAML.
    """
    path = make(tmp_path, "alpha\n    beta\n")

    assert run_read(path) == "     1\talpha\n     2\t    beta"


def test_the_final_newline_does_not_add_a_phantom_line(tmp_path):
    """A file ending in a newline has the lines it shows, and no empty extra one.

    Without this, every file would appear to end with a blank numbered line
    that is not there, and `replace` would disagree about the line count.
    """
    with_newline = run_read(make(tmp_path, "a\nb\n", "x"))
    without_newline = run_read(make(tmp_path, "a\nb", "y"))

    assert with_newline == without_newline == "     1\ta\n     2\tb"


def test_crlf_files_do_not_show_carriage_returns(tmp_path):
    """A Windows file reads as clean lines; the \\r is a line ending, not text."""
    assert run_read(make(tmp_path, b"a\r\nb\r\n")) == "     1\ta\n     2\tb"


def test_start_and_end_select_an_inclusive_range(tmp_path):
    """`start` and `end` are both inclusive and 1-based, the numbers shown on screen."""
    result = run_read(make(tmp_path, many(10)), start=3, end=5)

    assert result.splitlines()[0] == "     3\tline 3" and result.splitlines()[-1].startswith("[lines 3-5 of 10")
    assert "     5\tline 5" in result and "line 6" not in result


def test_a_long_file_stops_at_the_default_and_says_how_to_continue(tmp_path):
    """The default is a bounded piece, and the reply gives the exact call for the next one.

    A model with a small context should not receive 5,000 lines by accident,
    and should not have to work out the next range itself.
    """
    result = run_read(make(tmp_path, many(DEFAULT_LINES + 50)))

    assert f"{DEFAULT_LINES:>6}\tline {DEFAULT_LINES}" in result
    assert f"line {DEFAULT_LINES + 1}\n" not in result
    assert f"of {DEFAULT_LINES + 50}. For more, read again with start={DEFAULT_LINES + 1}." in result


def test_an_end_past_the_file_is_clamped_with_no_continuation_note(tmp_path):
    """Asking for more lines than exist just returns the rest; nothing is left to continue."""
    result = run_read(make(tmp_path, many(3)), start=2, end=500)

    assert result == "     2\tline 2\n     3\tline 3"


def test_one_call_never_returns_more_than_the_hard_cap(tmp_path):
    """Even an explicit huge range is cut at MAX_LINES, with the continuation note."""
    result = run_read(make(tmp_path, many(MAX_LINES + 500)), start=1, end=100000)

    assert f"{MAX_LINES:>6}\tline {MAX_LINES}" in result
    assert f"start={MAX_LINES + 1}" in result


def test_a_very_long_line_is_clipped(tmp_path):
    """A minified bundle is one line of megabytes; it must not flood the context as a single 'line'."""
    result = run_read(make(tmp_path, "x" * (MAX_LINE_CHARS + 500) + "\nshort\n"))

    assert "...[500 more characters]" in result and result.endswith("short")


def test_an_empty_file_says_so(tmp_path):
    """No output at all would look like the tool failed, so an empty file is named."""
    assert run_read(make(tmp_path, "")) == "(empty file)"


def test_invalid_utf8_is_shown_rather_than_crashing(tmp_path):
    """A text file with a stray byte still reads; the bad byte becomes a replacement character."""
    assert run_read(make(tmp_path, b"caf\xe9\nok\n")) == "     1\tcaf�\n     2\tok"


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"start": 0}, "counts from 1"),
        ({"start": 5, "end": 2}, "before 'start'"),
        ({"start": 99}, "has 3 lines"),
    ],
)
def test_bad_ranges_say_what_to_fix(tmp_path, kwargs, fragment):
    """Each impossible range gets an error naming the problem and, where useful, the line count."""
    with pytest.raises(ValueError, match=fragment):
        run_read(make(tmp_path, many(3)), **kwargs)


def test_a_binary_file_is_refused_with_a_pointer_to_execute(tmp_path):
    """NUL bytes mean binary; dumping them as numbered 'lines' would be noise."""
    with pytest.raises(ValueError, match="binary file"):
        run_read(make(tmp_path, b"\x00\x01\x02"))


def test_a_directory_a_missing_file_and_a_relative_path_are_each_refused(tmp_path):
    """The three wrong kinds of path each get their own message, not a traceback."""
    with pytest.raises(ValueError, match="is a directory"):
        run_read(str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not found"):
        run_read(str(tmp_path / "nope.txt"))
    with pytest.raises(ValueError, match="absolute path"):
        run_read("relative.txt")


def test_the_numbers_here_are_the_numbers_replace_quotes(tmp_path):
    """`read` and `replace` agree on which line is which.

    The model copies a line number out of one tool's reply and reasons about it
    in the other's. If they counted differently (say, one split on form feeds),
    an edit would be aimed one line off.
    """
    path = make(tmp_path, "a\nb\ntarget\nc\ntarget\n")
    read_lines = {line.split("\t")[1]: line.split("\t")[0].strip() for line in run_read(path).splitlines()[:3]}

    with pytest.raises(ReplaceError) as caught:
        run_replace(path, "<<<<<<< SEARCH\ntarget\n=======\nx\n>>>>>>> REPLACE\n")

    assert read_lines["target"] in str(caught.value).split("lines ")[1].split(")")[0].split(", ")
