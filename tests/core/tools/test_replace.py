"""The `replace` edit language: exact text in, exact text out, or an error that says why.

The other edit languages need a binary or a diff the model can get wrong. This
one has a single rule (the SEARCH text occurs exactly once) and its value is in
what happens when that rule is broken: nothing is written, and the error says
where the text really is. Most tests here assert the file is unchanged after a
failure, because a half-applied edit is worse than a refused one.
"""

import os
import stat

import pytest

from interpreter.core.llm.tool_schema import edit_tool_schema
from interpreter.core.tools.file_edit import EDIT_LANGUAGES, dry_run_edit, run_edit
from interpreter.core.tools.replace import (
    DIVIDER,
    REPLACE_MARK,
    SEARCH_MARK,
    ReplaceError,
    dry_run_replace,
    parse_blocks,
    run_replace,
)


def block(search, replace):
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("import os\n\ndef run():\n    timeout = 30\n    return timeout\n", encoding="utf-8")
    return path


# --- parsing ----------------------------------------------------------------


def test_one_block_is_parsed_into_search_and_replace_text():
    """The markers delimit the text; the lines between them are taken verbatim.

    Verbatim includes leading whitespace, which is the whole difference between
    two Python statements.
    """
    assert parse_blocks(block("  a\n  b", "  c")) == [("  a\n  b", "  c")]


def test_several_blocks_are_parsed_in_order():
    """One call may carry several blocks, and they keep the order they were written in."""
    assert parse_blocks(block("a", "b") + block("c", "d")) == [("a", "b"), ("c", "d")]


@pytest.mark.parametrize(
    "code, fragment",
    [
        ("just some text", "outside a block"),
        ("<<<<<<< SEARCH\nold\n", "not closed"),
        ("<<<<<<< SEARCH\nold\n=======\nnew\n", "not closed"),
        ("", "no block"),
        ("<<<<<<< SEARCH\na\n<<<<<<< SEARCH\n", "before the `=======`"),
    ],
)
def test_malformed_blocks_say_what_is_missing(code, fragment):
    """Each way of writing the block wrongly gets an error naming the missing piece.

    A small model that wrote the format almost right needs to be told which
    marker it left out, not just that parsing failed.
    """
    with pytest.raises(ReplaceError, match=fragment):
        parse_blocks(code)


# --- the happy path ---------------------------------------------------------


def test_a_unique_match_is_replaced_and_nothing_else_changes(source):
    """The edit lands, every other byte of the file is untouched.

    The reply is what the model sees next, so it carries the changed line with
    its number: confirmation without a second tool call.
    """
    result = run_replace(str(source), block("    timeout = 30", "    timeout = 60"))

    assert source.read_text(encoding="utf-8") == "import os\n\ndef run():\n    timeout = 60\n    return timeout\n"
    assert "Replaced 1 block" in result
    assert "     4\t    timeout = 60" in result


def test_the_reply_quotes_the_new_lines_with_numbers_around_the_change(source):
    """Context lines come from the file as it is now, numbered as in the file.

    If the numbers were from before the edit, the model's next edit in the same
    file would be aimed at lines that have since moved.
    """
    result = run_replace(str(source), block("    timeout = 30", "    timeout = 60\n    retries = 3"))

    assert "lines 4-5 now" in result
    assert "     2\t" in result and "     6\t    return timeout" in result


def test_text_with_non_ascii_characters_matches(tmp_path):
    """A SEARCH containing an accented letter or an em dash matches like any other text.

    This is the case `patch` fails on: a hunk whose context or removal line has
    a non-ASCII character is rejected even against a byte-identical file. Prose
    is full of them, so this engine must not share the weakness.
    """
    path = tmp_path / "essay.md"
    path.write_text("The béta — release\nsecond line\n", encoding="utf-8")

    run_replace(str(path), block("The béta — release", "The final — release"))

    assert path.read_text(encoding="utf-8") == "The final — release\nsecond line\n"


def test_a_file_without_a_trailing_newline_keeps_none(tmp_path):
    """The final newline is not added or removed: it is part of the file, not of the edit."""
    path = tmp_path / "x.txt"
    path.write_bytes(b"one\ntwo")

    run_replace(str(path), block("two", "three"))

    assert path.read_bytes() == b"one\nthree"


def test_crlf_files_stay_crlf(tmp_path):
    """A Windows file is edited with the model's LF text and written back with CRLF.

    The model cannot see line endings and should not have to. Normalising the
    whole file to LF would turn a one-line edit into a diff of every line.
    """
    path = tmp_path / "win.txt"
    path.write_bytes(b"one\r\ntwo\r\nthree\r\n")

    run_replace(str(path), block("one\ntwo", "uno\ndos"))

    assert path.read_bytes() == b"uno\r\ndos\r\nthree\r\n"


def test_a_file_with_mixed_line_endings_is_refused(tmp_path):
    """Mixed endings are an error because a multi-line match could silently miss.

    Matching across an LF/CRLF boundary would look fine for some blocks and
    fail for others, so the honest answer is to stop and say why.
    """
    path = tmp_path / "mixed.txt"
    path.write_bytes(b"one\r\ntwo\nthree\r\n")

    with pytest.raises(ReplaceError, match="mixes CRLF and LF"):
        run_replace(str(path), block("one", "uno"))

    assert path.read_bytes() == b"one\r\ntwo\nthree\r\n"


# --- deleting ---------------------------------------------------------------


def test_an_empty_replace_removes_the_lines_not_just_their_text(tmp_path):
    """Deleting a line leaves no blank line behind.

    A plain string replace of "b" with nothing leaves "a\\n\\nc". Removing
    whole lines is what "delete these lines" means, so the newline goes too.
    """
    path = tmp_path / "x.txt"
    path.write_text("a\nb\nc\n", encoding="utf-8")

    run_replace(str(path), "<<<<<<< SEARCH\nb\n=======\n>>>>>>> REPLACE\n")

    assert path.read_text(encoding="utf-8") == "a\nc\n"


def test_deleting_the_last_line_takes_the_newline_before_it(tmp_path):
    """The last lines of a file are deleted without leaving a dangling blank line."""
    path = tmp_path / "x.txt"
    path.write_text("a\nb\nc", encoding="utf-8")

    run_replace(str(path), "<<<<<<< SEARCH\nc\n=======\n>>>>>>> REPLACE\n")

    assert path.read_text(encoding="utf-8") == "a\nb"


def test_deleting_part_of_a_line_leaves_the_rest_of_it(tmp_path):
    """Only a span that covers whole lines takes the newline; a fragment does not."""
    path = tmp_path / "x.txt"
    path.write_text("keep this and drop that\n", encoding="utf-8")

    run_replace(str(path), "<<<<<<< SEARCH\n and drop that\n=======\n>>>>>>> REPLACE\n")

    assert path.read_text(encoding="utf-8") == "keep this\n"


# --- refusing, and saying where the text is ---------------------------------


def test_text_that_occurs_twice_is_refused_with_both_line_numbers(source):
    """An ambiguous SEARCH changes nothing and lists every place it matches.

    Replacing the first match would be a guess; replacing all of them would be
    a different edit than the one asked for. The line numbers tell the model
    which neighbouring lines to add.
    """
    original = source.read_bytes()

    with pytest.raises(ReplaceError) as caught:
        run_replace(str(source), block("timeout", "limit"))

    message = str(caught.value)
    assert "matches 2 places" in message and "lines 4, 5" in message
    assert source.read_bytes() == original


def test_text_that_is_absent_is_refused_and_the_file_is_untouched(source):
    """A SEARCH that is not in the file is an error, never a silent success.

    The old `files.edit` rewrote the file unchanged and returned normally when
    it found nothing, so the model believed the edit had been made.
    """
    original = source.read_bytes()

    with pytest.raises(ReplaceError, match="was not found"):
        run_replace(str(source), block("completely different", "x"))

    assert source.read_bytes() == original


def test_a_whitespace_only_miss_is_named_with_the_real_line(source):
    """When only indentation differs, the error says so and quotes the line as it is.

    This is the commonest way to miss, and 'spaces or tabs differ' plus the
    exact line saves the model several rounds of guessing.
    """
    with pytest.raises(ReplaceError) as caught:
        # Six spaces where the file has four: not a substring of the real line, so a true miss.
        run_replace(str(source), block("      timeout = 30", "x"))

    message = str(caught.value)
    assert "at line 4" in message and "spaces or tabs differ" in message
    assert "     4\t    timeout = 30" in message


def test_a_near_miss_points_at_the_closest_text(source):
    """A SEARCH that is nearly right quotes the nearest lines, numbered."""
    with pytest.raises(ReplaceError) as caught:
        run_replace(str(source), block("    timeout = 31", "x"))

    assert "closest text is at line 4" in str(caught.value)


def test_identical_search_and_replace_is_refused(source):
    """Replacing text with itself is an error: it changes nothing and signals a confused model."""
    with pytest.raises(ReplaceError, match="same text"):
        run_replace(str(source), block("import os", "import os"))


def test_an_empty_search_is_refused_and_points_at_write(source):
    """An empty SEARCH would match everywhere; the error names the tool for new files."""
    with pytest.raises(ReplaceError, match="use `write`"):
        run_replace(str(source), block("", "x"))


# --- several blocks are one edit --------------------------------------------


def test_every_block_is_applied(source):
    """Blocks are located in the original file and all applied, in file order."""
    run_replace(
        str(source),
        block("import os", "import sys") + block("    return timeout", "    return timeout + 1"),
    )

    assert source.read_text(encoding="utf-8") == (
        "import sys\n\ndef run():\n    timeout = 30\n    return timeout + 1\n"
    )


def test_if_one_block_fails_none_are_applied(source):
    """A good first block is not written when the second one cannot be placed.

    A half-applied edit leaves the file in a state neither the model nor the
    user asked for, and the error would then be about a block that was fine.
    """
    original = source.read_bytes()

    with pytest.raises(ReplaceError, match="block 2"):
        run_replace(str(source), block("import os", "import sys") + block("not in the file", "x"))

    assert source.read_bytes() == original


def test_overlapping_blocks_are_refused(source):
    """Two blocks that cover the same text cannot both be applied, so neither is."""
    original = source.read_bytes()

    with pytest.raises(ReplaceError, match="overlap"):
        run_replace(
            str(source),
            block("    timeout = 30\n    return timeout", "x") + block("    return timeout", "y"),
        )

    assert source.read_bytes() == original


# --- the file system --------------------------------------------------------


def test_a_binary_file_is_refused_untouched(tmp_path):
    """Bytes that are not UTF-8 are not edited as text; the error names `poke`."""
    path = tmp_path / "data.bin"
    path.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(ReplaceError, match="not UTF-8"):
        run_replace(str(path), block("a", "b"))

    assert path.read_bytes() == b"\xff\xfe\x00\x01"


def test_the_file_mode_survives_the_edit(source):
    """An edit to an executable file leaves it executable.

    The edit goes through a temp file for atomicity, and mkstemp creates 0600;
    without copying the mode, every edit would quietly change permissions.
    """
    os.chmod(source, 0o755)

    run_replace(str(source), block("import os", "import sys"))

    assert stat.S_IMODE(source.stat().st_mode) == 0o755


def test_a_symlink_is_edited_through_not_replaced(tmp_path):
    """Editing a link changes the file it points to and leaves the link a link.

    os.replace on the link's own path would swap the symlink for a regular file
    and leave the real file stale.
    """
    real = tmp_path / "real.txt"
    real.write_text("one\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real)

    run_replace(str(link), block("one", "two"))

    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == "two\n"


def test_no_temp_files_are_left_behind(source):
    """Success and failure both leave the directory as they found it, plus the edit."""
    before = set(os.listdir(source.parent))

    run_replace(str(source), block("import os", "import sys"))
    with pytest.raises(ReplaceError):
        run_replace(str(source), block("not there", "x"))

    assert set(os.listdir(source.parent)) == before


# --- the preview the user approves ------------------------------------------


def test_the_preview_is_a_diff_and_writes_nothing(source):
    """The user approves a diff of what will happen, and the file is not yet changed.

    If the preview wrote the file, the user would be approving an edit already
    made.
    """
    original = source.read_bytes()

    preview = dry_run_replace(str(source), block("    timeout = 30", "    timeout = 60"))

    assert preview["ok"] is True
    assert "-    timeout = 30" in preview["output"] and "+    timeout = 60" in preview["output"]
    assert source.read_bytes() == original


def test_a_preview_of_a_bad_edit_reports_the_error_instead_of_raising(source):
    """The same error the edit would give is shown before approval, flagged not ok.

    The user should not be asked to approve an edit that is certain to fail.
    """
    preview = dry_run_replace(str(source), block("not there", "x"))

    assert preview["ok"] is False and "was not found" in preview["output"]


# --- wiring -----------------------------------------------------------------


def test_replace_is_an_edit_language_and_runs_through_run_edit(source):
    """`replace` is registered and reachable by the same entry points as every other language."""
    assert "replace" in EDIT_LANGUAGES

    run_edit("replace", block("import os", "import sys"), str(source))

    assert source.read_text(encoding="utf-8").startswith("import sys\n")


def test_dry_run_edit_dispatches_replace(source):
    """The terminal's preview call reaches the replace engine and returns its diff."""
    preview = dry_run_edit("replace", block("import os", "import sys"), str(source))

    assert preview["ok"] and "+import sys" in preview["output"]


def test_a_missing_target_is_an_error_not_a_new_file(tmp_path):
    """`replace` edits what exists; creating a file is `write`'s job."""
    with pytest.raises(FileNotFoundError):
        run_edit("replace", block("a", "b"), str(tmp_path / "nope.txt"))


def test_the_schema_teaches_the_markers_the_parser_expects():
    """The text the model reads and the parser that reads the model must use the same markers.

    The schema description is hand-written, so a change to a marker in the
    parser would otherwise leave the model being taught a format that no longer
    parses, and every `replace` call would fail with "outside a block".
    """
    description = edit_tool_schema["function"]["description"]
    assert all(marker in description for marker in (SEARCH_MARK, DIVIDER, REPLACE_MARK))
    assert "replace" in edit_tool_schema["function"]["parameters"]["properties"]["language"]["enum"]
