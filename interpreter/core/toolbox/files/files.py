"""Reading and changing files from Python: the same engines the `read` and `edit` tools use.

A model acting through code blocks has no `read` or `edit` tool. Without
these it reads with `cat` (no line numbers, so it cannot say where something
is or tell two matching lines apart) and writes with a heredoc or `sed -i`
(no check that the text it meant to replace was the text that was there).
These three functions are those tools as ordinary calls, so the two ways of
working cannot drift apart: one number format, one replace rule, one set of
errors.

    toolbox.files.read(path, start=None, end=None)
    toolbox.files.edit(path, original_text, replacement_text)
    toolbox.files.write(path, text)
"""

import os

from ...tools.file_edit import run_write
from ...tools.read_file import run_read
from ...tools.replace import replace_text


class Text(str):
    """A string that shows as itself at the REPL.

    `toolbox.files.read(p)` as the last line of a block would otherwise be
    echoed as a Python literal, quotes, `\\n` and `\\t` and all: unreadable,
    and nearly twice the tokens. With this the bare call and `print(...)` of
    it produce the same text, and nothing is printed twice.
    """

    def __repr__(self):
        return str(self)


def _absolute(path):
    """The path as the engines want it: absolute, with `~` expanded.

    The tools insist on absolute paths because a tool call has no working
    directory of its own. Code in the kernel does, so a relative path here
    means what it would mean to `open()`.
    """
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


class Files:
    def __init__(self, toolbox):
        self.toolbox = toolbox

    def read(self, path, start=None, end=None):
        """
        Show lines of a text file, each as `number<TAB>text`. The number is not part of the file.

        Shows 250 lines unless `start` and `end` (1-based, inclusive) say otherwise; a longer
        file ends with the call that reads on.

        Returns:
            str: the numbered lines.
        """
        return Text(run_read(_absolute(path), start, end))

    def edit(self, path, original_text, replacement_text):
        """
        Replace original_text with replacement_text in the file at path.

        original_text must occur exactly once. If it occurs several times the
        error lists the line numbers; if it is absent the error quotes the
        closest text. Nothing is written in either case. The file's line
        endings, final newline and permissions are kept.

        Returns:
            str: the changed lines, with line numbers.
        """
        return Text(replace_text(_absolute(path), original_text, replacement_text))

    def write(self, path, text):
        """
        Create a new file with exactly this text. Refuses to overwrite: change an existing file with edit().

        Returns:
            str: how many bytes were written, and where.
        """
        return Text(run_write(_absolute(path), text))
