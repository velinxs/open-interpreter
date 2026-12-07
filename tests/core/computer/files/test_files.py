import os
import tempfile
import unittest
from unittest import mock

from interpreter.core.toolbox.files.files import Files


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.files = Files(mock.Mock())

    def _file(self, directory, content):
        path = os.path.join(directory, "target.txt")
        with open(path, "wb") as handle:
            handle.write(content)
        return path

    def test_edit_original_text_in_filedata(self):
        """The text is replaced on disk and the reply quotes the changed line with its number.

        This used to mock `open` and assert the mock was written to, which
        proved only that the code called open. Here the file itself is checked.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = self._file(directory, b"foobar\n")

            result = self.files.edit(path, "foobar", "foobarbaz")

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"foobarbaz\n")
            self.assertIn("     1\tfoobarbaz", result)

    def test_edit_original_text_not_in_filedata(self):
        """Text that is absent is an error and the file is untouched.

        The old implementation rewrote the file unchanged and returned normally
        when it found no close match, so a caller believed the edit had happened.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = self._file(directory, b"foobar\n")

            with self.assertRaises(ValueError) as context_manager:
                self.files.edit(path, "barbaz", "foobarbaz")

            self.assertIn("was not found", str(context_manager.exception))
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"foobar\n")

    def test_edit_refuses_text_that_occurs_more_than_once(self):
        """An ambiguous edit changes nothing and names the lines.

        The old implementation replaced every occurrence, so a short
        original_text could silently rewrite a file in places the caller never
        meant.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = self._file(directory, b"x = 1\ny = 2\nx = 1\n")

            with self.assertRaises(ValueError) as context_manager:
                self.files.edit(path, "x = 1", "x = 9")

            self.assertIn("lines 1, 3", str(context_manager.exception))
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"x = 1\ny = 2\nx = 1\n")

    def test_edit_keeps_crlf_line_endings(self):
        """A Windows file stays CRLF; text mode used to rewrite it as LF."""
        with tempfile.TemporaryDirectory() as directory:
            path = self._file(directory, b"one\r\ntwo\r\n")

            self.files.edit(path, "one", "uno")

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"uno\r\ntwo\r\n")

    def test_edit_handles_text_containing_the_block_markers(self):
        """Text with a `=======` line goes through, since this entry point has no block syntax.

        reStructuredText underlines and markdown rules are exactly this, and a
        program calling edit() has no reason to be limited by a format meant
        for a model.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = self._file(directory, b"Title\n=======\nbody\n")

            self.files.edit(path, "Title\n=======", "Heading\n=======")

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), b"Heading\n=======\nbody\n")


class TestFilesReadAndWrite(unittest.TestCase):
    """The Python-action counterparts of the `read` tool and `edit(write)`."""

    def setUp(self):
        self.files = Files(mock.Mock())

    def test_read_numbers_lines_and_keeps_indentation(self):
        """Lines come back numbered with their leading whitespace intact.

        The reader this replaced called `line.strip()` on every line, so text
        copied out of it could never match in `edit`: the indentation that
        distinguishes two Python statements was gone.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.py")
            with open(path, "w") as handle:
                handle.write("def f():\n    return 1\n")

            self.assertEqual(self.files.read(path), "     1\tdef f():\n     2\t    return 1")

    def test_what_read_shows_can_be_pasted_into_edit(self):
        """A line taken from read(), minus its number, is accepted by edit().

        That round trip is the whole workflow: look, copy the exact text,
        replace it. It only works if both sides agree on what the text is.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.py")
            with open(path, "w") as handle:
                handle.write("def f():\n    return 1\n")
            shown = self.files.read(path).splitlines()[1].split("\t", 1)[1]

            self.files.edit(path, shown, "    return 2")

            with open(path) as handle:
                self.assertEqual(handle.read(), "def f():\n    return 2\n")

    def test_read_takes_a_range(self):
        """`start` and `end` select lines the same way the `read` tool does."""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "n.txt")
            with open(path, "w") as handle:
                handle.write("".join(f"line {n}\n" for n in range(1, 11)))

            shown = self.files.read(path, 4, 5)

            self.assertTrue(shown.startswith("     4\tline 4\n     5\tline 5"))

    def test_a_relative_path_means_what_it_means_to_open(self):
        """Paths are resolved against the working directory, as any Python call would.

        The tools demand absolute paths because a tool call has no directory of
        its own. Code in the kernel does, and `read("notes.txt")` right after
        writing `notes.txt` is the natural thing to type.
        """
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                self.files.write("notes.txt", "hello\n")
                self.assertEqual(self.files.read("notes.txt"), "     1\thello")
            finally:
                os.chdir(previous)

    def test_write_creates_a_file_and_refuses_to_overwrite(self):
        """write() makes a new file byte for byte and will not replace an existing one.

        Overwriting is how a whole file gets lost to a model that meant to
        change one line; an existing file is changed with edit().
        """
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "new.txt")

            result = self.files.write(path, "caf\u00e9\n")

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), "caf\u00e9\n".encode())
            self.assertIn("Wrote 6 bytes", result)
            with self.assertRaises(FileExistsError):
                self.files.write(path, "again")

    def test_results_show_as_plain_text_at_the_repl(self):
        """The value's repr is the text itself, not a quoted Python literal.

        As the last line of a block the result is echoed with repr(). A plain
        str would arrive as one line of `\\n` and `\\t` escapes, unreadable and
        nearly twice the tokens.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "a.txt")
            with open(path, "w") as handle:
                handle.write("one\ntwo\n")

            shown = self.files.read(path)

            self.assertEqual(repr(shown), "     1\tone\n     2\ttwo")
            self.assertIsInstance(shown, str)

    def test_the_old_reader_is_gone(self):
        """get_reader and the aifs search are no longer offered.

        get_reader returned a second, incompatible way to read a file, printed
        a 60-token banner of its methods on every call, and printed each line
        as well as returning it. search needed a package that is not installed.
        """
        self.assertFalse(hasattr(self.files, "get_reader"))
        self.assertFalse(hasattr(self.files, "search"))

