import os
import tempfile
import unittest
from unittest import mock

from interpreter.core.toolbox.files.files import Files, TextFileReader


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.files = Files(mock.Mock())

    @mock.patch("interpreter.core.toolbox.files.files.aifs")
    def test_search(self, mock_aifs):
        # Arrange
        mock_args = ["foo", "bar"]
        mock_kwargs = {"foo": "bar"}

        # Act
        self.files.search(mock_args, mock_kwargs)

        # Assert
        mock_aifs.search.assert_called_once_with(mock_args, mock_kwargs)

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


class TestTextFileReader(unittest.TestCase):
    def setUp(self):
        self.files = Files(mock.Mock())
        self.test_content = "Line 1\nLine 2\nTODO: test\nLine 4\n### Section\nSection content"

    def test_get_reader(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")

        # Assert
        mock_open.assert_called_with("example.txt", encoding="utf-8")
        self.assertIsInstance(reader, TextFileReader)

    @mock.patch("chardet.detect")
    def test_detect_encoding(self, mock_detect):
        mock_detect.return_value = {"encoding": "utf-8"}
        mock_open = mock.mock_open(read_data=self.test_content.encode("utf-8"))

        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt")

        mock_detect.assert_called_once()
        self.assertEqual(reader.encoding, "utf-8")

    def test_read_lines(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            lines = reader.read_lines(1, 3)
            lines_with_numbers = reader.read_lines(1, 3, show_line_numbers=True)

        # Assert
        self.assertEqual(lines, ["Line 1", "Line 2", "TODO: test"])
        self.assertEqual(lines_with_numbers, [(1, "Line 1"), (2, "Line 2"), (3, "TODO: test")])

    def test_read_characters(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            chars = reader.read_characters(0, 5)
            chars_with_numbers = reader.read_characters(0, 5, show_line_numbers=True)

        # Assert
        self.assertEqual(chars, "Line ")
        self.assertEqual(chars_with_numbers, [(0, "L"), (1, "i"), (2, "n"), (3, "e"), (4, " ")])

    def test_search(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            matches = reader.search("TODO")
            matches_with_numbers = reader.search("TODO", show_line_numbers=True)

        # Assert
        self.assertEqual(matches, ["TODO: test"])
        self.assertEqual(matches_with_numbers, [(3, "TODO: test")])

    def test_filter_lines(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            filtered = reader.filter_lines(lambda x: "Line" in x)
            filtered_with_numbers = reader.filter_lines(lambda x: "Line" in x, show_line_numbers=True)

        # Assert
        self.assertEqual(filtered, ["Line 1", "Line 2", "Line 4"])
        self.assertEqual(filtered_with_numbers, [(1, "Line 1"), (2, "Line 2"), (4, "Line 4")])

    def test_find_section(self):
        # Arrange
        mock_open = mock.mock_open(read_data=self.test_content)

        # Act
        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            section = reader.find_section("### Section", lines_after=1)
            section_with_numbers = reader.find_section("### Section", lines_after=1, show_line_numbers=True)

        # Assert
        self.assertEqual(section, ["Section content"])
        self.assertEqual(section_with_numbers, [(6, "Section content")])

    @mock.patch("chardet.detect", return_value={"encoding": "utf-8", "confidence": 0.99})
    @mock.patch("interpreter.core.toolbox.files.files.os.path.getsize", return_value=100)
    def test_get_metadata(self, mock_getsize, mock_chardet_detect):
        mock_open = mock.mock_open(read_data=self.test_content.encode("utf-8"))

        with mock.patch("interpreter.core.toolbox.files.files.open", mock_open):
            reader = self.files.get_reader("example.txt", encoding="utf-8")
            metadata = reader.get_metadata()

        self.assertEqual(metadata["line_count"], 6)
