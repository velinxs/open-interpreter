import unittest
from unittest import mock

from interpreter.core.toolbox.toolbox import Toolbox


class TestToolbox(unittest.TestCase):
    def setUp(self):
        self.toolbox = Toolbox(mock.Mock())

    def test_get_all_toolbox_tools_list(self):
        # Act
        tools_list = self.toolbox._get_all_toolbox_tools_list()

        # Assert: the same 11 tools on every platform. The four AppleScript
        # modules (mail, sms, calendar, contacts) and `docs` are gone, and the
        # browser is listed only where obscura is installed (the suite points
        # INTERPRETER_OBSCURA at nothing; see tests/conftest.py).
        self.assertEqual(len(tools_list), 11)

    def test_get_all_toolbox_tools_signature_and_description(self):
        # Act
        tools_description = self.toolbox._get_all_toolbox_tools_signature_and_description()

        # Assert: one string per exposed method (and optional module headers); count moves with the codebase.
        self.assertGreater(len(tools_description), 40)


if __name__ == "__main__":
    testing = TestToolbox()
    testing.setUp()
    testing.test_get_all_toolbox_tools_signature_and_description()
