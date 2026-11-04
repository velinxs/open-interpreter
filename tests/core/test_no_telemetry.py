"""This fork sends no telemetry, and these tests are what keep it that way.

Open Interpreter used to POST anonymous events to PostHog on every chat, keyed
to a persistent UUID in ~/.cache. The `errored` event carried `str(e)` verbatim,
which is the part that mattered: exception text routinely contains file paths,
request URLs and sometimes the credential a provider echoed back. It was on by
default, and the only opt-outs were a flag, an environment variable and a
profile key that a user had to know existed.

It was removed rather than defaulted off, because the collector belongs to a
project this fork cannot read from or delete data in — so "off by default" would
still ship a path to somewhere nobody here can reach.

Deleting code is easy to undo by accident: a merge from a branch that still has
it, or a helpful re-add of the module. These tests fail loudly if that happens.
"""

import ast
import pathlib

import pytest

from interpreter import OpenInterpreter

SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[2] / "interpreter"


def _source_files():
    return sorted(SOURCE_ROOT.rglob("*.py"))


def test_the_telemetry_module_is_gone():
    """interpreter/core/utils/telemetry.py must not come back.

    It held the PostHog endpoint, the hardcoded project key and the persistent
    user id. Nothing else in the tree should need to exist for telemetry to be
    absent, so its reappearance is the single clearest signal.
    """
    assert not (SOURCE_ROOT / "core" / "utils" / "telemetry.py").exists()


def test_no_source_file_mentions_a_telemetry_collector():
    """No module may reference PostHog or a send_telemetry helper.

    Checks the whole package rather than the known call sites, because the way
    this comes back is a new caller somewhere else, not an edit to the file
    that used to hold it.
    """
    offenders = []
    for path in _source_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        lowered = text.lower()
        if "posthog" in lowered or "send_telemetry" in text or "anonymous_telemetry" in text:
            offenders.append(str(path.relative_to(SOURCE_ROOT.parent)))
    assert not offenders, f"telemetry reintroduced in: {offenders}"


def test_the_interpreter_has_no_telemetry_switches():
    """The opt-out attributes are gone too, which is the point.

    A lingering `disable_telemetry` would imply there is something to disable
    and invite code to grow back around it. Profiles that still set the key are
    unaffected: apply_profile skips keys the interpreter does not have.
    """
    oi = OpenInterpreter()
    try:
        assert not hasattr(oi, "disable_telemetry")
        assert not hasattr(oi, "anonymous_telemetry")
    finally:
        oi.toolbox.terminate()


def test_contribution_still_requires_an_explicit_opt_in():
    """The one remaining upload path must stay off unless asked for.

    `contribute_conversation` uploads whole conversations to a third party, so
    it is the setting that matters most now that telemetry is gone. It defaults
    to off, and `will_contribute` must also respect offline mode and the
    conversation-history switch.
    """
    oi = OpenInterpreter()
    try:
        assert oi.contribute_conversation is False
        assert oi.will_contribute is False

        oi.contribute_conversation = True
        assert oi.will_contribute is True, "an explicit opt-in should be honoured"

        oi.offline = True
        assert oi.will_contribute is False, "offline must override the opt-in"
    finally:
        oi.toolbox.terminate()


@pytest.mark.parametrize("flag", ["disable_telemetry", "anonymized_telemetry"])
def test_the_cli_no_longer_advertises_a_telemetry_flag(flag):
    """The argument table must not carry a flag for a feature that is gone.

    Parsed from the source rather than imported, because building the table
    needs an interpreter instance and the question here is purely textual.
    """
    arguments = (SOURCE_ROOT / "terminal_interface" / "arguments.py").read_text()
    tree = ast.parse(arguments)
    names = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert flag not in names
