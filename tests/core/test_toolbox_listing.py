"""The toolbox catalogue injected into the system prompt.

It is re-sent with every request, so it carries the two things a model cannot
recover on its own: the names of the callables, and what each one has to be
given. Defaults, return shapes and examples come from help() at the moment of
use, where the docstring is live and cannot go stale.

Every entry is generated from the live signature. Anything hand-derived drifts
from the code, and a model that follows a wrong listing fails through no fault
of its own.
"""

import re

import pytest
import tiktoken

TOOLBOX_LISTING_TOKEN_BUDGET = 600
_enc = tiktoken.get_encoding("cl100k_base")


def _catalogue(listing):
    """The fenced block of the listing, without the surrounding prose."""
    return listing.split("```")[1]


def _calls(listing, module):
    """The line of calls listed under `toolbox.<module>:`, or None if the module is not expanded."""
    lines = _catalogue(listing).strip().split("\n")
    for index, line in enumerate(lines):
        if line.startswith(f"toolbox.{module}:"):
            return lines[index + 1].strip()
    return None


def _call_names(listing, module):
    """The bare names of the calls listed under a module."""
    return set(re.findall(r"(?:^|, )(\w+)", _calls(listing, module) or ""))


def test_each_module_says_what_it_is_for(offline_interpreter):
    """Every expanded module opens with a sentence about its purpose, then names its calls.

    The listing used to be bare call names. It told a model what it could call
    and never what anything was for, and in practice the toolbox went unused:
    nothing said that `toolbox.files` is how to read a file.
    """
    listing = offline_interpreter.toolbox.system_message

    assert "toolbox.files: read and change files. Use these, not `cat`, `sed -i` or heredocs." in listing
    assert "toolbox.web: search the web and read a page as markdown" in listing
    assert "toolbox.files.read(path)" in listing, "one worked example of how a call is written"
    assert "backend=" not in listing, "a default value crept back in"


def test_every_listed_module_has_a_sentence(offline_interpreter):
    """No module is listed without a description, in either kind of session.

    A module added to the toolbox without a summary would appear as a bare
    name again, which is the thing this listing exists to stop.
    """
    from interpreter.core.toolbox.listing import MODULE_SUMMARIES, module_of

    toolbox = offline_interpreter.toolbox
    listed = {
        module_of(method["brief"])
        for tool in toolbox._get_all_toolbox_tools_list()
        for method in toolbox._extract_tool_info(tool)["methods"]
    }

    assert listed <= set(MODULE_SUMMARIES), listed - set(MODULE_SUMMARIES)


def test_the_modules_a_coding_session_uses_come_first(offline_interpreter):
    """Files and web lead the listing; desktop control is one line at the end.

    It used to open with thirty mouse, keyboard and display calls, which is
    what a model editing code read first and weighted most.
    """
    catalogue = _catalogue(offline_interpreter.toolbox.system_message).strip().split("\n")

    assert catalogue[0].startswith("toolbox.files:")
    assert catalogue[-1].startswith("toolbox.display, .mouse, .keyboard, .clipboard, .os: desktop control")
    assert _calls(offline_interpreter.toolbox.system_message, "mouse") is None


def test_a_desktop_session_lists_every_desktop_call(offline_interpreter):
    """With os mode on, mouse, keyboard and display are spelled out call by call.

    Desktop control is a primary feature: in a session that is for it, the
    model must see `click` and `view` without having to ask.
    """
    offline_interpreter.os = True
    listing = offline_interpreter.toolbox.system_message

    assert "toolbox.display: see the screen" in listing
    assert {"click", "move", "scroll"} <= _call_names(listing, "mouse")
    assert "view" in _call_names(listing, "display")
    assert "desktop control (see the screen" not in listing


def test_required_arguments_are_named_in_the_default_listing(offline_interpreter):
    """A bare name is an invitation to invent arguments, not to call help().

    `toolbox.os.notify` takes one positional string; listed as a bare name it
    was called as plyer's `notify(title=..., message=...)`, which is a
    TypeError and a wasted turn.
    """
    offline_interpreter.os = True
    listing = offline_interpreter.toolbox.system_message

    assert "notify(text)" in _calls(listing, "os")
    assert "edit(path, original_text, replacement_text)" in _calls(listing, "files")
    assert "query(text, query, ...)" in _calls(listing, "ai")
    assert "search(query, ...)" in _calls(listing, "web")


def test_variadic_arguments_are_visible(offline_interpreter):
    """For several tools `*args` IS the argument, so dropping it hid the point.

    `keyboard.hotkey(interval=0.1)` gave a model no way to pass the keys and
    `mouse.click(button='left', ...)` no way to pass the target; both looked
    complete, so neither prompted a help() call.
    """
    toolbox = offline_interpreter.toolbox
    offline_interpreter.os = True
    listing = toolbox.system_message

    assert "hotkey(*args, ...)" in _calls(listing, "keyboard")
    assert "click(*args, ...)" in _calls(listing, "mouse")

    toolbox.api_listing = "full"
    full = toolbox.system_message
    assert "toolbox.keyboard.hotkey(*args, interval=0.1)" in full
    assert "toolbox.mouse.click(*args, button='left', clicks=1, interval=0.1, **kwargs)" in full


@pytest.fixture
def with_browser(monkeypatch, tmp_path):
    """Make the listing believe the obscura browser is installed."""
    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))


def test_browser_entries_are_real_signatures(offline_interpreter, with_browser):
    """Browser methods are listed with their real arguments, and never with `self`.

    An earlier hand-rolled branch read `co_varnames` off the unbound function,
    so every browser entry advertised `self` as its first argument and defaults
    disappeared.
    """
    toolbox = offline_interpreter.toolbox
    toolbox.api_listing = "full"
    entries = [e for e in toolbox._get_all_toolbox_tools_signature_and_description() if ".browser." in e]

    assert entries
    for entry in entries:
        assert "(self" not in entry, entry
    assert any(e.startswith("toolbox.browser.type(target, text, submit=False)") for e in entries), entries


def test_the_browser_is_listed_only_where_it_can_run(offline_interpreter, monkeypatch, tmp_path):
    """Without obscura installed, no browser callable is advertised.

    Each would only answer "obscura is not installed", and the listing ships
    with every request.
    """
    assert "toolbox.browser" not in offline_interpreter.toolbox.system_message

    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))

    assert "open(url)" in _calls(offline_interpreter.toolbox.system_message, "browser")


def test_internal_and_deprecated_methods_are_not_advertised(offline_interpreter, with_browser):
    """Naming a method the model must not call buys a wasted turn and tokens.

    The lazy bootstraps (`vision.load`, `ai2.client`) are run by the real
    methods themselves, and `browser.quit` / `browser.go_to_url` are old names
    for `close` / `open`: naming any of them only invites a wasted turn or
    lists one thing twice.
    """
    toolbox = offline_interpreter.toolbox
    hidden = [
        "toolbox.browser.quit",
        "toolbox.browser.go_to_url",
        "toolbox.vision.load",
        "toolbox.ai2.client",
    ]

    names = toolbox.system_message
    toolbox.api_listing = "full"
    full = toolbox.system_message

    for name in hidden:
        assert name not in full, name
    assert not {"quit", "go_to_url"} & _call_names(names, "browser")
    assert "load" not in _call_names(names, "vision")
    assert "client" not in _call_names(names, "ai2")
    assert "search" in _call_names(names, "web"), "the real methods should survive"


def test_building_the_listing_does_not_start_a_browser(offline_interpreter, with_browser):
    """Describing the browser must not launch it.

    The catalogue describes the toolbox and never exercises it, so attributes
    are looked up on the class rather than evaluated on the instance.
    """
    browser = offline_interpreter.toolbox.browser

    offline_interpreter.toolbox.system_message
    offline_interpreter.toolbox.api_listing = "full"
    offline_interpreter.toolbox.system_message

    assert browser._process is None


def test_every_callable_is_named(offline_interpreter):
    """A model can ask help() for any signature, but only if it knows the name."""
    toolbox = offline_interpreter.toolbox
    offline_interpreter.os = True  # the session in which every module is spelled out
    listing = toolbox.system_message

    for entry in toolbox._get_all_toolbox_tools_signature_and_description():
        entry = entry.strip()
        if entry.startswith("#") or not entry:
            continue
        # Properties have no parentheses, so trim the description first.
        _, module, name = entry.split(" # ")[0].split("(")[0].strip().split(".")
        assert name in _call_names(listing, module), f"toolbox.{module}.{name} is not discoverable"


def test_listing_stays_within_budget(offline_interpreter):
    """The listing costs hundreds of tokens, not thousands, in both kinds of session.

    Measured with the browser listed: 408 tokens in an ordinary session (it was
    438 as bare names, so the sentences cost less than the repeated
    `toolbox.<module>.` prefixes they replaced) and 572 with every desktop call
    spelled out.
    """
    tokens = len(_enc.encode(offline_interpreter.toolbox.system_message))
    offline_interpreter.os = True
    desktop_tokens = len(_enc.encode(offline_interpreter.toolbox.system_message))
    print(f"\ntoolbox listing: {tokens} tokens, {desktop_tokens} in a desktop session")

    assert tokens <= 420
    assert desktop_tokens <= TOOLBOX_LISTING_TOKEN_BUDGET


def test_full_listing_is_still_available(offline_interpreter):
    """A profile can ask for the old catalogue back with toolbox.api_listing."""
    offline_interpreter.toolbox.api_listing = "full"
    listing = offline_interpreter.toolbox.system_message

    assert "toolbox.web.search(" in listing, "signatures should return"
    assert len(_enc.encode(listing)) > TOOLBOX_LISTING_TOKEN_BUDGET


def test_entries_carry_no_return_shape(offline_interpreter):
    """Even in full mode, the return shape belongs to help(), not the prompt."""
    offline_interpreter.toolbox.api_listing = "full"
    entries = [
        e
        for e in offline_interpreter.toolbox._get_all_toolbox_tools_signature_and_description()
        if not e.strip().startswith("#")
    ]

    assert entries
    for entry in entries:
        assert "\n" not in entry.strip(), entry
        assert "Returns:" not in entry, entry
