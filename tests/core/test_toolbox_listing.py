"""The toolbox catalogue injected into the system prompt.

It is re-sent with every request, so it carries the two things a model cannot
recover on its own: the names of the callables, and what each one has to be
given. Defaults, return shapes and examples come from help() at the moment of
use, where the docstring is live and cannot go stale.

Every entry is generated from the live signature. Anything hand-derived drifts
from the code, and a model that follows a wrong listing fails through no fault
of its own.
"""

import pytest
import tiktoken

TOOLBOX_LISTING_TOKEN_BUDGET = 600
_enc = tiktoken.get_encoding("cl100k_base")


def _catalogue(listing):
    """The code block of the listing, without the surrounding prose."""
    return listing.split("```python")[1].split("```")[0]


def test_default_listing_is_names_and_required_arguments(offline_interpreter):
    """The catalogue names arguments, but carries no defaults and no prose."""
    listing = offline_interpreter.toolbox.system_message

    assert "toolbox.web.search(query, ...)" in listing
    assert "backend=" not in listing, "a default value crept back in"
    assert "#" not in _catalogue(listing), "descriptions crept back in"


def test_required_arguments_are_named_in_the_default_listing(offline_interpreter):
    """A bare name is an invitation to invent arguments, not to call help().

    `toolbox.os.notify` takes one positional string; listed as a bare name it
    was called as plyer's `notify(title=..., message=...)`, which is a
    TypeError and a wasted turn.
    """
    listing = offline_interpreter.toolbox.system_message

    assert "toolbox.os.notify(text)" in listing
    assert "toolbox.files.edit(path, original_text, replacement_text)" in listing
    assert "toolbox.ai.query(text, query, ...)" in listing


def test_variadic_arguments_are_visible(offline_interpreter):
    """For several tools `*args` IS the argument, so dropping it hid the point.

    `keyboard.hotkey(interval=0.1)` gave a model no way to pass the keys and
    `mouse.click(button='left', ...)` no way to pass the target; both looked
    complete, so neither prompted a help() call.
    """
    toolbox = offline_interpreter.toolbox
    listing = toolbox.system_message

    assert "toolbox.keyboard.hotkey(*args, ...)" in listing
    assert "toolbox.mouse.click(*args, ...)" in listing
    assert "toolbox.files.search(*args, ...)" in listing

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
    assert "toolbox.browser." not in offline_interpreter.toolbox.system_message

    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))

    assert "toolbox.browser.open(url)" in offline_interpreter.toolbox.system_message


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
        assert name not in names, name
        assert name not in full, name
    assert "toolbox.web.search" in names, "the real methods should survive"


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
    listing = toolbox.system_message

    for entry in toolbox._get_all_toolbox_tools_signature_and_description():
        entry = entry.strip()
        if entry.startswith("#") or not entry:
            continue
        # Properties have no parentheses, so trim the description first.
        name = entry.split(" # ")[0].split("(")[0].strip()
        assert name in listing, f"{name} is not discoverable"


def test_listing_stays_within_budget(offline_interpreter):
    """Names for 61 tools should cost hundreds of tokens, not thousands."""
    tokens = len(_enc.encode(offline_interpreter.toolbox.system_message))
    print(f"\ntoolbox listing: {tokens} tokens")
    assert tokens <= TOOLBOX_LISTING_TOKEN_BUDGET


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
