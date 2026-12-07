"""`toolbox.browser`: one page held open across steps, driven through obscura.

Two kinds of test. The unit tests replace the DevTools connection with a stub
and pin what is decided in Python: how obscura is launched, what the model is
told when something is missing, and that output is bounded. The last test
drives the real obscura binary against a page served from this process, and is
skipped where obscura is not installed; it is the one that shows clicking and
typing actually work.
"""

import functools
import http.server
import os
import threading
from types import SimpleNamespace

import pytest

from interpreter.core.toolbox.browser import browser as browser_module
from interpreter.core.toolbox.browser.browser import Browser, BrowserError


@pytest.fixture
def stub():
    """A Browser whose page answers JavaScript from a queue instead of a real page."""
    browser = Browser(SimpleNamespace())
    browser.answers = []
    browser.sent = []

    def _cdp(method, **params):
        browser.sent.append((method, params))
        if method == "Runtime.evaluate":
            value = browser.answers.pop(0) if browser.answers else "complete"
            return {"result": {"value": value}}
        return {}

    browser._cdp = _cdp
    return browser


# --- launching --------------------------------------------------------------


def test_not_installed_points_at_the_setting_and_the_alternative(monkeypatch, tmp_path):
    """Without obscura the error says how to locate it and what works without it."""
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(tmp_path / "missing"))

    with pytest.raises(BrowserError) as caught:
        Browser(SimpleNamespace()).open("https://example.com")

    message = str(caught.value)
    assert "INTERPRETER_OBSCURA" in message and "toolbox.web.fetch" in message


def test_global_flags_go_before_the_serve_subcommand(monkeypatch, tmp_path):
    """Stealth, proxy, storage and private-network flags precede `serve`.

    obscura reads them as global options. After the subcommand they are not
    applied, and the session quietly runs without stealth or without its saved
    logins.
    """
    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))
    launched = []

    class _Exited:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def poll(self):
            return 1  # "exited at once": enough to capture the command line

    monkeypatch.setattr(browser_module.subprocess, "Popen", _Exited)
    browser = Browser(SimpleNamespace())
    browser.proxy = "socks5://127.0.0.1:9050"
    browser.storage_dir = str(tmp_path / "state")
    browser.allow_private_network = True

    with pytest.raises(BrowserError, match="exited while starting"):
        browser.open("https://example.com")

    command = launched[0]
    serve = command.index("serve")
    for flag in ("--stealth", "--proxy", "--storage-dir", "--allow-private-network"):
        assert command.index(flag) < serve, command
    assert command[command.index("--proxy") + 1] == "socks5://127.0.0.1:9050"


def test_private_addresses_are_refused_unless_asked_for(monkeypatch, tmp_path):
    """By default the browser is not told it may reach localhost or the LAN.

    A page the model opens can make requests of its own. Leaving obscura's
    private-network block on keeps a hostile page from probing local services.
    """
    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))
    launched = []

    class _Exited:
        def __init__(self, command, **kwargs):
            launched.append(command)

        def poll(self):
            return 1

    monkeypatch.setattr(browser_module.subprocess, "Popen", _Exited)

    with pytest.raises(BrowserError):
        Browser(SimpleNamespace()).open("https://example.com")

    assert "--allow-private-network" not in launched[0]


# --- what the model gets back -----------------------------------------------


def test_open_refuses_anything_that_is_not_a_web_address(stub):
    """`file:` and bare paths are rejected before the browser is asked."""
    with pytest.raises(BrowserError, match="http:// or https://"):
        stub.open("file:///etc/passwd")

    assert stub.sent == []


def test_read_is_bounded_and_says_how_to_narrow(stub):
    """A long page is cut at the limit with the two ways to get less of it.

    A page can be megabytes of text; returning it whole would fill a small
    model's context with one call.
    """
    stub.answers = ["x" * 10_000]

    text = stub.read(max_chars=500)

    assert text.startswith("x" * 500)
    assert "9500 more characters" in text and "find=" in text and "selector=" in text


def test_read_with_find_returns_only_matching_lines(stub):
    """`find=` keeps the lines that mention the term, case-insensitively."""
    stub.answers = ["Welcome\nPrice: 42 EUR\nShipping: free\nprice history"]

    assert stub.read(find="price") == "Price: 42 EUR\nprice history"


def test_read_with_find_says_when_nothing_matches(stub):
    """No match is stated, not returned as an empty string that looks like a blank page."""
    stub.answers = ["Welcome\nShipping: free"]

    assert stub.read(find="refund") == "No line on the page contains 'refund'."


def test_a_missing_selector_is_an_error(stub):
    """Asking for an element that is not there fails, instead of reading as empty."""
    stub.answers = [None]

    with pytest.raises(BrowserError, match="matches the selector"):
        stub.read(selector="#nope")


def test_clicking_something_absent_says_how_to_find_what_is_there(stub):
    """A click with no target raises, and names the calls that show the page."""
    stub.answers = [None]

    with pytest.raises(BrowserError) as caught:
        stub.click("Checkout")

    assert "read()" in str(caught.value) and "links()" in str(caught.value)


def test_typing_into_an_absent_field_is_an_error(stub):
    """`type` reports a field it could not find rather than claiming it typed."""
    stub.answers = [False]

    with pytest.raises(BrowserError, match="No field"):
        stub.type("Email", "a@b.c")


def test_links_are_capped_with_a_way_to_narrow(stub):
    """A page with hundreds of links lists a bounded number and says there are more."""
    stub.answers = [[[f"link {n}", f"https://site.test/{n}"] for n in range(100)]]

    listing = stub.links(limit=10)

    assert listing.count("->") == 10
    assert "90 more" in listing and "contains=" in listing


def test_a_javascript_error_is_raised_with_its_message(stub):
    """A script that throws surfaces the page's own error text."""
    stub._cdp = lambda method, **params: {"exceptionDetails": {"exception": {"description": "ReferenceError: x"}}}

    with pytest.raises(BrowserError, match="ReferenceError: x"):
        stub.eval("x")


def test_a_build_without_rendering_explains_the_alternatives(stub):
    """Screenshots on a build that cannot render say so and point at read() and the desktop."""

    def _cdp(method, **params):
        raise BrowserError("Page.captureScreenshot failed: requires a build with the render feature")

    stub._cdp = _cdp

    with pytest.raises(BrowserError) as caught:
        stub.screenshot()

    assert "cannot take screenshots" in str(caught.value) and "read()" in str(caught.value)


def test_close_is_safe_before_anything_started():
    """Closing a browser that never launched does nothing and does not raise."""
    browser = Browser(SimpleNamespace())

    browser.close()
    browser.quit()

    assert browser._process is None


# --- the real browser -------------------------------------------------------

_REAL = next(
    (
        path
        for path in (os.path.expanduser(p) for p in browser_module.obscura_path.__globals__["_KNOWN_LOCATIONS"])
        if os.path.isfile(path)
    ),
    None,
)

_PAGES = {
    "index.html": """<html><head><title>Shop</title></head><body>
<h1>Welcome</h1><p>Price: 42 EUR</p>
<form action="/done.html"><label>Name <input name="q" placeholder="Your name"></label>
<button type="submit">Send</button></form>
<a href="/second.html">Next page</a>
<button onclick="document.getElementById('out').textContent='pressed'">Press me</button><div id="out"></div>
</body></html>""",
    "second.html": "<html><head><title>Second</title></head><body><p>You made it.</p></body></html>",
    "done.html": "<html><head><title>Done</title></head><body><p>Form received.</p></body></html>",
}


@pytest.fixture
def site(tmp_path):
    """A three-page site served from this process, so the test needs no network."""
    for name, html in _PAGES.items():
        (tmp_path / name).write_text(html)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.skipif(_REAL is None, reason="the obscura browser is not installed")
@pytest.mark.timeout(120)
def test_a_real_session_reads_clicks_types_and_follows_links(site, monkeypatch):
    """Against the real obscura: read a page, press a button, submit a form, follow a link.

    Each step checks the page changed the way a person would see it change:
    the button's handler ran, the form's value arrived in the next URL, the
    link led to the next page. State carries between calls, which is the
    difference between this and `web.fetch`.
    """
    monkeypatch.setenv("INTERPRETER_OBSCURA", _REAL)
    browser = Browser(SimpleNamespace())
    browser.allow_private_network = True  # the test site is on 127.0.0.1
    try:
        assert browser.open(f"{site}/index.html") == f"Shop <{site}/index.html>"

        text = browser.read()
        assert text.splitlines()[:2] == ["Welcome", "Price: 42 EUR"], text
        assert "[Your name]" in text, "form fields should be visible in the text"

        browser.click("Press me")
        assert browser.read(selector="#out") == "pressed"

        assert f"Next page -> {site}/second.html" in browser.links()

        landed = browser.type("Your name", "Ada", submit=True)
        assert f"Done <{site}/done.html?q=Ada>" in landed

        browser.open(f"{site}/index.html")
        assert "Second" in browser.click("Next page")
        assert browser.read() == "You made it."
    finally:
        browser.close()

    assert browser._process is None
