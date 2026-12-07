"""Captcha solving through 2captcha: off without a key, honest about cost, and never loose with the key.

The live service is not called here; it needs a paid key. What is tested is
everything on this side of it: when a solve is attempted at all, what is sent,
how each documented reply is handled, and what the model is told.
"""

from types import SimpleNamespace

import pytest

from interpreter.core.toolbox.browser import captcha
from interpreter.core.toolbox.browser.browser import Browser, BrowserError


class _Page:
    """A browser whose page has one widget; records the scripts run against it."""

    def __init__(self, widget):
        self.widget = widget
        self.scripts = []

    def eval(self, script):
        self.scripts.append(script)
        if script == captcha.FIND:
            return self.widget
        if script == "location.href":
            return "https://site.test/login"
        return "callback"


@pytest.fixture
def service(monkeypatch):
    """Stand in for api.2captcha.com: replies are queued, requests are recorded."""
    state = SimpleNamespace(replies=[], sent=[])

    def _post(path, payload, timeout=30):
        state.sent.append((path, payload))
        return state.replies.pop(0)

    monkeypatch.setattr(captcha, "_post", _post)
    monkeypatch.setattr(captcha.time, "sleep", lambda seconds: None)
    monkeypatch.setenv(captcha.KEY_VARIABLE, "KEY-123")
    return state


def test_without_a_key_nothing_is_sent_and_the_error_says_how_to_turn_it_on(monkeypatch):
    """No key means no solve, no request, and a message naming the variable and that it costs money."""
    monkeypatch.delenv(captcha.KEY_VARIABLE, raising=False)
    monkeypatch.setattr(captcha, "_post", lambda *a, **k: pytest.fail("a request was sent without a key"))

    with pytest.raises(captcha.CaptchaError) as caught:
        captcha.solve_on_page(_Page({"kind": "turnstile", "sitekey": "0xABC"}))

    assert captcha.KEY_VARIABLE in str(caught.value) and "paid" in str(caught.value)


def test_a_turnstile_solve_sends_the_documented_task_and_fills_the_page(service):
    """The task carries the page URL and site key, is polled until ready, and the token is injected.

    The request shape is the one in 2captcha's documentation: createTask with
    a typed task, then getTaskResult by task id.
    """
    service.replies = [
        {"errorId": 0, "taskId": 77},
        {"errorId": 0, "status": "processing"},
        {"errorId": 0, "status": "ready", "solution": {"token": "TOKEN-XYZ"}, "cost": "0.00145"},
    ]
    page = _Page({"kind": "turnstile", "sitekey": "0xABC"})

    report = captcha.solve_on_page(page)

    assert service.sent[0] == (
        "createTask",
        {
            "clientKey": "KEY-123",
            "task": {"type": "TurnstileTaskProxyless", "websiteURL": "https://site.test/login", "websiteKey": "0xABC"},
        },
    )
    assert service.sent[1] == ("getTaskResult", {"clientKey": "KEY-123", "taskId": 77})
    assert len(service.sent) == 3
    assert "'turnstile', 'TOKEN-XYZ'" in page.scripts[-1]
    assert "cost $0.00145" in report and "Submit the form" in report


def test_the_report_carries_neither_the_token_nor_the_key(service):
    """What comes back to the model names the cost, not the secret or the spent token.

    The return value lands in the conversation and is re-sent with every later
    request; the key must never be there, and the token is noise once used.
    """
    service.replies = [
        {"errorId": 0, "taskId": 1},
        {"errorId": 0, "status": "ready", "solution": {"gRecaptchaResponse": "TOKEN-XYZ"}},
    ]

    report = captcha.solve_on_page(_Page({"kind": "recaptcha", "sitekey": "6Lxyz", "invisible": True}))

    assert "TOKEN-XYZ" not in report and "KEY-123" not in report
    assert service.sent[0][1]["task"] == {
        "type": "RecaptchaV2TaskProxyless",
        "websiteURL": "https://site.test/login",
        "websiteKey": "6Lxyz",
        "isInvisible": True,
    }


def test_a_page_with_no_widget_is_reported_before_anything_is_spent(service):
    """With no reCAPTCHA or Turnstile on the page, no task is created."""
    with pytest.raises(captcha.CaptchaError, match="No reCAPTCHA or Turnstile"):
        captcha.solve_on_page(_Page(None))

    assert service.sent == []


def test_a_refused_task_and_an_unsolvable_one_carry_the_services_reason(service):
    """Both documented failure replies surface 2captcha's own description."""
    service.replies = [{"errorId": 1, "errorCode": "ERROR_KEY_DOES_NOT_EXIST", "errorDescription": "bad key"}]
    with pytest.raises(captcha.CaptchaError, match="bad key"):
        captcha.solve_on_page(_Page({"kind": "turnstile", "sitekey": "0xABC"}))

    service.replies = [
        {"errorId": 0, "taskId": 5},
        {"errorId": 12, "errorCode": "ERROR_CAPTCHA_UNSOLVABLE", "errorDescription": "Workers could not solve"},
    ]
    with pytest.raises(captcha.CaptchaError, match="Workers could not solve"):
        captcha.solve_on_page(_Page({"kind": "turnstile", "sitekey": "0xABC"}))


def test_a_solve_that_never_finishes_gives_up(service, monkeypatch):
    """Polling stops at the time limit instead of holding the code block forever."""
    clock = iter(range(0, 10_000, 60))
    monkeypatch.setattr(captcha.time, "monotonic", lambda: next(clock))
    service.replies = [{"errorId": 0, "taskId": 5}] + [{"errorId": 0, "status": "processing"}] * 10

    with pytest.raises(captcha.CaptchaError, match="did not return a token"):
        captcha.solve_on_page(_Page({"kind": "turnstile", "sitekey": "0xABC"}))


def test_the_browser_method_reports_failures_as_browser_errors(monkeypatch):
    """`toolbox.browser.solve_captcha()` raises the browser's own error type with the same message."""
    monkeypatch.delenv(captcha.KEY_VARIABLE, raising=False)
    browser = Browser(SimpleNamespace())
    browser.eval = lambda script: None

    with pytest.raises(BrowserError, match=captcha.KEY_VARIABLE):
        browser.solve_captcha()


def test_the_solver_is_offered_to_the_model_only_when_a_key_is_configured(offline_interpreter, monkeypatch, tmp_path):
    """Without a key the callable is not in the toolbox listing; with one it is.

    It would otherwise advertise, on every request, a paid action that can
    only fail.
    """
    program = tmp_path / "obscura"
    program.write_text("#!/bin/sh\n")
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))
    monkeypatch.delenv(captcha.KEY_VARIABLE, raising=False)

    assert "toolbox.browser.open(url)" in offline_interpreter.toolbox.system_message
    assert "solve_captcha" not in offline_interpreter.toolbox.system_message

    monkeypatch.setenv(captcha.KEY_VARIABLE, "KEY-123")

    assert "toolbox.browser.solve_captcha()" in offline_interpreter.toolbox.system_message
    assert "KEY-123" not in offline_interpreter.toolbox.system_message


# --- the page side, in a real browser ---------------------------------------

import functools  # noqa: E402
import http.server  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402

from interpreter.core.toolbox.web.backends.obscura import _KNOWN_LOCATIONS  # noqa: E402

_REAL = next((p for p in (os.path.expanduser(q) for q in _KNOWN_LOCATIONS) if os.path.isfile(p)), None)

_WIDGET_PAGE = """<html><head><title>Login</title></head><body>
<form><div class="cf-turnstile" data-sitekey="0xTESTSITEKEY12345" data-callback="onToken"></div></form>
<div id="out"></div>
<script>function onToken(token) { document.getElementById('out').textContent = 'page got ' + token; }</script>
</body></html>"""

_RECAPTCHA_PAGE = """<html><head><title>Login</title></head><body>
<form id="f"><div class="g-recaptcha" data-sitekey="6LcTESTKEY"></div>
<textarea name="g-recaptcha-response" style="display:none"></textarea></form>
</body></html>"""


@pytest.fixture
def pages(tmp_path):
    (tmp_path / "turnstile.html").write_text(_WIDGET_PAGE)
    (tmp_path / "recaptcha.html").write_text(_RECAPTCHA_PAGE)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.skipif(_REAL is None, reason="the obscura browser is not installed")
@pytest.mark.timeout(120)
def test_a_real_page_has_its_widget_found_and_its_token_delivered(pages, monkeypatch):
    """In a real browser, the widget's site key is read and the token reaches the page's callback.

    Only the paid call is replaced. Finding the widget and delivering the
    token are JavaScript running in the page, which no stub can vouch for:
    here the page's own callback records the token it was handed.
    """
    monkeypatch.setenv("INTERPRETER_OBSCURA", _REAL)
    monkeypatch.setenv(captcha.KEY_VARIABLE, "KEY-123")
    asked = []

    def _token(kind, sitekey, page_url, key, invisible=False):
        asked.append((kind, sitekey, page_url))
        return "TOKEN-FROM-SERVICE", "0.00145"

    monkeypatch.setattr(captcha, "request_token", _token)
    browser = Browser(SimpleNamespace())
    browser.allow_private_network = True
    try:
        browser.open(f"{pages}/turnstile.html")
        report = browser.solve_captcha()

        assert asked == [("turnstile", "0xTESTSITEKEY12345", f"{pages}/turnstile.html")]
        assert browser.read(selector="#out") == "page got TOKEN-FROM-SERVICE"
        assert "through the page callback" in report

        browser.open(f"{pages}/recaptcha.html")
        report = browser.solve_captcha()

        assert asked[-1][:2] == ("recaptcha", "6LcTESTKEY")
        assert browser.eval("document.querySelector('[name=g-recaptcha-response]').value") == "TOKEN-FROM-SERVICE"
        assert "in the form field" in report
    finally:
        browser.close()
