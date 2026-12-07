"""The obscura fetch backend: a real browser for the pages one HTTP request cannot read.

obscura is an external program, so these tests stand a small script in for it.
The script records how it was called and prints what obscura prints, which
keeps the suite offline and makes the interesting part checkable: when the
browser is chosen, how it is invoked, and what the model is told when it is
missing or fails.
"""

import json
import os
import stat
from types import SimpleNamespace

import pytest

from interpreter.core.toolbox.web.backends import obscura as obscura_module
from interpreter.core.toolbox.web.results import WebToolboxError
from interpreter.core.toolbox.web.web import Web

_FAKE = """#!/bin/sh
# Stand-in for obscura: record the call, then answer like the real one.
python3 - "$@" <<'PY'
import json, os, sys
with open(os.environ["FAKE_OBSCURA_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "tz": os.environ.get("OBSCURA_TIMEZONE")}) + "\\n")
PY
if [ -n "$FAKE_OBSCURA_FAIL" ]; then
    echo "Fetching $FAKE_OBSCURA_URL..." >&2
    echo "Error: navigation failed: $FAKE_OBSCURA_FAIL" >&2
    exit 1
fi
echo 'Fetching https://site.test/page...' >&2
echo 'Page loaded: https://site.test/final - "Rendered Title"' >&2
printf '# Rendered Title\\n\\nBody the browser built with JavaScript.\\n'
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake obscura on disk, selected through INTERPRETER_OBSCURA, with no keyed backends."""
    program = tmp_path / "obscura"
    program.write_text(_FAKE)
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(program))
    monkeypatch.setenv("FAKE_OBSCURA_LOG", str(log))
    monkeypatch.setenv("OBSCURA_TIMEZONE", "Europe/Paris")
    for key in ("SERPER_API_KEY", "LINKUP_API_KEY", "TAVILY_API_KEY", "FAKE_OBSCURA_FAIL"):
        monkeypatch.delenv(key, raising=False)

    def calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    return SimpleNamespace(program=program, calls=calls)


@pytest.fixture
def web():
    return Web(SimpleNamespace())


def _direct_refused(self, url, **kwargs):
    raise WebToolboxError(f"Could not fetch {url}: HTTPError: 403 Client Error: Forbidden")


# --- the fetch itself -------------------------------------------------------


def test_a_page_comes_back_with_the_title_and_final_url_the_browser_reported(fake, web):
    """The result carries the rendered markdown, the page's title and where it ended up.

    The title and the post-redirect URL are not in the markdown; obscura
    reports them on stderr, and without them every result would be titled with
    the URL that was asked for.
    """
    page = web.fetch("https://site.test/page", backend="obscura")

    assert page.backend == "obscura"
    assert page.title == "Rendered Title"
    assert page.url == "https://site.test/final"
    assert "Body the browser built with JavaScript." in page.content


def test_stealth_is_on_and_placed_before_the_subcommand(fake, web):
    """`--stealth` is passed, and ahead of `fetch`, where obscura reads it.

    It is a global flag. After the subcommand it is not applied, and the
    request goes out with a fingerprint a bot wall refuses, which looks exactly
    like the site being down.
    """
    web.fetch("https://site.test/page", backend="obscura")

    argv = fake.calls()[0]["argv"]
    assert argv.index("--stealth") < argv.index("fetch")
    assert argv[argv.index("--dump") + 1] == "markdown"
    assert argv[-1] == "https://site.test/page"


def test_the_browser_is_given_a_timezone(fake, web):
    """A timezone always reaches obscura; without one its stealth is inconsistent."""
    web.fetch("https://site.test/page", backend="obscura")

    assert fake.calls()[0]["tz"] == "Europe/Paris"


# --- when it is chosen ------------------------------------------------------


def test_a_plain_request_that_works_is_not_followed_by_the_browser(fake, web, monkeypatch):
    """With no API keys, an ordinary page is fetched with one HTTP request and obscura never starts."""
    monkeypatch.setattr(
        Web, "_fetch_direct", lambda self, url, **kw: {"url": url, "title": "Plain", "content": "plain body"}
    )

    page = web.fetch("https://site.test/easy")

    assert page.backend == "direct"
    assert fake.calls() == []


def test_a_refused_request_falls_through_to_the_browser(fake, web, monkeypatch):
    """A 403 from the plain request is followed by obscura, not reported as failure.

    This is the reason the backend exists: the site refused the request's
    fingerprint, not the user.
    """
    monkeypatch.setattr(Web, "_fetch_direct", _direct_refused)

    page = web.fetch("https://site.test/guarded")

    assert page.backend == "obscura"
    assert len(fake.calls()) == 1


def test_asking_for_javascript_goes_to_the_browser_first(fake, web, monkeypatch):
    """`render_js=True` uses obscura before the plain request.

    A JavaScript page answers a plain request with 200 and an empty shell, so
    "try the cheap one first" would succeed with nothing.
    """
    monkeypatch.setattr(Web, "_fetch_direct", lambda self, url, **kw: pytest.fail("the plain request ran first"))

    page = web.fetch("https://site.test/app", render_js=True)

    assert page.backend == "obscura"


def test_search_page_can_use_the_browser(fake, web):
    """`search_page(..., backend="obscura")` finds text in the rendered page."""
    result = web.search_page("https://site.test/page", "JavaScript", backend="obscura")

    assert result.backend == "obscura"
    assert "built with JavaScript" in result.matches[0]["snippet"]


# --- when it cannot -----------------------------------------------------------


def test_not_installed_says_how_to_point_at_it(web, monkeypatch, tmp_path):
    """A missing binary is named, with the setting that locates it."""
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(tmp_path / "nowhere" / "obscura"))

    with pytest.raises(WebToolboxError) as caught:
        web.fetch("https://site.test/page", backend="obscura")

    assert "not installed" in str(caught.value) and "INTERPRETER_OBSCURA" in str(caught.value)


def test_it_is_skipped_in_auto_selection_when_not_installed(web, monkeypatch, tmp_path):
    """Without obscura, a refused plain request is the error the user sees, not a missing-browser one."""
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(tmp_path / "nowhere" / "obscura"))
    for key in ("SERPER_API_KEY", "LINKUP_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(Web, "_fetch_direct", _direct_refused)

    with pytest.raises(WebToolboxError) as caught:
        web.fetch("https://site.test/guarded")

    assert "403" in str(caught.value)
    assert "not installed" not in str(caught.value)


def test_a_failed_navigation_reports_the_browsers_own_reason(fake, web, monkeypatch):
    """A non-zero exit becomes an error carrying obscura's last line, not an empty page."""
    monkeypatch.setenv("FAKE_OBSCURA_FAIL", "net::ERR_NAME_NOT_RESOLVED")

    with pytest.raises(WebToolboxError, match="ERR_NAME_NOT_RESOLVED"):
        web.fetch("https://no-such-host.test/", backend="obscura")


def test_a_browser_that_hangs_is_cut_off(fake, web, monkeypatch):
    """The call is bounded by a wall clock, so a stuck browser cannot hold the code block."""
    import subprocess

    def _hang(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(obscura_module.subprocess, "run", _hang)

    with pytest.raises(WebToolboxError, match="did not finish loading"):
        web.fetch("https://site.test/slow", backend="obscura", timeout=5)


# --- finding the program ----------------------------------------------------


def test_the_configured_path_wins_over_path_lookup(monkeypatch, tmp_path):
    """INTERPRETER_OBSCURA is used as given, ahead of whatever is on PATH."""
    monkeypatch.setenv("INTERPRETER_OBSCURA", str(tmp_path / "mine"))
    monkeypatch.setattr(obscura_module.shutil, "which", lambda name: "/usr/bin/obscura")

    assert obscura_module.obscura_path() == str(tmp_path / "mine")


def test_path_is_searched_when_nothing_is_configured(monkeypatch):
    """With no setting, `obscura` on PATH is found."""
    monkeypatch.delenv("INTERPRETER_OBSCURA", raising=False)
    monkeypatch.setattr(obscura_module.shutil, "which", lambda name: "/usr/local/bin/obscura")

    assert obscura_module.obscura_path() == "/usr/local/bin/obscura"
