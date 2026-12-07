"""Fetching a page through obscura: a headless browser that renders JavaScript and looks like Chrome.

The keyless `direct` backend is one HTTP request. That is refused by anything
behind a bot wall (the request's TLS fingerprint gives it away before a header
is read) and returns an empty shell for a page that builds itself in
JavaScript. obscura is a small headless browser that renders the page and, in
stealth mode, presents a real Chrome fingerprint, so those pages come back as
the markdown a person would have read. It needs no API key and no service.

It is an external program, so everything here is about finding it, running it
with a bound, and reporting plainly when it is not installed.
"""

import os
import re
import shutil
import subprocess

from ..results import WebToolboxError

# Rendering is slower than a plain GET; a page that has not settled by then is
# not going to.
DEFAULT_TIMEOUT = 45

# Where a local build is usually put when it is not on PATH.
_KNOWN_LOCATIONS = ("~/obscura-bin/obscura", "/opt/agent-harness/bin/obscura")

# obscura reports the navigation on stderr: `Page loaded: <final url> - "<title>"`.
_LOADED = re.compile(r'^Page loaded:\s*(\S+)\s+-\s+"(.*)"\s*$', re.MULTILINE)


def obscura_path():
    """The obscura executable to use, or None when there is none.

    INTERPRETER_OBSCURA names it outright (and may point at something that is
    not there, which is reported rather than silently ignored); otherwise PATH,
    then the usual places a local build lives.
    """
    configured = os.environ.get("INTERPRETER_OBSCURA", "").strip()
    if configured:
        return os.path.expanduser(configured)
    found = shutil.which("obscura")
    if found:
        return found
    for candidate in _KNOWN_LOCATIONS:
        candidate = os.path.expanduser(candidate)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _timezone():
    """An IANA zone name for the browser, so its clock agrees with its address.

    Stealth is inconsistent without one: a page can compare the JavaScript
    timezone against the connection's location.
    """
    zone = os.environ.get("OBSCURA_TIMEZONE", "").strip() or os.environ.get("TZ", "").strip()
    if zone:
        return zone
    try:
        with open("/etc/timezone", encoding="utf-8") as handle:
            return handle.read().strip() or None
    except OSError:
        return None


class ObscuraBackend:
    def _obscura_available(self):
        path = obscura_path()
        return bool(path) and os.path.isfile(path)

    def _fetch_obscura(self, url, timeout=DEFAULT_TIMEOUT, stealth=True, wait_until=None, selector=None, **kwargs):
        """Render one URL in obscura and return it as markdown."""
        path = obscura_path()
        if not path or not os.path.isfile(path):
            raise WebToolboxError(
                "The obscura browser is not installed"
                + (f" at {path}" if path else "")
                + ". Put `obscura` on PATH or set INTERPRETER_OBSCURA to its location."
            )
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise WebToolboxError(f"fetch needs an http:// or https:// URL, got: {url!r}")

        # --stealth is a global flag and has to come before the subcommand.
        command = [path]
        if stealth:
            command.append("--stealth")
        command += ["fetch", "--dump", "markdown", "--timeout", str(int(timeout))]
        if wait_until:
            command += ["--wait-until", str(wait_until)]
        if selector:
            command += ["--selector", str(selector)]
        command.append(url)

        env = dict(os.environ)
        zone = _timezone()
        if zone:
            env["OBSCURA_TIMEZONE"] = zone

        try:
            # A wall-clock bound on top of obscura's own: a browser that hangs
            # must not hold the code block until the idle timeout kills it.
            result = subprocess.run(command, capture_output=True, timeout=timeout + 15, env=env)
        except subprocess.TimeoutExpired as error:
            raise WebToolboxError(f"obscura did not finish loading {url} within {int(timeout) + 15}s.") from error
        except OSError as error:
            raise WebToolboxError(f"Could not run obscura ({path}): {error}") from error

        log = result.stderr.decode("utf-8", errors="replace")
        content = result.stdout.decode("utf-8", errors="replace")
        if result.returncode != 0 or not content.strip():
            reason = log.strip().splitlines()[-1] if log.strip() else f"exit code {result.returncode}"
            raise WebToolboxError(f"obscura could not fetch {url}: {reason}")

        loaded = _LOADED.search(log)
        return {
            "url": loaded.group(1) if loaded else url,
            "title": (loaded.group(2).strip() if loaded else "") or url,
            "content": content,
        }
