"""A browser the model can hold open: obscura, driven over the DevTools protocol.

`toolbox.web.fetch` reads one page and forgets it. This keeps one page open
across code blocks, for the tasks that need several steps in the same session:
log in, click through, fill a form, read what appeared.

obscura is a small headless browser with a real Chrome fingerprint. It is
started on first use (`obscura serve`, on a free local port), spoken to over
its CDP websocket, and stopped when the session ends. Nothing here appears on
a screen: for a browser the model can *see* and click with the mouse, launch
one on the desktop-control screen instead.

Everything returned is sized for a model's context: `read()` gives text, not a
DOM, and stops at a limit with a pointer to narrowing it.
"""

import atexit
import base64
import contextlib
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
import weakref

from ..web.backends.obscura import _timezone, obscura_path

READY_TIMEOUT_SECONDS = 20
LOAD_TIMEOUT_SECONDS = 30
DEFAULT_READ_CHARS = 4000

_LIVE = weakref.WeakSet()


@atexit.register
def _close_all():
    for browser in list(_LIVE):
        browser.close()


class BrowserError(RuntimeError):
    """The browser could not do what was asked; the message says what to change."""


# Find one element by CSS selector, or failing that by its visible text, the
# way a person would name it. Interactive elements are preferred for a text
# match so "Sign in" finds the button and not the paragraph that mentions it.
_LOCATE = """
(target) => {
  let el = null;
  try { el = document.querySelector(target); } catch (e) {}
  if (!el) {
    const want = target.trim().toLowerCase();
    const text = (e) => (e.innerText || e.value || e.getAttribute('aria-label') || e.placeholder || '').trim().toLowerCase();
    const pools = [
      'a,button,input,select,textarea,[role=button],[role=link],[onclick],label,summary',
      '*',
    ];
    for (const pool of pools) {
      const all = [...document.querySelectorAll(pool)];
      el = all.find((e) => text(e) === want) || all.find((e) => text(e).includes(want) && e.children.length === 0);
      if (el) break;
    }
  }
  return el;
}
"""


# The page as text a person would recognise: one line per block, and form
# fields shown as `[label: value]` so a form can be read before it is filled.
# innerText is not used because obscura's runs blocks together with no break
# ("WelcomePrice: 42 EUR"), which loses exactly the structure a reader needs.
_TEXT = """
(root) => {
  const BLOCK = new Set('P,DIV,H1,H2,H3,H4,H5,H6,LI,TR,BR,HR,SECTION,ARTICLE,HEADER,FOOTER,NAV,MAIN,FORM,PRE,BLOCKQUOTE,TABLE,UL,OL,DT,DD,LABEL,BUTTON'.split(','));
  const SKIP = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG']);
  const out = [];
  const walk = (node) => {
    if (node.nodeType === 3) { out.push(node.nodeValue); return; }
    if (node.nodeType !== 1 || SKIP.has(node.tagName.toUpperCase())) return;
    const tag = node.tagName.toUpperCase();
    const block = BLOCK.has(tag);
    if (block) out.push('\\n');
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      if (node.type !== 'hidden') {
        const name = node.placeholder || node.getAttribute('aria-label') || node.name || node.type || tag.toLowerCase();
        out.push(' [' + name + (node.value ? ': ' + node.value : '') + '] ');
      }
    }
    for (const child of node.childNodes) walk(child);
    if (block) out.push('\\n');
  };
  walk(root);
  return out.join('').replace(/[ \\t\\r]+/g, ' ').replace(/ ?\\n ?/g, '\\n').replace(/\\n+/g, '\\n').trim();
}
"""


class Browser:
    def __init__(self, toolbox):
        self.toolbox = toolbox
        # Settings a profile may change before first use.
        self.stealth = True
        self.proxy = None
        self.storage_dir = None  # keep cookies and logins between sessions
        self.allow_private_network = False  # localhost and LAN addresses are refused by default
        self._process = None
        self._connection = None  # owns the websocket's lifetime
        self._socket = None
        self._session = None  # the CDP session attached to our page
        self._port = None
        self._next_id = 0
        self._ready_file = None

    # --- lifecycle ----------------------------------------------------------

    def _start(self):
        """Start obscura and open one tab. Called by the first method that needs a page."""
        path = obscura_path()
        if not path or not os.path.isfile(path):
            raise BrowserError(
                "toolbox.browser needs the obscura browser, which is not installed"
                + (f" at {path}" if path else "")
                + ". Put `obscura` on PATH or set INTERPRETER_OBSCURA. For a single page, toolbox.web.fetch(url) "
                "works without it."
            )
        try:
            from websockets.sync.client import connect
        except ImportError as error:  # arrives with litellm; say so plainly if it ever does not
            raise BrowserError("toolbox.browser needs the `websockets` package.") from error

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self._port = probe.getsockname()[1]
        handle, self._ready_file = tempfile.mkstemp(prefix="oi-obscura-", suffix=".ready")
        os.close(handle)
        os.unlink(self._ready_file)

        # --stealth and friends are global flags and go before the subcommand.
        command = [path]
        if self.stealth:
            command.append("--stealth")
        if self.proxy:
            command += ["--proxy", str(self.proxy)]
        if self.storage_dir:
            command += ["--storage-dir", os.path.expanduser(str(self.storage_dir))]
        if self.allow_private_network:
            command.append("--allow-private-network")
        command += ["serve", "-p", str(self._port), "--ready-file", self._ready_file, "--quiet"]

        env = dict(os.environ)
        zone = _timezone()
        if zone:
            env["OBSCURA_TIMEZONE"] = zone
        self._process = subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        _LIVE.add(self)

        deadline = time.monotonic() + READY_TIMEOUT_SECONDS
        while not (os.path.exists(self._ready_file) and os.path.getsize(self._ready_file) > 0):
            if self._process.poll() is not None:
                self.close()
                raise BrowserError("obscura exited while starting. Run `obscura serve` by hand to see why.")
            if time.monotonic() > deadline:
                self.close()
                raise BrowserError(f"obscura did not become ready within {READY_TIMEOUT_SECONDS}s.")
            time.sleep(0.05)

        # One connection to the browser, then a page of our own on it. obscura
        # answers page commands only inside a session attached to a target
        # ("No page for session" otherwise), which is also how Chrome's flat
        # protocol works, so the same three steps drive either.
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/json/version", timeout=10) as response:
                endpoint = json.load(response)["webSocketDebuggerUrl"]
            self._connection = contextlib.ExitStack()
            self._socket = self._connection.enter_context(connect(endpoint, max_size=None, open_timeout=10))
            target = self._cdp("Target.createTarget", url="about:blank")["targetId"]
            self._session = self._cdp("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        except (OSError, ValueError, KeyError) as error:
            self.close()
            raise BrowserError(f"obscura started but could not be driven: {error}") from error

    def _cdp(self, method, **params):
        """Send one DevTools command and return its result."""
        if self._socket is None:
            self._start()
        self._next_id += 1
        message = {"id": self._next_id, "method": method, "params": params}
        if self._session:
            message["sessionId"] = self._session
        self._socket.send(json.dumps(message))
        while True:
            message = json.loads(self._socket.recv(timeout=LOAD_TIMEOUT_SECONDS + 15))
            if message.get("id") == self._next_id:  # anything else is an event we did not ask about
                if "error" in message:
                    raise BrowserError(f"{method} failed: {message['error'].get('message', message['error'])}")
                return message.get("result", {})

    def close(self):
        """Close the browser. The next call starts a fresh one."""
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                pass
        self._connection = self._socket = self._session = None
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None
        if self._ready_file and os.path.exists(self._ready_file):
            os.unlink(self._ready_file)
        self._ready_file = None
        _LIVE.discard(self)

    quit = close  # the name the Selenium version used

    # --- what the model calls -----------------------------------------------

    def eval(self, javascript):
        """Run JavaScript in the page and return its value. Promises are awaited."""
        # Not Python's eval: nothing is evaluated in this process. The string is
        # sent to the browser's page over CDP (Runtime.evaluate), which is what
        # driving a page means. It runs with the page's privileges, and the code
        # block that calls it has already been through the session's approval.
        result = self._cdp("Runtime.evaluate", expression=javascript, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            reason = (details.get("exception") or {}).get("description") or details.get("text") or "error"
            raise BrowserError(f"JavaScript failed: {reason}")
        return (result.get("result") or {}).get("value")

    def _wait_for_load(self, timeout=LOAD_TIMEOUT_SECONDS):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if self.eval("document.readyState") == "complete":
                    return
            except BrowserError:
                pass  # mid-navigation: the old page's context is gone and the new one is not up yet
            time.sleep(0.1)

    def _where(self):
        return self.eval("document.title + ' <' + location.href + '>'")

    def open(self, url):
        """Go to a URL in the session's page. Returns the page's title and final address."""
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise BrowserError(f"open() needs an http:// or https:// URL, got: {url!r}")
        result = self._cdp("Page.navigate", url=url)
        if result.get("errorText"):
            raise BrowserError(f"Could not open {url}: {result['errorText']}")
        self._wait_for_load()
        return self._where()

    go_to_url = open  # the name the Selenium version used

    def read(self, find=None, selector=None, max_chars=DEFAULT_READ_CHARS):
        """The page's visible text. `selector` narrows it to one element; `find` returns only lines containing a term."""
        text = self.eval(
            f"(() => {{ const el = {json.dumps(selector)} ? document.querySelector({json.dumps(selector)}) "
            f": document.body; return el ? ({_TEXT})(el) : null; }})()"
        )
        if text is None:
            raise BrowserError(f"Nothing on the page matches the selector {selector!r}.")
        if find:
            wanted = find.lower()
            lines = [line.strip() for line in text.splitlines() if wanted in line.lower()]
            if not lines:
                return f"No line on the page contains {find!r}."
            text = "\n".join(lines)
        if len(text) > max_chars:
            return (
                text[:max_chars] + f"\n[{len(text) - max_chars} more characters. Narrow with find=... or selector=..., "
                "or raise max_chars.]"
            )
        return text

    def links(self, contains=None, limit=40):
        """Links on the page as `text -> url` lines, optionally only those mentioning a term."""
        found = self.eval(
            "[...document.querySelectorAll('a[href]')].map(a => [(a.innerText || '').trim().slice(0, 80), a.href])"
        )
        rows = [f"{text or '(no text)'} -> {href}" for text, href in found or []]
        if contains:
            rows = [row for row in rows if contains.lower() in row.lower()]
        extra = f"\n[{len(rows) - limit} more; pass contains=... to narrow]" if len(rows) > limit else ""
        return "\n".join(rows[:limit]) + extra if rows else "No matching links."

    def click(self, target):
        """Click an element named by CSS selector or by its visible text. Returns where the page is afterwards."""
        clicked = self.eval(
            f"(() => {{ const el = ({_LOCATE})({json.dumps(target)});"
            " if (!el) return null; el.scrollIntoView({block: 'center'}); el.click();"
            " return (el.innerText || el.value || el.tagName).trim().slice(0, 60); })()"
        )
        if clicked is None:
            raise BrowserError(
                f"Nothing on the page matches {target!r}. Use read() or links() to see what is there, "
                "then pass its exact text or a CSS selector."
            )
        time.sleep(0.2)  # let a navigation the click started begin, so the wait below sees it
        self._wait_for_load()
        return f"clicked {clicked!r}; now at {self._where()}"

    def type(self, target, text, submit=False):
        """Type into a field named by CSS selector or by its label/placeholder. `submit=True` presses Enter after."""
        filled = self.eval(
            f"(() => {{ const el = ({_LOCATE})({json.dumps(target)}); if (!el) return false;"
            " el.focus();"
            " const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;"
            " const setter = Object.getOwnPropertyDescriptor(proto, 'value');"
            f" if (setter && setter.set) setter.set.call(el, {json.dumps(text)}); else el.value = {json.dumps(text)};"
            " el.dispatchEvent(new Event('input', {bubbles: true}));"
            " el.dispatchEvent(new Event('change', {bubbles: true}));"
            + (
                " if (el.form) { el.form.requestSubmit ? el.form.requestSubmit() : el.form.submit(); }"
                " else { el.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true})); }"
                if submit
                else ""
            )
            + " return true; })()"
        )
        if not filled:
            raise BrowserError(f"No field on the page matches {target!r}. Use read() to see the form's labels.")
        if submit:
            time.sleep(0.2)
            self._wait_for_load()
            return f"typed and submitted; now at {self._where()}"
        return "typed"

    def solve_captcha(self):
        """Solve the reCAPTCHA or Turnstile on the current page through 2captcha (a paid service), then submit the form yourself."""
        from .captcha import CaptchaError, solve_on_page

        try:
            return solve_on_page(self)
        except CaptchaError as error:
            raise BrowserError(str(error)) from error

    def screenshot(self, path=None):
        """Save a PNG of the page and return its path (pass it to view_image to look at it)."""
        try:
            data = self._cdp("Page.captureScreenshot", format="png").get("data")
        except BrowserError as error:
            # A build of obscura without its render feature has no pixels to
            # capture; say what the alternatives are rather than just failing.
            raise BrowserError(
                f"This obscura build cannot take screenshots ({error}). Use read() for the page's text, or "
                "open the page in a real browser on the desktop-control screen to look at it."
            ) from error
        if not data:
            raise BrowserError("The browser returned no screenshot.")
        if path is None:
            handle, path = tempfile.mkstemp(prefix="oi-browser-", suffix=".png")
            os.close(handle)
        with open(os.path.expanduser(path), "wb") as image:
            image.write(base64.b64decode(data))
        return path
