"""Solving a captcha on the browser's current page through the 2captcha service.

Three steps: find the widget and its site key in the page, have 2captcha
produce a token for that key and URL, put the token where the page's own
script would have put it. Supported: reCAPTCHA v2 and Cloudflare Turnstile,
the two task types this was written against in 2captcha's API documentation
(`RecaptchaV2TaskProxyless`, `TurnstileTaskProxyless`).

Every solve is a paid request to a third party and sends the page's address
and site key off the machine. So it is off unless an API key is configured,
the key is read from the environment and never written into anything the
model sees, and the result reports what the service charged.

Not exercised against the live service by the test suite: that needs a paid
key. The request and response shapes follow the documentation as read on
2026-12-07.
"""

import os
import time

API = "https://api.2captcha.com"
KEY_VARIABLE = "TWOCAPTCHA_API_KEY"
TASK_TYPES = {"recaptcha": "RecaptchaV2TaskProxyless", "turnstile": "TurnstileTaskProxyless"}

# The service asks for at least five seconds between polls.
POLL_SECONDS = 5
SOLVE_TIMEOUT_SECONDS = 180

# Which widget is on the page, and its site key. Turnstile keys start `0x`,
# reCAPTCHA keys `6L`, which settles a bare [data-sitekey] with no class.
FIND = """
(() => {
  const key = (el) => el && el.getAttribute('data-sitekey');
  let el = document.querySelector('.cf-turnstile[data-sitekey]');
  if (key(el)) return {kind: 'turnstile', sitekey: key(el)};
  el = document.querySelector('.g-recaptcha[data-sitekey]');
  if (key(el)) return {kind: 'recaptcha', sitekey: key(el), invisible: el.getAttribute('data-size') === 'invisible'};
  el = document.querySelector('[data-sitekey]');
  if (key(el)) return {kind: key(el).startsWith('0x') ? 'turnstile' : 'recaptcha', sitekey: key(el)};
  for (const frame of document.querySelectorAll('iframe[src]')) {
    const src = frame.getAttribute('src');
    if (/recaptcha\\/(api2|enterprise)\\//.test(src)) {
      const k = new URL(src, location.href).searchParams.get('k');
      if (k) return {kind: 'recaptcha', sitekey: k};
    }
    if (src.includes('challenges.cloudflare.com')) {
      const m = src.match(/(0x[0-9A-Za-z_-]{10,})/);
      if (m) return {kind: 'turnstile', sitekey: m[1]};
    }
  }
  return null;
})()
"""

# Put the token in the field the widget would have filled, creating it if the
# page has not rendered one, then call the callback the page registered.
INJECT = """
((kind, token) => {
  const name = kind === 'turnstile' ? 'cf-turnstile-response' : 'g-recaptcha-response';
  let fields = [...document.querySelectorAll(`[name="${name}"], #${name}`)];
  if (!fields.length) {
    const field = document.createElement(kind === 'turnstile' ? 'input' : 'textarea');
    field.name = name; field.type = 'hidden'; field.style.display = 'none';
    (document.querySelector('form') || document.body).appendChild(field);
    fields = [field];
  }
  for (const field of fields) { field.value = token; field.innerHTML = token; }
  const widget = document.querySelector(kind === 'turnstile' ? '.cf-turnstile' : '.g-recaptcha');
  const callback = widget && widget.getAttribute('data-callback');
  if (callback && typeof window[callback] === 'function') { window[callback](token); return 'callback'; }
  return 'field';
})
"""


class CaptchaError(RuntimeError):
    """The captcha was not solved; the message says why and what it cost, if anything."""


def api_key():
    """The 2captcha key from the environment, or None. It is never read from anywhere a model writes."""
    return os.environ.get(KEY_VARIABLE, "").strip() or None


def _post(path, payload, timeout=30):
    import requests

    try:
        response = requests.post(f"{API}/{path}", json=payload, timeout=timeout)
        return response.json()
    except Exception as error:  # network failure or a non-JSON reply
        raise CaptchaError(f"Could not reach 2captcha ({path}): {type(error).__name__}: {error}") from error


def request_token(kind, sitekey, page_url, key, invisible=False):
    """Ask 2captcha for a token. Returns (token, cost as the service reported it, or None)."""
    task = {"type": TASK_TYPES[kind], "websiteURL": page_url, "websiteKey": sitekey}
    if kind == "recaptcha" and invisible:
        task["isInvisible"] = True
    created = _post("createTask", {"clientKey": key, "task": task})
    if created.get("errorId") or "taskId" not in created:
        reason = created.get("errorDescription") or created.get("errorCode") or created
        raise CaptchaError(f"2captcha refused the task: {reason}")

    deadline = time.monotonic() + SOLVE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
        result = _post("getTaskResult", {"clientKey": key, "taskId": created["taskId"]})
        if result.get("errorId"):
            reason = result.get("errorDescription") or result.get("errorCode") or result
            raise CaptchaError(f"2captcha could not solve it: {reason}")
        if result.get("status") == "ready":
            solution = result.get("solution") or {}
            token = solution.get("token") or solution.get("gRecaptchaResponse")
            if not token:
                raise CaptchaError("2captcha reported the task ready but returned no token.")
            return token, result.get("cost")
    raise CaptchaError(f"2captcha did not return a token within {SOLVE_TIMEOUT_SECONDS}s.")


def solve_on_page(browser):
    """Find, solve and fill the captcha on `browser`'s current page. Returns a one-line report."""
    key = api_key()
    if not key:
        raise CaptchaError(
            f"Captcha solving is off: set {KEY_VARIABLE} to a 2captcha API key in the environment "
            "Open Interpreter is started from. Each solve is a paid request to that service."
        )
    found = browser.eval(FIND)
    if not found:
        raise CaptchaError(
            "No reCAPTCHA or Turnstile widget was found on this page. If the page shows a different "
            "kind of challenge, this cannot solve it."
        )
    page_url = browser.eval("location.href")
    token, cost = request_token(found["kind"], found["sitekey"], page_url, key, found.get("invisible", False))
    how = browser.eval(f"({INJECT})({found['kind']!r}, {token!r})")
    charged = f", cost ${cost}" if cost else ""
    # The token itself is not returned: it is useless once spent, and returning
    # it would put a few hundred characters of noise into the conversation.
    return (
        f"solved the {found['kind']} captcha{charged}; token placed "
        f"{'through the page callback' if how == 'callback' else 'in the form field'}. Submit the form now."
    )
