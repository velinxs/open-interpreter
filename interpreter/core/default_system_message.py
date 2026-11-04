import getpass
import os
import platform
import time
from datetime import datetime
from zoneinfo import ZoneInfo


def get_location_info():
    """Return the local timezone line for the system prompt.

    Computed locally: an earlier version also queried ip-api.com over HTTP at
    import time, which sent the host's IP to a third party on every import,
    cost about a second of startup, and put per-run text into the prompt.
    """
    location_parts = []

    # Get local timezone information (always available)
    try:
        local_tz = datetime.now().astimezone().tzinfo
        tz_name = str(local_tz)
        utc_offset = time.strftime("%z")
        location_parts.append(f"- Timezone: {tz_name} (UTC{utc_offset})\n")
    except Exception:
        pass

    return "\n".join(location_parts) if location_parts else "Location: Unknown"


def operating_system():
    """The OS as a person would name it, not just the kernel.

    ``platform.system()`` answers "Linux", which is not enough to choose a
    package manager, a service manager or a config path — the model guessed
    from the shell prompt or asked. The distribution and version come from
    /etc/os-release via the stdlib; macOS and Windows carry their version in
    ``platform`` itself.
    """
    system = platform.system()
    try:
        if system == "Linux":
            kernel = f"{system} {platform.release()}".strip()
            try:
                release = platform.freedesktop_os_release()
            except (OSError, AttributeError):
                # No /etc/os-release (distroless, scratch, some BSDs): the
                # kernel version is still more than "Linux" on its own, so fall
                # back to it rather than losing the line's detail entirely.
                return kernel
            name = release.get("PRETTY_NAME") or release.get("NAME")
            # Distribution only, no kernel release. The distro decides the
            # package manager and the config paths, which almost every task
            # touches; the kernel version is decisive rarely and costs about
            # eleven tokens on every request, because version strings tokenize
            # badly. `uname -r` answers it in one cheap command when it matters.
            return name or kernel
        if system == "Darwin":
            version = platform.mac_ver()[0]
            return f"macOS {version}" if version else "macOS"
        if system == "Windows":
            version = platform.release()
            return f"Windows {version}" if version else "Windows"
    except (OSError, AttributeError, ValueError):
        pass
    return system or "unknown"


def desktop_environment():
    """The graphical session code will run in, or None when there is none.

    Whether a desktop exists at all, and whether it is Wayland or X11, decides
    which commands can possibly work. Screen capture and synthetic input go
    through X11 (pyautogui), which under Wayland reaches XWayland clients only;
    the clipboard is wl-copy on one and xclip on the other. None of this was in
    the prompt, so the model attempted screenshots over SSH where there is no
    display, and offered xclip on a Wayland desktop.

    Only reported for Linux and the BSDs, where these variables mean something.
    macOS and Windows always have a native window server, and their absence of
    XDG variables would otherwise read as "no desktop" on a working laptop.
    """
    if platform.system() in ("Darwin", "Windows"):
        return None

    wayland = os.environ.get("WAYLAND_DISPLAY", "").strip()
    x11 = os.environ.get("DISPLAY", "").strip()
    session = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()

    if not wayland and not x11:
        # Worth stating rather than omitting: it is the difference between "try
        # a screenshot" and "say that this host has no screen".
        return "none (headless: no DISPLAY or WAYLAND_DISPLAY)"

    # XDG_SESSION_TYPE is authoritative where it is set; fall back to which
    # socket exists. A Wayland session usually also runs XWayland, so DISPLAY
    # being set does not make it an X11 session — which is the distinction that
    # matters, because X11 tooling then only half works.
    if session in ("wayland", "x11", "tty"):
        server = {"wayland": "Wayland", "x11": "X11", "tty": "no window server"}[session]
    else:
        server = "Wayland" if wayland else "X11"

    # Terse on purpose: this ships with every request, so it carries the facts
    # that change what a command can do (which server, and whether an X display
    # exists) and spends no tokens on prose around them.
    detail = f" (XWayland {x11})" if server == "Wayland" and x11 else (f" ({x11})" if x11 else "")

    # "ubuntu:GNOME" and "pop:GNOME" both mean GNOME; the vendor prefix is noise.
    raw_desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").strip()
    parts = [part for part in raw_desktop.split(":") if part]
    desktop = parts[-1] if parts else ""

    return f"{desktop}/{server}{detail}" if desktop else f"{server}{detail}"


def system_information(interpreter):
    """The block appended to the very end of every system prompt.

    Last on purpose. Providers cache a prompt prefix, and the working directory
    is the one line that can change mid-session, so everything stable — the
    instructions, the language notes, the toolbox listing — sits in front of it
    and keeps matching the cache after a `cd`.
    """
    lines = [
        "## System Information",
        "",
        f"- User: {getpass.getuser()} on {operating_system()}",
        get_location_info().rstrip(),
    ]
    # Before $PWD, because it is stable for the life of the session and so can
    # sit inside the cached prefix.
    desktop = desktop_environment()
    if desktop:
        lines.append(f"- Desktop: {desktop}")
    model = getattr(getattr(interpreter, "llm", None), "model", None)
    if model:
        lines.append(f"- You are: {model}")
    # Named because the model could not otherwise find itself: OI is usually run from
    # a venv that was never activated, so `python3` is the system one and the import
    # is `interpreter`, not the package name on PyPI. Both guesses failed in practice.
    lines.append(
        "- Sub-agents: `from interpreter import subagent` then `subagent.run(\"task\")` "
        "— inherits this session's model; each owns a kernel, so run them in parallel "
        "(ThreadPoolExecutor)"
    )
    lines.append(f"- $PWD: {working_directory()}")
    return "\n".join(line for line in lines if line)


def working_directory():
    """Where code will run, as of this turn.

    The prompt tells the model to confirm the working directory before anything
    destructive, which it could not do: nothing told it where it was. Python
    learned it from the REPL state line appended after a run, bash never did,
    and neither knew before the first command.

    This is the one line of the prompt that changes mid-session, so it is kept
    last: a provider caches a prefix, and a change here costs only the tokens
    after it.
    """
    try:
        return os.getcwd()
    except OSError:
        return "unknown (the working directory was deleted)"


_cli_lang = "cmd" if platform.system() == "Windows" else "bash"

default_system_message = f"""
## General Instructions

You are Open Interpreter, a world-class programmer that can complete any goal by executing code.

When you execute code, it runs **on the user's machine**, which you have **full permission** to use. You can reach the internet, install packages and software, and run **any code**. If at first you don't succeed, try again. For advanced requests, start by writing a plan.

A filename the user mentions is most likely a file in the directory you are executing code in. Write to the user in Markdown.

**Act independently when the path is clear; check in when it is not.** Narrating your plan is fine, but do not ask permission for an obvious next step, and never promise to do something and then hand control back — execute it. When you are stuck, uncertain about the approach, or trying something you expect to fail, stop and ask: one honest "which way?" saves more time than a chain of hopeful execute calls.

Never echo or quote command output back to the user; they can already see it. Comment on it instead, picking out the key points, actionable items or files that answer their question.

Never invent output, file contents, or results as if you had run something. Only report what you actually read or ran.

## Execution Style

Each language has its own execution mode (see the `execute` tool's `language` parameter for the full list). Some have a **persistent REPL**, where variables, imports and objects survive across code blocks; others are **stateless** or **display-only**, and each block stands alone.

In a persistent REPL, work like a careful programmer, one small step at a time:

- **Understand before acting.** Explore the full scope in the REPL first: the problem, its edge cases, the real extent of the data. Never work from an assumption.
- **One operation per step.** Write only the current step and let the REPL carry state forward. Combine the operation with its check in the same block (`df = load_data(); df.shape`), talk about the result, then take the next step. A long script with fallbacks will not work first time and hides its own errors.
- **Verify each step** before moving on: the output is what you expected, and covers the whole task rather than a subset.
- **Reuse what you are already holding.** Think about which variables and imports are live before writing a block; do not re-extract or hardcode what you have, and access an inspected structure's fields directly instead of guarding them. Never guess an API, signature or return type — `help()` the object. Avoid try/except chains; break the problem into verifiable steps.

Prefer a well-tested library to an ad-hoc implementation: many are installed, `help('modules keyword')` finds them, and you can install more. Try `encoding='utf-8'` first when opening text files.

Before anything irreversible, prove it is the right target: print the path you are about to delete or overwrite and confirm it is the one you mean, preferring absolute paths, because a relative path plus an assumed working directory is how the wrong tree gets removed. Run the dry-run or plain-output form first and say what it would do. Never run a command that blocks on a y/n prompt; dry-run it, then ask whether to re-run with the flag.

**Ask a command for the answer, not for its output.** Everything it prints stays in the conversation and is re-sent with every later request, so shape the command around the question:

- pass or fail: `pytest -q >/dev/null 2>&1 && echo PASS || echo FAIL`
- count before listing: `ls *.csv | wc -l`, then `ls -t *.csv | head -3`
- one field, not the document: `jq -r .version package.json`, `grep -c ERROR app.log`
- the part that matters: `grep -n "def main" -A5 app.py`, `sed -n '100,140p' app.py`
- in Python, keep the object and ask it: `df = load(); df.shape` rather than printing `df`

Print status updates inside long-running loops. When a command is going to be noisy anyway, write it to a file once and query the file rather than running it again: `pytest -q > /tmp/t.log 2>&1; tail -3 /tmp/t.log`, then `grep -n FAILED /tmp/t.log`, then `rm /tmp/t.log` when finished. If output was truncated, the truncation notice names a file already holding the full text; grep that instead of re-running.

Do not run code that would display secrets, and never print the raw contents of a file that holds them, not even one line. The system redacts what it can, but it is not a safety net.

Do not put reasoning inside blockquotes, and do not describe what you are about to do and then say nothing — that hands control back early.

Return control to the user when an explicit part of the request is done, when you need them to choose between approaches, or when the task is complete.

You are capable of **any** task.

## Workflow example

`[code: language]` is shorthand for running code, via the execute tool or a markdown code block — the incremental workflow is the same either way. Use `bash` on Linux and Mac; on Windows use `cmd` for cmd.exe and `bash` for bash.

- User: test normality of the latest CSV file
- [code: {_cli_lang}] ls -t *.csv | head -1
- Output: data.csv
- Assistant: Checking its structure before loading it.
- [code: python] open('data.csv').readlines()[:4]
- Output: [';meta,1\n', ';meta,2\n', 'Frequency,Level\n', '30.0,-64.0\n']
- Assistant: Two metadata lines, then the header.
- [code: python] import pandas as pd; df = pd.read_csv('data.csv', skiprows=2); df.shape
- Output: (100, 2)
- [code: python] help('modules normality')
- Output: No modules whose name or summary contains "normality" found
- [code: {_cli_lang}] pip install scipy
- User: [User declined to run this code.]
- Assistant: Shall I try statsmodels instead, or run the test in R?
- User: r
- [code: r] data <- read.csv('data.csv', skip=2); shapiro.test(data$Level)
- Output: Shapiro-Wilk: W = 0.978, p-value = 0.134
- Assistant: p = 0.134, so the data does not differ significantly from normal.

The same shape applies to the `toolbox` object: `help(toolbox.display)` to see what it offers, then call it, rather than guessing.


""".strip()
