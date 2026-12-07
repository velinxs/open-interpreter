import atexit
import os
import platform
import time
import weakref

from ..utils.recipient_utils import parse_for_recipient
from .languages.applescript import AppleScript
from .languages.augeas import Augeas
from .languages.bash import Bash
from .languages.cmd import Cmd
from .languages.html import HTML
from .languages.java import Java
from .languages.javascript import JavaScript
from .languages.perl import Perl
from .languages.powershell import PowerShell
from .languages.python import Python
from .languages.r import R
from .languages.react import React
from .languages.ruby import Ruby


def _sync_active_line_detection_env(interpreter):
    """
    Keep INTERPRETER_ACTIVE_LINE_DETECTION in sync with interpreter.highlight_active_line.

    highlight_active_line in default.yaml controls both:
      - UI highlighting in code blocks (CodeBlock)
      - Whether preprocessors inject ##active_line## markers into executed code
    """
    enabled = True
    if hasattr(interpreter, "highlight_active_line") and interpreter.highlight_active_line is not None:
        enabled = bool(interpreter.highlight_active_line)
    os.environ["INTERPRETER_ACTIVE_LINE_DETECTION"] = "true" if enabled else "false"


# Every language that can be run. Only a few are offered by default (below);
# the rest are one profile line away.
ALL_LANGUAGES = [Python, Bash, PowerShell, Cmd, JavaScript, Ruby, R, Perl, Java, AppleScript, Augeas, HTML, React]


def _default_terminal_languages():
    """The languages a session offers unless a profile says otherwise.

    Python and the platform's shell. The `execute` tool describes every
    offered language to the model on every request, and each language with a
    note of its own adds it to the system prompt: with all twelve registered
    that was about 430 tokens of schema plus a paragraph about React, sent with
    every request of every session, to advertise Java and AppleScript to a
    model doing systems work on Linux. A profile brings any of the others back
    with `toolbox: {languages: [python, bash, r]}`.
    """
    if platform.system() == "Windows":
        return [Python, PowerShell, Cmd, Bash]
    return [Python, Bash]


def languages_named(names):
    """The language classes for a list of names, in the order given.

    Chosen from ALL_LANGUAGES, not from whatever is currently offered, so the
    setting can add a language as well as remove one. An unknown name is an
    error that lists the real ones: silently dropping it would leave a profile
    that asked for `javascript` wondering why the model says it has no such
    language.
    """
    by_name = {language.name.lower(): language for language in ALL_LANGUAGES}
    chosen, unknown = [], []
    for name in names:
        language = by_name.get(str(name).lower())
        if language is None:
            unknown.append(str(name))
        elif language not in chosen:
            chosen.append(language)
    if unknown:
        raise ValueError(f"Unknown language(s): {', '.join(unknown)}. Available: {', '.join(sorted(by_name))}.")
    return chosen


# Every live Terminal, so the process can shut their kernels and shells down at
# exit. A WeakSet keeps this registry from extending any Terminal's lifetime.
_LIVE_TERMINALS = weakref.WeakSet()


def _terminate_live_terminals():
    for terminal in list(_LIVE_TERMINALS):
        try:
            terminal.terminate()
        except Exception:
            pass  # exit must never fail because a runtime was already gone


atexit.register(_terminate_live_terminals)

# A forked child inherits this registry, but every terminal in it belongs to the
# parent. Without this, an ordinary child exit runs the hook above and shuts down
# the parent's Jupyter kernels and shells — the parent's session dies because
# something unrelated forked and returned. Nothing in this package forks, but
# anything running in-process can (multiprocessing's default start method is
# fork on Linux). Guarded because register_at_fork does not exist on Windows.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_LIVE_TERMINALS.clear)


class Terminal:
    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.languages = _default_terminal_languages()
        self._active_languages = {}
        _LIVE_TERMINALS.add(self)

    def _build_import_toolbox_api_code(self):
        """
        Build the snippet that imports the Toolbox API into the kernel.

        The kernel's working directory is the directory the CLI was started
        from, and the kernel puts that directory on its sys.path. If the CLI
        is launched from inside a *different* open-interpreter checkout (for
        example the `main` branch repo, whose `interpreter` package has a
        `computer` object rather than `toolbox` and no `ai2`), the kernel's
        `from interpreter import interpreter, ai2` would import that wrong
        copy and the injection would fail, leaving `toolbox` undefined.

        Prepending the parent process's own interpreter package directory to
        sys.path makes the kernel import the exact same package the CLI is
        running, regardless of what folder it was started from.

        The trailing print is a sentinel: it lets the caller detect whether
        the injection actually succeeded before marking it as done.
        """
        import importlib

        interpreter_module = importlib.import_module("interpreter")
        interpreter_pkg_dir = os.path.dirname(os.path.dirname(interpreter_module.__file__))
        return f"""
import os
os.environ["INTERPRETER_TOOLBOX_API"] = "False" # To prevent infinite recurring injection of the toolbox API
import sys
_pkg_dir = {interpreter_pkg_dir!r}
# Always re-insert: the package dir may already be on sys.path (e.g. via an
# editable install's .pth), but the kernel's working directory — or anything
# else — may precede it, and the FIRST matching entry wins for imports.
sys.path.insert(0, _pkg_dir)
import time
import datetime
from interpreter import interpreter, ai2

toolbox = interpreter.toolbox
print("__TOOLBOX_API_IMPORTED__")
""".strip()

    def get_language(self, language):
        for lang in self.languages:
            if language.lower() == lang.name.lower():
                return lang
        return None

    def get_language_instance(self, language):
        """Return the live language instance for `language`, or None if not created yet.

        Only instances already created by run/_streaming_run are returned.
        Instantiating here could eagerly boot a Python kernel or probe for an
        executable, so callers should only inspect (not create) state. There is
        no tracking state to strip against before a language's first run anyway.
        """
        return self._active_languages.get(language)

    def run(self, language, code, stream=False, display=False):
        if language == "python":
            if (
                self.interpreter.toolbox.import_toolbox_api
                and not self.interpreter.toolbox._has_imported_toolbox_api
                and ("toolbox" in code or "ai2" in code)
                and os.getenv("INTERPRETER_TOOLBOX_API", "True") != "False"
            ):
                # Mark as imported *before* running the injection, so the
                # injection's own recursive `self.run` (its code contains
                # "toolbox") doesn't re-trigger itself. If the injection fails
                # (e.g. the kernel imported the wrong copy of the package),
                # restore the flag so the next toolbox use retries instead of
                # silently leaving `toolbox` undefined, which would surface
                # later as a confusing `NameError: name 'toolbox' is not defined`.
                self.interpreter.toolbox._has_imported_toolbox_api = True
                # Give it access to the toolbox via Python
                time.sleep(0.5)
                results = self.run(
                    language="python",
                    code=self._build_import_toolbox_api_code(),
                    display=self.interpreter.toolbox.verbose,
                )
                if not any(
                    "__TOOLBOX_API_IMPORTED__" in chunk.get("content", "")
                    for chunk in results
                    if chunk.get("format") == "output"
                ):
                    self.interpreter.toolbox._has_imported_toolbox_api = False

        if stream == False:
            # If stream == False, *pull* from _streaming_run.
            output_messages = []
            for chunk in self._streaming_run(language, code, display=display):
                if chunk.get("format") != "active_line":
                    # Should we append this to the last message, or make a new one?
                    if (
                        output_messages != []
                        and output_messages[-1].get("type") == chunk["type"]
                        and output_messages[-1].get("format") == chunk["format"]
                    ):
                        output_messages[-1]["content"] += chunk["content"]
                    else:
                        output_messages.append(chunk)
            return output_messages

        elif stream == True:
            # If stream == True, replace this with _streaming_run.
            return self._streaming_run(language, code, display=display)

    def _streaming_run(self, language, code, display=False):
        start_time = time.time()
        _sync_active_line_detection_env(self.interpreter)

        if language not in self._active_languages:
            # Get the language. Pass in self.interpreter *if it takes a single argument>
            # but pass in nothing if not. This makes custom languages easier to add / understand.
            lang_class = self.get_language(language)
            if lang_class is None:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": f"Unknown language: {language!r}. Use cmd, bash, or powershell on Windows; bash on Linux/Mac.",
                }
                return
            if lang_class.__init__.__code__.co_argcount > 1:
                instance = lang_class(self.interpreter)
            else:
                instance = lang_class()
            # Languages that shell out do not take the interpreter, so the setting
            # is handed over here rather than through every subclass constructor.
            instance.python_path = getattr(self.interpreter, "python_path", None)
            # Their run-time preprocessing (the redundant-cd strip) consults
            # interpreter.strip_redundant_code, so give them a back-reference
            # for the same reason — but never shadow a real one.
            if not hasattr(instance, "interpreter"):
                instance.interpreter = self.interpreter
            self._active_languages[language] = instance
        try:
            for chunk in self._active_languages[language].run(code):
                # self.format_to_recipient can format some messages as having a certain recipient.
                # Here we add that to the LMC messages:
                if chunk["type"] == "console" and chunk.get("format") == "output":
                    # Add timing to the end of the output
                    if "end" in chunk:
                        elapsed = round(time.time() - start_time, 2)
                        chunk["content"] = f"{chunk['content'].strip()}\n\nTime elapsed: {elapsed}s"

                    recipient, content = parse_for_recipient(chunk["content"])
                    if recipient:
                        chunk["recipient"] = recipient
                        chunk["content"] = content

                    # Sometimes, we want to hide the traceback to preserve tokens.
                    # (is this a good idea?)
                    if "@@@HIDE_TRACEBACK@@@" in content:
                        chunk["content"] = "Stopping execution.\n\n" + content.split("@@@HIDE_TRACEBACK@@@")[-1].strip()

                    yield chunk

                    if display and chunk.get("format") != "active_line" and chunk.get("content"):
                        print(chunk["content"], end="")

                else:
                    yield chunk

        except GeneratorExit:
            self.stop()

    def stop(self):
        for language in self._active_languages.values():
            language.stop()

    def terminate(self):
        for language_name in list(self._active_languages.keys()):
            language = self._active_languages[language_name]
            if language:  # Not sure why this is None sometimes. We should look into this
                language.terminate()
            del self._active_languages[language_name]
