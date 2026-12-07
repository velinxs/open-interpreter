"""The `[Python REPL State: …]` line: shown when it has news, bounded, and always tracked.

After every Python call the kernel reports its working directory, imports and
variables. The model needs that when it changes. It does not need thirty
identical copies of it in every later request, which is what appending it
after each call produced, nor a variable list that grows without limit.
"""

from types import SimpleNamespace

import pytest

from interpreter.core.terminal.languages import python_state
from interpreter.core.terminal.languages.jupyter_language import JupyterLanguage

STATE = "[Python REPL State:"


@pytest.fixture
def kernel():
    """A real kernel, because the state line is produced by code running in one."""
    interpreter = SimpleNamespace(
        llm=SimpleNamespace(supports_vision=False),
        verbose=False,
        debug=False,
        toolbox=SimpleNamespace(_has_imported_toolbox_api=False, import_toolbox_api=False),
    )
    language = JupyterLanguage(interpreter)
    yield language
    language.terminate()


def _run(language, code):
    return "".join(str(chunk.get("content") or "") for chunk in language.run(code) if chunk.get("format") == "output")


@pytest.mark.timeout(120)
def test_the_state_line_appears_when_something_changed_and_not_otherwise(kernel):
    """A call that changes the namespace shows the line; calls that only print do not repeat it.

    Each copy stays in history and is re-sent with every later request, so a
    session of thirty calls that only inspected things carried thirty copies
    of an identical line.
    """
    first = _run(kernel, "total = 6 * 7")
    assert STATE in first and "Variables: total" in first

    assert STATE not in _run(kernel, "print(total)")
    assert STATE not in _run(kernel, "print(total + 1)")

    changed = _run(kernel, "label = 'x'")
    assert "Variables: total, label" in changed


@pytest.mark.timeout(120)
def test_an_unchanged_state_is_still_repeated_now_and_then(kernel, monkeypatch):
    """After enough quiet calls the line is shown again.

    Old turns are trimmed out of long conversations. Without a repeat, a
    session that set its variables early and then only read them would end up
    with no state line left anywhere in what the model can see.
    """
    monkeypatch.setattr(python_state, "STATE_REPEAT_EVERY", 3)
    assert STATE in _run(kernel, "total = 1")

    shown = [STATE in _run(kernel, "print(total)") for _ in range(3)]

    assert shown == [False, False, True]


@pytest.mark.timeout(120)
def test_imports_are_tracked_even_when_the_line_is_not_shown(kernel):
    """The client keeps reading the kernel's imports on calls where the model sees no state line.

    The redundant-import stripper depends on that list. If suppressing the
    line also stopped the bookkeeping, an import the model repeats would stop
    being recognised as already live.
    """
    _run(kernel, "import json")
    assert "json" in kernel.imported_modules
    kernel.imported_modules = set()

    quiet = _run(kernel, "print(1)")

    assert STATE not in quiet
    assert "json" in kernel.imported_modules


@pytest.mark.timeout(120)
def test_long_variable_lists_show_only_the_most_recent_names(kernel):
    """Past the limit the list shows the newest names and counts the rest.

    The list used to be unbounded, so an exploratory session's state line grew
    with every scratch variable. The newest are kept because they are the ones
    still in use.
    """
    limit = python_state.STATE_NAME_LIMIT
    names = [f"v{n:03d}" for n in range(limit + 12)]

    line = _run(kernel, "; ".join(f"{name} = {n}" for n, name in enumerate(names)))

    assert f"Variables: (12 earlier) {names[12]}" in line
    assert names[-1] in line and f"{names[0]}," not in line


@pytest.mark.timeout(120)
def test_a_restarted_kernel_shows_its_state_again(kernel):
    """After a restart the next call reports the new, empty namespace.

    Otherwise an unchanged-looking line would be suppressed and the model
    would go on believing its old variables exist.
    """
    _run(kernel, "total = 1")
    assert STATE not in _run(kernel, "print(total)")

    kernel._forget_kernel_state()

    assert STATE in _run(kernel, "print(total)")
