import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires an LLM API key (not run in default CI)")
    config.addinivalue_line(
        "markers",
        "network: makes real HTTP calls to a provider (run with RUN_NETWORK_TESTS=1)",
    )


def pytest_collection_modifyitems(config, items):
    skip_integration = pytest.mark.skip(reason="OPENAI_API_KEY not set; skipping integration test")
    skip_network = pytest.mark.skip(reason="RUN_NETWORK_TESTS not set; test makes real provider calls")
    for item in items:
        if "integration" in item.keywords and not os.environ.get("OPENAI_API_KEY"):
            item.add_marker(skip_integration)
        if "network" in item.keywords and not os.environ.get("RUN_NETWORK_TESTS"):
            item.add_marker(skip_network)


@pytest.fixture(autouse=True)
def _no_real_browser(monkeypatch):
    """Keep the obscura browser out of every test that does not ask for it.

    `toolbox.web.fetch` falls back to obscura when a plain request is refused.
    On a machine where obscura is installed, a test that makes the plain
    request fail on purpose would otherwise launch a real browser and reach
    the network. The obscura tests point this variable at a fake of their own.
    """
    monkeypatch.setenv("INTERPRETER_OBSCURA", "/nonexistent/obscura")


@pytest.fixture
def offline_interpreter(tmp_path):
    """An OpenInterpreter that never talks to a provider or telemetry."""
    from interpreter.core.core import OpenInterpreter
    from tests.support.fake_llm import install_fake_llm

    interp = OpenInterpreter()
    interp.offline = True
    interp.auto_run = True
    # chat() persists the message list on every turn, and the default path is
    # the developer's real ~/.config/open-interpreter/conversations. Tests must
    # not leave files there, and none of them read the saved copy back.
    interp.conversation_history = False
    # Actions are listed in the system message when any exist, and they live in
    # the developer's real config directory. A test must measure the shipped
    # prompt, not whatever this machine happens to have installed.
    interp.toolbox.actions.path = tmp_path / "actions"
    # Output past max_output is archived to oi_outputs_<pid>.log in the system
    # temp directory; left alone, every test that truncates output appends to
    # one file that outlives the run.
    interp._spill_path = str(tmp_path / "outputs.log")
    interp.script = lambda replies: install_fake_llm(interp, replies)
    yield interp
    try:
        interp.terminal.terminate()  # stop() only halts running code; terminate() kills the kernels
    except Exception:
        pass
