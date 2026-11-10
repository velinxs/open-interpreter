"""The system prompt: size, and that it is identical on every request.

The prompt is the largest fixed cost of a session (it is re-sent with every
request), and an identical prefix is what lets a provider serve it from its
prompt cache. A rule change is fine; growth and per-turn variation are not.
"""

import os
import shutil
import tempfile

import tiktoken

from tests.support.fake_llm import install_fake_llm
from tests.support.scripted_session import SCRIPT

# Includes the per-language notes appended after the base prompt. The budget is
# a guard against drift, not a target: it buys the worked command shapes in
# Execution Style and the line naming the running model, both of which earn
# their tokens back (one truncated output costs ~700 tokens and rides along in
# every later request; without the model line the model invents an answer when
# asked what it runs on). Raise it only for a stated addition, never to make a
# red test green.
#
# 1650 -> 1665 for the distribution and desktop lines (+21 tokens measured:
# "Ubuntu 26.04.1 LTS" and "GNOME/Wayland (XWayland :0)"). The addition pays
# for itself in avoided turns rather than in prompt size: without them the
# model probes. A real session spent twelve turns discovering it could not
# screenshot a Wayland desktop, and "Linux" alone does not choose between apt,
# dnf and pacman. Both lines are stable for the session, so they sit inside the
# prefix a provider caches and cost nothing after the first request. The kernel
# release was deliberately left out of the OS line; it added eleven more tokens
# and `uname -r` answers it on demand.
SYSTEM_PROMPT_TOKEN_BUDGET = 1665
_enc = tiktoken.get_encoding("cl100k_base")


def _run_session(interpreter):
    install_fake_llm(interpreter, [r for _, replies in SCRIPT for r in replies])
    workdir = os.path.realpath(tempfile.mkdtemp())
    interpreter._budget_test_workdir = workdir
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        for message, _ in SCRIPT:
            interpreter.chat(message, display=False, stream=False)
    finally:
        os.chdir(cwd)
        # Not tmp_path: the working directory is printed in the system prompt,
        # and this test counts that prompt's tokens, so a longer pytest path
        # would move the figure being budgeted.
        shutil.rmtree(workdir, ignore_errors=True)
    return interpreter.llm.completions.calls


def test_system_prompt_is_byte_identical_on_every_request(offline_interpreter):
    """One distinct system message per session, so the cached prefix keeps matching."""
    calls = _run_session(offline_interpreter)

    distinct = {call["messages"][0]["content"] for call in calls}
    assert len(calls) == 12
    assert len(distinct) == 1, f"{len(distinct)} different system prompts in one session"


# The prompt names the working directory, and the session runs in a directory
# whose name is random, which tokenizes to anywhere between 6 and 9 tokens. That
# is environment noise, not prompt drift, and measuring it made this test fail
# at random against a budget the prompt already sits exactly on. The path is
# replaced with a fixed stand-in of its own so the measurement is reproducible;
# _WORKDIR_STANDIN is deliberately a realistic length, so the budget still
# accounts for a real directory being named.
_WORKDIR_STANDIN = "/home/user/projects/example"


def _prompt_without_workdir_noise(prompt, workdir):
    """The prompt with the random session directory replaced by a fixed one."""
    return prompt.replace(workdir, _WORKDIR_STANDIN)


def test_system_prompt_stays_within_budget(offline_interpreter):
    """The prompt sent with every request stays under the budget."""
    calls = _run_session(offline_interpreter)

    prompt = _prompt_without_workdir_noise(
        calls[0]["messages"][0]["content"], offline_interpreter._budget_test_workdir
    )
    tokens = len(_enc.encode(prompt))
    print(f"\nsystem prompt: {tokens} tokens")
    assert tokens <= SYSTEM_PROMPT_TOKEN_BUDGET, f"{tokens} tokens exceeds {SYSTEM_PROMPT_TOKEN_BUDGET}"
