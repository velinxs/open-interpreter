"""Upper bound on prompt tokens sent during the scripted session.

Phase 0 sets TOKEN_BUDGET to the measured total plus ten percent so any
accidental growth fails; Phase 3 lowers it as the prompts shrink.
"""

from tests.support.scripted_session import SCRIPT, run_scripted_session

# Measured 35,534. It was 34,286 when the limit was set (42,272 before the
# Phase 3 prompt work); the distribution and desktop lines in System Information
# added ~12 tokens to each of the twelve requests.
#
# Raised 35,500 -> 35,600 for that addition, and for a property of this test
# worth knowing before chasing a failure: the figure is not purely a function of
# the code. The scripted session executes real Python, and what that code prints
# — tracebacks especially — lands in history and is re-sent with every later
# request, so installing or removing packages on the machine moves the total by
# a few tokens per request. A reading taken here before the optional OS extras
# were installed came out 36 lower on identical code.
#
# So: a failure of tens of tokens is worth confirming against a rollback before
# assuming the last change caused it. A failure of hundreds is real drift.
TOKEN_BUDGET = 35600


def test_scripted_session_stays_under_token_budget(offline_interpreter, tmp_path):
    per_request = run_scripted_session(offline_interpreter, tmp_path)

    expected_requests = sum(len(replies) for _, replies in SCRIPT)
    assert len(per_request) == expected_requests

    total = sum(per_request)
    print(f"\nprompt tokens per request: {per_request}\ntotal: {total}")
    assert total <= TOKEN_BUDGET, f"{total} prompt tokens exceeds budget {TOKEN_BUDGET}"
