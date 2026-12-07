"""Upper bound on prompt tokens sent during the scripted session.

Phase 0 sets TOKEN_BUDGET to the measured total plus ten percent so any
accidental growth fails; Phase 3 lowers it as the prompts shrink.
"""

from tests.support.scripted_session import SCRIPT, run_scripted_session

# Measured 33,935 with the working directory normalised (see
# scripted_session._without_workdir). It was 35,534 while the directory's own
# path was being counted: about 130 tokens of every request were pytest's temp
# path, which is why this test failed inside a full run and passed alone.
#
# The figure is still not purely a function of the code. The scripted session
# executes real Python, and what that code prints (tracebacks especially) lands
# in history and is re-sent with every later request, so installing or removing
# packages moves the total by a few tokens per request, and a run under a
# different TMPDIR read 33,125. The budget is the default-path reading plus
# about one percent.
#
# So: a failure of tens of tokens is worth confirming against a rollback before
# assuming the last change caused it. A failure of hundreds is real drift.
TOKEN_BUDGET = 34300


def test_scripted_session_stays_under_token_budget(offline_interpreter, tmp_path):
    per_request = run_scripted_session(offline_interpreter, tmp_path)

    expected_requests = sum(len(replies) for _, replies in SCRIPT)
    assert len(per_request) == expected_requests

    total = sum(per_request)
    print(f"\nprompt tokens per request: {per_request}\ntotal: {total}")
    assert total <= TOKEN_BUDGET, f"{total} prompt tokens exceeds budget {TOKEN_BUDGET}"
