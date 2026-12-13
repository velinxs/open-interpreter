"""`toolbox.ai`: side questions to the model, including over text too long for one request.

`query` and `summarize` are map-reduce. Both used to be unusable: the reduce
loop never changed the list it was looping on, so any text longer than one
chunk made requests forever, and a text of exactly one chunk raised
UnboundLocalError. The tests here carry short timeouts on purpose, because the
failure they guard against is not a wrong answer but a call that never returns.
"""

import threading
from types import SimpleNamespace

import pytest

from interpreter.core.toolbox.ai import ai as ai_module
from interpreter.core.toolbox.ai.ai import Ai, chunk_responses, query_reduce_chunks


class FakeLlm:
    """Answers every request with a short reply and records what it was asked."""

    model = "gpt-4o"

    def __init__(self, reply=None):
        self.calls = []
        self.reply = reply or (lambda system, user: f"answer {len(self.calls)}")
        self._lock = threading.Lock()

    def run(self, messages, **options):
        with self._lock:
            self.calls.append({"system": messages[0]["content"], "user": messages[1]["content"], "options": options})
            text = self.reply(messages[0]["content"], messages[1]["content"])
        yield {"type": "message", "format": "reasoning", "content": "thinking..."}
        for piece in (text[: len(text) // 2], text[len(text) // 2 :]):
            yield {"type": "message", "content": piece}


def _toolbox(llm):
    interpreter = SimpleNamespace(llm=llm, messages=["the live conversation"], system_message="the live prompt")
    interpreter.chat = lambda *args, **kwargs: pytest.fail("the agent loop was run for a side question")
    return SimpleNamespace(interpreter=interpreter)


LONG = " ".join(f"word{n}" for n in range(9000))  # several 2,000-token chunks


@pytest.mark.timeout(20)
def test_a_text_of_one_chunk_is_answered_with_one_request():
    """A short text gets its answer back, from a single request.

    This case raised UnboundLocalError: with one answer the reduce loop was
    skipped and the function returned a variable that had never been assigned.
    """
    llm = FakeLlm(lambda system, user: "Paris, in 1889.")

    result = Ai(_toolbox(llm)).query("The tower was finished in 1889.", "When and where?")

    assert result == "Paris, in 1889."
    assert len(llm.calls) == 1


@pytest.mark.timeout(20)
def test_a_long_text_is_reduced_to_one_answer_and_returns():
    """A text of several chunks is mapped, merged, and comes back as one answer.

    This case never returned: the loop tested `len(responses) > 1` without
    ever assigning to `responses`, so it sent requests until it was killed.
    """
    llm = FakeLlm()

    result = Ai(_toolbox(llm)).query(LONG, "List the dates.")

    assert isinstance(result, str) and result.startswith("answer")
    chunks = len(ai_module.split_into_chunks(LONG, ai_module.CHUNK_TOKENS, llm, ai_module.CHUNK_OVERLAP))
    assert chunks > 2
    assert chunks < len(llm.calls) <= chunks + 3, "one request per chunk, then a few to merge"


@pytest.mark.timeout(20)
def test_each_chunk_gets_the_query_and_the_merge_gets_its_own(monkeypatch):
    """Chunks are asked the query; merged answers are asked the reduce query."""
    llm = FakeLlm()

    Ai(_toolbox(llm)).query(LONG, "MAP QUESTION", custom_reduce_query="MERGE QUESTION")

    systems = [call["system"] for call in llm.calls]
    assert systems.count("MERGE QUESTION") >= 1
    assert set(systems) == {"MAP QUESTION", "MERGE QUESTION"}
    first_merge = systems.index("MERGE QUESTION")
    assert all(system == "MAP QUESTION" for system in systems[:first_merge])


@pytest.mark.timeout(20)
def test_answers_too_big_to_combine_still_converge():
    """When no two answers fit in one group, they are paired anyway and the call still ends.

    Packing by size alone makes no progress here, which would be a second way
    to loop forever. An oversized request is better than one that cannot end.
    """
    huge = "x " * 3000  # far over the group size on its own
    llm = FakeLlm(lambda system, user: huge)

    result = query_reduce_chunks([huge] * 5, llm, 2000, "merge")

    assert result == huge.strip()
    assert len(llm.calls) <= 2 + 2 + 1 + 1


@pytest.mark.timeout(20)
def test_every_merge_round_at_least_halves_the_answers():
    """Forty answers that pack badly are merged in six rounds, not thirty-nine.

    Answers a little over half a group cannot share one, except with a small
    straggler, so packing by size alone shrinks the list by one per round. A
    long text would then run out of rounds and come back unmerged. Pairing
    whenever packing fails to halve keeps the number of rounds logarithmic,
    which is what makes the round cap a safety net and not a limit anyone
    meets: twelve rounds covers 4,096 chunks.
    """
    over_half = "y " * 1100  # two of these do not fit in one 2,000-token group
    rounds = []

    def reply(system, user):
        return over_half

    llm = FakeLlm(reply)
    original = ai_module._ask_each

    def counting(llm_, system, texts):
        rounds.append(len(texts))
        return original(llm_, system, texts)

    ai_module_ask_each = ai_module._ask_each
    try:
        ai_module._ask_each = counting
        result = query_reduce_chunks([over_half] * 39 + ["small"], llm, 2000, "merge")
    finally:
        ai_module._ask_each = ai_module_ask_each

    assert rounds == [20, 10, 5, 3, 2, 1]
    assert result == over_half.strip()


@pytest.mark.timeout(20)
def test_the_live_conversation_is_never_touched():
    """The session's messages and system prompt are not swapped, and the agent loop is not run.

    The old helper replaced both, called `interpreter.chat()`, and put them
    back, from several threads at once. A chunk answer containing a code block
    was executed, and the threads raced on the same two attributes.
    """
    llm = FakeLlm()
    toolbox = _toolbox(llm)

    Ai(toolbox).query(LONG, "List the dates.")

    assert toolbox.interpreter.messages == ["the live conversation"]
    assert toolbox.interpreter.system_message == "the live prompt"


@pytest.mark.timeout(20)
def test_side_questions_are_plain_requests_and_reasoning_is_not_part_of_the_answer():
    """Each request is marked auxiliary, and a thinking model's reasoning is left out.

    Auxiliary means no tools and no code parsing, so a fenced block in an
    answer comes back as text instead of being taken for code to run.
    """
    llm = FakeLlm(lambda system, user: "the answer")

    result = Ai(_toolbox(llm)).query("short text", "question")

    assert result == "the answer"
    assert llm.calls[0]["options"] == {"auxiliary_summary_request": True}


@pytest.mark.timeout(20)
def test_empty_text_makes_no_request():
    """Nothing to read means nothing is sent, and the answer is empty."""
    llm = FakeLlm()

    assert Ai(_toolbox(llm)).query("   ", "question") == ""
    assert llm.calls == []


@pytest.mark.timeout(20)
def test_summarize_reduces_a_long_text_with_its_own_merge_prompt():
    """`summarize` goes through the same path and uses a merge prompt for the reduce step."""
    llm = FakeLlm()

    result = Ai(_toolbox(llm)).summarize(LONG)

    assert result.startswith("answer")
    systems = {call["system"] for call in llm.calls}
    assert len(systems) == 2
    assert any("merging them into one unified" in system for system in systems)


def test_answers_are_packed_in_order_without_exceeding_the_group_size():
    """Small answers share a group, order is kept, and an oversized one stands alone."""
    llm = SimpleNamespace(model="gpt-4o")
    small, big = "alpha beta", "x " * 3000

    groups = chunk_responses([small, small, big, small], 2000, llm)

    assert groups == [f"{small}\n\n{small}", big, small]


@pytest.mark.timeout(60)
def test_query_runs_through_the_real_llm_path(offline_interpreter):
    """With the real Llm and a scripted provider, a long text comes back as one answer.

    The fakes above stand in for `llm.run`. This goes through it, so the
    auxiliary flag, plain streaming and the absence of tools are the real ones.
    """
    fake = offline_interpreter.script(["a partial answer"] * 12)
    before = list(offline_interpreter.messages)

    result = offline_interpreter.toolbox.ai.query(LONG, "List the dates.")

    assert result == "a partial answer"
    assert len(fake.calls) >= 3
    assert all("tools" not in call for call in fake.calls)
    assert offline_interpreter.messages == before
