"""Compaction: the dropped prefix comes back as a summary instead of a count.

What is being guarded is mostly restraint. Compaction reuses the cut that
cache-aware truncation already computes, writes one summary per cut rather
than one per request, and never touches the stored conversation — and each of
those is easy to break while making the feature "better".
"""

from types import SimpleNamespace

import pytest

from interpreter.core.llm.utils.cache_aware_trim import cache_aware_trim
from interpreter.core.llm.utils.compaction import Compactor, _render, note_builder_for


def _user(content):
    return {"role": "user", "content": content}


def _assistant_call(code):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": code}}],
    }


def _tool_result(content):
    return {"role": "tool", "tool_call_id": "c1", "content": content}


class FakeLlm:
    """Stands in for Llm, recording every auxiliary summary request it is asked for."""

    def __init__(self, summaries=("Goal: ship it.",), fail=False):
        self.summaries = list(summaries)
        self.fail = fail
        self.requests = []  # the messages of each summary request, in order

    def run(self, messages, *, auxiliary_title_request=False, auxiliary_summary_request=False):
        assert auxiliary_summary_request, "compaction must mark its request auxiliary, or it recurses"
        self.requests.append(messages)
        if self.fail:
            raise RuntimeError("provider is down")
        text = self.summaries.pop(0) if self.summaries else "Goal: ship it."
        # Mirrors the real stream: reasoning arrives as content too, and must
        # not end up in the summary.
        yield {"type": "message", "format": "reasoning", "content": "let me think"}
        for piece in text.split(" "):
            yield {"type": "message", "content": piece + " "}


def test_the_summary_replaces_the_dropped_messages():
    """The placeholder slot holds the summary, and the retained tail is untouched."""
    llm = FakeLlm(["Goal: count to three."])
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]

    trimmed = cache_aware_trim(
        messages,
        system_message="sys",
        token_limit=400,
        retention_ratio=0.5,
        model="gpt-4o",
        note_builder=note_builder_for(llm),
    )

    assert trimmed[0]["role"] == "system"
    note = trimmed[1]
    assert note["role"] == "user", "a second system message is rejected by strict-alternation providers"
    assert "Goal: count to three." in note["content"]
    assert "compacted" in note["content"]
    assert trimmed[-1] == messages[-1], "the newest message is never dropped"


def test_the_summary_is_written_once_per_cut_not_once_per_request():
    """Repeated requests at the same cut reuse the cached summary.

    This is the whole cost argument. Summarizing per request would add a
    completion to every turn of a long session, which is worse than the
    truncation it replaces.
    """
    llm = FakeLlm(["First summary."])
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]
    build = note_builder_for(llm)

    first = cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)
    second = cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)

    assert len(llm.requests) == 1
    assert first[1]["content"] == second[1]["content"]


def test_a_later_cut_folds_the_previous_summary_in():
    """Growing past the limit again summarizes only what is newly dropped.

    Re-reading the whole prefix each time would make the summarizer's own
    request grow with the session until it no longer fit, which is the failure
    this folding exists to prevent.
    """
    llm = FakeLlm(["First half.", "Both halves."])
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]
    build = note_builder_for(llm)

    cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)
    grown = messages + [_user(f"later {i} " + "y" * 400) for i in range(12)]
    note = cache_aware_trim(grown, "sys", 400, 0.5, "gpt-4o", note_builder=build)

    assert len(llm.requests) == 2
    folded = llm.requests[1][1]["content"]
    assert "First half." in folded, "the second request must carry the first summary as context"
    assert "Both halves." in note[1]["content"]


def test_a_failed_summary_falls_back_to_the_plain_count():
    """A provider error costs the session its summary, never its turn."""
    llm = FakeLlm(fail=True)
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]

    trimmed = cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=note_builder_for(llm))

    assert "omitted to fit context window" in trimmed[1]["content"]


def test_a_cancelled_summary_is_not_treated_as_a_failed_one():
    """Ctrl-C during the summary request reaches the interrupt handler.

    The fallback catches `Exception`, not `BaseException`, deliberately: a
    KeyboardInterrupt swallowed here would leave the user pressing Ctrl-C at a
    request that never cancels — the same shape as the bare `except` that
    #329 had to remove from the preprocessing path.
    """

    class Interrupting(FakeLlm):
        def run(self, messages, *, auxiliary_title_request=False, auxiliary_summary_request=False):
            raise KeyboardInterrupt
            yield  # pragma: no cover - makes this a generator, like the real run

    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]

    with pytest.raises(KeyboardInterrupt):
        cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=note_builder_for(Interrupting()))


def test_a_failed_summary_is_not_cached():
    """The next request tries again rather than being stuck with the fallback."""
    llm = FakeLlm(fail=True)
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]
    build = note_builder_for(llm)

    cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)
    llm.fail = False
    llm.summaries = ["Recovered."]
    trimmed = cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)

    assert "Recovered." in trimmed[1]["content"]


def test_the_cut_still_never_orphans_a_tool_result():
    """Compaction changes what fills the gap, never where the gap starts.

    A retained history beginning with a `tool` result, or splitting an
    assistant tool call from it, is rejected outright by strict providers. The
    boundary logic belongs to cache_aware_trim and compaction must not move it.
    """
    llm = FakeLlm(["Summary."])
    messages = []
    for i in range(6):
        messages.append(_user(f"do thing {i} " + "x" * 300))
        messages.append(_assistant_call(f'{{"language": "python", "code": "step({i})"}}'))
        messages.append(_tool_result("ok " + "y" * 300))
    messages.append(_user("and now the latest thing"))

    trimmed = cache_aware_trim(messages, "sys", 500, 0.5, "gpt-4o", note_builder=note_builder_for(llm))

    assert "compacted" in trimmed[1]["content"], "guard is worthless if nothing was actually cut"
    head = trimmed[2]  # after system and the summary note
    assert head["role"] != "tool", "the retained history must not start with an orphaned tool result"
    assert not (head["role"] == "assistant" and head.get("tool_calls")), "a call must keep its result"


def test_an_undone_history_is_summarized_afresh_rather_than_folded():
    """A prefix that is no longer the one already summarized is not folded onto.

    /undo rewrites history behind the cut. Recognising the prefix by the digest
    of its boundary message, not by its length, is what keeps a summary of
    messages that no longer exist from being carried forward as fact.
    """
    llm = FakeLlm(["Original.", "Rewritten."])
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]
    build = note_builder_for(llm)

    cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=build)
    rewritten = [_user(f"different {i} " + "z" * 400) for i in range(12)] + [_user("new tail " + "w" * 400)]
    note = cache_aware_trim(rewritten, "sys", 400, 0.5, "gpt-4o", note_builder=build)

    assert "Original." not in llm.requests[1][1]["content"], "a stale summary must not be folded in"
    assert "Rewritten." in note[1]["content"]


def test_nothing_is_compacted_while_the_prompt_still_fits():
    """Below the limit there is no cut, so no summary and no extra completion."""
    llm = FakeLlm()
    messages = [_user("short")]

    trimmed = cache_aware_trim(messages, "sys", 100000, 0.8, "gpt-4o", note_builder=note_builder_for(llm))

    assert llm.requests == []
    assert trimmed == [{"role": "system", "content": "sys"}] + messages


def test_the_transcript_keeps_tool_calls_and_drops_image_payloads():
    """What the summarizer reads is what the session did, minus the megabytes.

    A tool call is most of the record of what happened, so it is rendered. A
    base64 image is useless to a text summarizer and would dwarf everything
    else in the request, so only its presence survives.
    """
    rendered = _render(
        [
            _assistant_call('{"language": "python", "code": "print(1)"}'),
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look at this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 5000}},
                ],
            },
        ]
    )

    assert "print(1)" in rendered
    assert "look at this" in rendered
    assert "image(s) omitted" in rendered
    assert "AAAA" not in rendered


def test_an_empty_prefix_returns_the_previous_summary_unchanged():
    """Folding nothing in is not a reason to spend a completion."""
    compactor = Compactor(FakeLlm())

    assert compactor._summarize([], "Existing summary.") == "Existing summary."
    assert compactor.llm.requests == []


@pytest.mark.parametrize("compaction_model", [None, "openai/gpt-4o-mini"])
def test_the_summary_request_is_marked_auxiliary(compaction_model):
    """The request that writes a summary must never trigger compaction itself.

    It is made from inside the trim step, so an unmarked one would re-enter
    trimming, compact again, and recurse until the stack gave out. FakeLlm
    asserts the flag; this pins that the caller actually passes it.
    """
    llm = FakeLlm(["Summary."])
    llm.compaction_model = compaction_model
    messages = [_user(f"message {i} " + "x" * 400) for i in range(12)]

    cache_aware_trim(messages, "sys", 400, 0.5, "gpt-4o", note_builder=note_builder_for(llm))

    assert len(llm.requests) == 1
    assert llm.requests[0][0]["role"] == "system", "the summarizer gets its own instructions, not the session's"


def test_a_real_session_with_compaction_on_sends_a_summary(offline_interpreter):
    """End to end through Llm.run: the flag is wired, and the request carries the summary.

    The unit tests above drive cache_aware_trim directly, which cannot catch a
    mistake in the condition that selects the compacting path — the one place
    where enabling the feature could silently do nothing.
    """
    from tests.support.fake_llm import install_fake_llm

    fake = install_fake_llm(offline_interpreter, ["## Goal\nAdd two numbers.", "Understood."])
    offline_interpreter.llm.compaction = True
    offline_interpreter.llm.supports_functions = True
    offline_interpreter.llm.context_window = 4000
    offline_interpreter.llm.max_tokens = 500

    # Alternating roles on purpose: consecutive same-role messages are merged
    # into one before trimming, so a history of nothing but user turns arrives
    # as a single message with nothing to cut — which is how this test first
    # passed while compacting nothing.
    filler = " ".join(f"word{j}" for j in range(100))
    history = []
    for i in range(8):
        history.append({"role": "user", "type": "message", "content": f"ask {i} {filler}"})
        history.append({"role": "assistant", "type": "message", "content": f"reply {i} {filler}"})
    offline_interpreter.messages = history

    offline_interpreter.chat("and now this one", display=False, stream=False)

    assert len(fake.calls) == 2, "one summary request, then the session's own"
    summary_request, session_request = fake.calls[0], fake.calls[1]

    assert "compacting the earlier part" in summary_request["messages"][0]["content"].lower()
    assert "tools" not in summary_request, "the summarizer is not offered the session's tools"
    assert session_request["tools"], "the session's own request still carries them"
    assert summary_request["max_tokens"] > 500, "a summary must not inherit a small reply budget"

    note = session_request["messages"][1]["content"]
    assert "Add two numbers." in note
    assert "compacted" in note
    assert len(offline_interpreter.messages) == 18, "the stored conversation is never compacted"


def test_compaction_is_off_unless_asked_for():
    """The default path is unchanged: no summaries, no extra requests.

    Compaction spends a completion and hands the model a lossy record of its
    own session. That is a trade worth offering, not one to make for someone.
    """
    from interpreter.core.llm.llm import Llm

    llm = Llm(SimpleNamespace(toolbox=SimpleNamespace(vision=SimpleNamespace(query=None))))

    assert llm.compaction is False
    assert llm.compaction_model is None
