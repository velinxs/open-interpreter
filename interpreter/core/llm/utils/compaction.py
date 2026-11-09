"""Replacing dropped history with a summary of it, instead of a count of it.

`cache_aware_trim` decides which of the oldest messages to drop and leaves a
note saying how many went. The note stops the model reasoning about material
it cannot see, but everything in those turns is gone: the goal the user
stated, the approach already ruled out, the path a file was written to, what
the Python session still holds. The model then re-derives them, asks again,
or quietly contradicts a decision made twenty turns earlier.

Compaction keeps the same cut — the boundary logic, and its guarantee that a
tool call is never separated from its result, belongs to `cache_aware_trim`
and is not re-implemented here — and replaces the dropped prefix with a
summary the model writes itself.

Three properties are worth knowing:

* **Nothing here touches `interpreter.messages`.** Compaction shapes the
  request, exactly as trimming does, so the saved conversation and `/undo`
  still see the whole session and turning compaction off mid-session brings
  the full history back into the next request.
* **A summary is built once per cut and cached in memory.** The cut only
  moves when the conversation grows back past the limit, so a long session
  pays for one extra completion every several turns, not one per request.
* **A later cut folds the previous summary in** rather than re-reading the
  whole prefix. Without that the text handed to the summarizer would grow
  with the session and eventually not fit in a request at all.

A summary is a lossy record that the model will nonetheless treat as fact, so
the frame around it says as much and asks for specifics to be re-checked. The
full history remains on disk either way.
"""

import hashlib
import json

from .cache_aware_trim import _omission_note

# Addressed to the model about its own session. Headings rather than prose
# because the things that actually get lost are specifics — a path, an error,
# a variable that is still live — and prose summaries drop exactly those in
# favour of narrative. This text is sent once per compaction event, not once
# per request, so it can afford to be explicit.
SUMMARY_INSTRUCTIONS = """You are compacting the earlier part of a coding session so those turns can be dropped from the context window. Write the summary that will stand in for them.

Use these headings, keeping only the ones you have something to put under:

## Goal
What the user asked for — their words where you have them — with any constraint or preference they stated.

## Done
What was accomplished, with the absolute path of every file created or changed and what changed in it.

## Live state
What the running session still holds that later turns depend on: variables and what is in them, imports, the working directory if it was changed, anything started and still running.

## Ruled out
What was tried and failed, and why, so it is not tried again.

## Open
What is unfinished, and the agreed next step if there was one.

Keep every path, command, identifier, number and error message verbatim: those are the details that cannot be reconstructed from anywhere else. Invent nothing — if the transcript does not say it, leave it out. This is a note to yourself, not a report to the user, so do not address them and do not describe the summary itself."""

_FRAME = (
    "[The earlier part of this session was compacted: {count} messages were replaced by the summary "
    "below. It is a lossy record — re-check a path, value or piece of state before relying on it.]"
)


def _digest(message):
    """A short stable fingerprint of one message, for recognising the same prefix."""
    if message is None:
        return ""
    return hashlib.sha256(json.dumps(message, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _text_of(content):
    """The readable text of a message's content, whether plain or multi-part."""
    if content is None:
        return ""
    if isinstance(content, list):
        # Vision turns carry a list of parts; the image payloads are useless to
        # a summarizer (and enormous), so only the text parts are kept.
        parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        images = sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
        text = " ".join(part for part in parts if part)
        if images:
            text = (text + f" [{images} image(s) omitted]").strip()
        return text
    return str(content)


def _render(messages):
    """The dropped messages as a transcript the summarizer can read.

    Tool calls are included in an abbreviated form: which tool, with what
    arguments. A summary that loses them loses the record of what was actually
    run, which is most of what the session did.
    """
    lines = []
    for message in messages:
        role = message.get("role", "?")
        call = message.get("tool_calls") or message.get("function_call")
        prefix = f"{role}:"
        if call:
            prefix += f" [call {json.dumps(call, default=str)[:600]}]"
        body = _text_of(message.get("content"))
        lines.append(f"{prefix} {body}".strip())
    return "\n\n".join(lines)


class Compactor:
    """Builds, caches and frames the summary that stands in for a dropped prefix.

    One instance per Llm, held on the llm so the cache outlives a single
    request. Its only entry point is `note`, which has the signature
    `cache_aware_trim` expects of a note builder.
    """

    def __init__(self, llm):
        self.llm = llm
        self._key = None  # fingerprint of the prefix the cached summary covers
        self._summary = None
        self._cut = None  # how many messages that summary covers
        self._boundary = None  # digest of the last message it covers

    def note(self, messages, cut):
        """The replacement for `messages[:cut]`: a summary, or the plain count if one cannot be had."""
        key = self._fingerprint(messages, cut)
        if key == self._key and self._summary:
            return self._frame(cut, self._summary)

        start, previous = 0, None
        if (
            self._cut is not None
            and self._summary
            and cut > self._cut
            and _digest(messages[self._cut - 1]) == self._boundary
        ):
            # This cut extends the one already summarized, so only the newly
            # dropped messages need reading and the existing summary carries
            # the rest. Recognising that by digest rather than by index means
            # an /undo that shifts the history is treated as a different prefix
            # and summarized afresh, instead of folding a summary of messages
            # that are no longer there.
            start, previous = self._cut, self._summary

        summary = self._summarize(messages[start:cut], previous)
        if not summary:
            # Nothing is cached, so the next request tries again; meanwhile the
            # turn proceeds on the behaviour compaction replaced.
            return _omission_note(messages, cut)

        self._key = key
        self._summary = summary
        self._cut = cut
        self._boundary = _digest(messages[cut - 1]) if cut else ""
        return self._frame(cut, summary)

    def _fingerprint(self, messages, cut):
        if not cut:
            return (0, "", "")
        return (cut, _digest(messages[0]), _digest(messages[cut - 1]))

    def _frame(self, count, summary):
        return _FRAME.format(count=count) + "\n\n" + summary

    def _summarize(self, dropped, previous):
        """One auxiliary completion. Returns "" if it could not be made.

        Routed through `llm.run` with `auxiliary_summary_request=True` rather
        than built here, so it inherits the credentials, provider quirks and
        parameter hygiene of the session it belongs to. That flag is also what
        stops this recursing: the trim step skips compaction for auxiliary
        requests, which is the step that called this.
        """
        if not dropped:
            return previous or ""

        sections = []
        if previous:
            sections.append("## Summary of the session up to this point\n\n" + previous)
        sections.append("## Transcript to fold into it\n\n" + _render(dropped))

        request = [
            {"role": "system", "type": "message", "content": SUMMARY_INSTRUCTIONS},
            {"role": "user", "type": "message", "content": "\n\n".join(sections)},
        ]

        collected = []
        try:
            for chunk in self.llm.run(request, auxiliary_summary_request=True):
                if chunk.get("format") == "reasoning":
                    # Thinking models stream their scratchpad as content too;
                    # it is not the summary.
                    continue
                if "content" in chunk:
                    collected.append(chunk.get("content") or "")
        except Exception:
            # Compaction is an optimisation. A provider error, an exhausted
            # budget or an offline model must cost the session its summary, not
            # its turn.
            #
            # `Exception`, not a bare `except`: a Ctrl-C during the summary
            # request has to reach the interrupt handler rather than be
            # recorded as a failed summary. Catching BaseException here would
            # leave the user pressing Ctrl-C at a request they cannot cancel.
            return ""
        return "".join(collected).strip()


def note_builder_for(llm):
    """The note builder for `llm`, creating and caching its Compactor on first use."""
    compactor = getattr(llm, "_compactor", None)
    if compactor is None or compactor.llm is not llm:
        compactor = Compactor(llm)
        llm._compactor = compactor
    return compactor.note
