import base64
import json
import os

import pytest

from interpreter.core.llm.utils.convert_to_openai_messages import convert_to_openai_messages
from interpreter.core.terminal.terminal import languages_named


class _FakeInterpreter:
    """Minimal stand-in for the interpreter attributes convert_to_openai_messages touches."""

    always_apply_user_message_template = False
    user_message_template = "{content}"
    code_output_sender = "function"
    empty_code_output_template = ""
    debug = False


def test_computer_role_description_image_becomes_user():
    messages = [
        {
            "role": "computer",
            "type": "image",
            "format": "description",
            "content": "A screenshot of bold text.",
            "recipient": "assistant",
        }
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=None)
    assert len(out) == 1
    assert out[0]["role"] == "user"
    assert "screenshot" in out[0]["content"]


def test_html_skips_png_when_not_vision():
    from interpreter import OpenInterpreter

    interpreter = OpenInterpreter()
    interpreter.llm.supports_vision = False
    html = languages_named(["html"])[0]
    html_lang = html(interpreter)
    chunks = list(html_lang.run("<b>edited</b>"))
    image_chunks = [c for c in chunks if c.get("type") == "image"]
    assert image_chunks == []
    assistant_chunks = [c for c in chunks if c.get("recipient") == "assistant" and c.get("type") == "console"]
    assert any("```html" in c.get("content", "") for c in assistant_chunks)


def test_react_incompatible_code_reports_error_without_crashing():
    from interpreter import OpenInterpreter

    interpreter = OpenInterpreter()
    react = languages_named(["react"])[0]
    react_lang = react(interpreter)
    chunks = list(react_lang.run("import React from 'react'"))
    assert chunks
    assert chunks[0]["type"] == "console"
    assert "React format not supported" in chunks[0]["content"]
    assert "require" in chunks[0]["content"] or "import" in chunks[0]["content"]


def test_react_compatible_code_yields_html_for_user():
    from interpreter import OpenInterpreter

    interpreter = OpenInterpreter()
    interpreter.llm.supports_vision = False
    react = languages_named(["react"])[0]
    react_lang = react(interpreter)
    code = 'ReactDOM.render(<h1>Hello, edit!</h1>, document.getElementById("root"));'
    chunks = list(react_lang.run(code))
    user_html = [c for c in chunks if c.get("recipient") == "user" and c.get("format") == "html"]
    assert len(user_html) == 1
    assert "Hello, edit!" in user_html[0]["content"]
    assert 'type="text/babel"' in user_html[0]["content"]


def test_reasoning_content_propagates_to_all_tool_calls_in_multi_code_turn():
    """Every tool-call message in a single turn must carry the turn's reasoning_content.

    DeepSeek's thinking mode returns a 400 if any assistant tool-call message in the
    history lacks reasoning_content. When one response produces several code blocks
    separated by tool output, the old code dropped the pending reasoning at the first
    tool/function message, leaving later tool calls unadorned. This verifies the
    reasoning survives intervening tool responses so no tool-call message is bare.
    """
    messages = [
        {"role": "user", "type": "message", "content": "do A and B"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "Plan. \n\n"},
        {"role": "assistant", "type": "message", "content": "Doing A."},
        {"role": "assistant", "type": "code", "format": "python", "content": "print('A')"},
        {"role": "computer", "type": "console", "format": "output", "content": "A"},
        {"role": "assistant", "type": "code", "format": "python", "content": "print('B')"},
        {"role": "computer", "type": "console", "format": "output", "content": "B"},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    function_calls = [m for m in out if "function_call" in m]
    assert len(function_calls) == 2
    assert all(m["reasoning_content"] == "Plan. \n\n" for m in function_calls)


def test_tool_loop_reasoning_replaced_per_llm_call():
    """A new reasoning block after tool output replaces, not appends to, the old one.

    The tool loop makes a fresh LLM call per tool, so each call's reasoning is stored as
    its own reasoning message separated by tool output. The pending reasoning must reset
    for the new call (otherwise the second tool-call message would receive the first
    call's reasoning plus the second's, polluting history with stale thoughts).
    """
    messages = [
        {"role": "user", "type": "message", "content": "do A then B"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "R1. \n\n"},
        {"role": "assistant", "type": "code", "format": "python", "content": "print('A')"},
        {"role": "computer", "type": "console", "format": "output", "content": "A"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "R2. \n\n"},
        {"role": "assistant", "type": "code", "format": "python", "content": "print('B')"},
        {"role": "computer", "type": "console", "format": "output", "content": "B"},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    function_calls = [m for m in out if "function_call" in m]
    assert len(function_calls) == 2
    assert function_calls[0]["reasoning_content"] == "R1. \n\n"
    assert function_calls[1]["reasoning_content"] == "R2. \n\n"


def test_post_stream_reasoning_backfills_earlier_assistant_messages():
    """Reasoning stored after the code it belongs to must still reach that tool-call message.

    Some providers deliver reasoning_content only once the stream completes, and the
    reasoning message can end up stored after the content/code messages in history.
    Without backfilling, the tool-call message would be sent without reasoning_content
    and DeepSeek would reject the request with a 400.
    """
    messages = [
        {"role": "user", "type": "message", "content": "compute"},
        {"role": "assistant", "type": "message", "content": "Running now."},
        {"role": "assistant", "type": "code", "format": "python", "content": "print(2+2)"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "Computed 2+2. \n\n"},
        {"role": "computer", "type": "console", "format": "output", "content": "4"},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    function_calls = [m for m in out if "function_call" in m]
    assert len(function_calls) == 1
    assert function_calls[0]["reasoning_content"] == "Computed 2+2. \n\n"


def test_whitespace_only_assistant_separator_is_dropped():
    """A stored loop-mode separator must never reach the API as an empty assistant message.

    respond() stores an assistant message containing only "\\n\\n" as a visual separator
    between turns when loop mode auto-continues. convert_to_openai_messages strips it to
    an empty string, yielding an assistant message with neither content nor tool_calls.
    DeepSeek (and OpenRouter's BYOK relay for it) rejects such a message with a 400
    ("Invalid assistant message: content or tool_calls must be set"). The separator
    carries no information to the model, so it must be dropped from the request.
    """
    messages = [
        {"role": "user", "type": "message", "content": "hi"},
        {"role": "assistant", "type": "message", "content": "Let me do that."},
        {"role": "assistant", "type": "message", "content": "\n\n"},
        {"role": "user", "type": "message", "content": "Proceed."},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    for m in out:
        if m["role"] == "assistant":
            assert m.get("tool_calls") or str(m.get("content", "")).strip(), (
                f"assistant message with neither content nor tool_calls leaked: {m!r}"
            )
    assert len(out) == 3


def test_whitespace_separator_does_not_break_reasoning_propagation():
    """Dropping a whitespace separator must not sever the turn's reasoning_content chain.

    The loop separator can be stored between a reasoning block and the assistant message
    it belongs to. Even though the separator is dropped, the following tool-call message
    must still receive the turn's reasoning_content or DeepSeek returns a 400.
    """
    messages = [
        {"role": "user", "type": "message", "content": "do A"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "Plan. \n\n"},
        {"role": "assistant", "type": "message", "content": "\n\n"},
        {"role": "assistant", "type": "code", "format": "python", "content": "print('A')"},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    function_calls = [m for m in out if "function_call" in m]
    assert len(function_calls) == 1
    assert function_calls[0]["reasoning_content"] == "Plan. \n\n"


def test_user_message_boundary_resets_pending_reasoning():
    """A new user turn must not inherit the previous turn's reasoning_content.

    Reasoning belongs to the turn that produced it. After a user message, the next
    tool-call message carries no reasoning_content (the API-layer fallback pads it with
    "" for turns where the model did not think), so a stale reasoning value must not
    leak across the turn boundary.
    """
    messages = [
        {"role": "user", "type": "message", "content": "hi"},
        {"role": "assistant", "type": "message", "format": "reasoning", "content": "Greet. \n\n"},
        {"role": "assistant", "type": "message", "content": "Hello!"},
        {"role": "user", "type": "message", "content": "compute"},
        {"role": "assistant", "type": "code", "format": "python", "content": "print(1)"},
    ]
    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())
    function_calls = [m for m in out if "function_call" in m]
    assert len(function_calls) == 1
    assert "reasoning_content" not in function_calls[0]
def test_a_tool_call_record_is_rebuilt_as_a_real_assistant_tool_call():
    """The recorded call goes out as assistant+tool_calls, still showing what was sent.

    Without this rebuild the role:tool error that follows has no assistant tool
    call before it, and process_messages inserts
    execute(code="pass  # (synthetic; do not run)") to satisfy the provider's
    pairing rule — a call the model never made, shown immediately above the
    error saying its call was invalid.

    The text cannot go out raw: litellm's Ollama transform calls json.loads on
    this field, so malformed JSON here raises on every later request and wedges
    the session. It used to be wrapped as {"_unparsed_arguments": "..."} so the
    model could still see it, but this is the model's own assistant slot and
    models imitate what they find there — a thrashing turn built up seven
    wrapper-shaped calls and the model started sending wrappers itself. "{}" goes
    out instead, and the paired tool response is what carries the text.
    """
    messages = [
        {
            "role": "assistant",
            "type": "tool_call",
            "tool_call_id": "call_7",
            "name": "execute",
            "arguments": '{"language": "python", "code": ',
        },
        {
            "role": "tool",
            "type": "message",
            "tool_call_id": "call_7",
            "content": "Invalid execute call: arguments were not valid JSON.",
        },
    ]

    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())

    assert out[0]["role"] == "assistant"
    call = out[0]["tool_calls"][0]
    assert call["id"] == "call_7"
    assert call["type"] == "function"
    assert call["function"]["name"] == "execute"

    arguments = call["function"]["arguments"]
    parsed = json.loads(arguments)  # every provider must be able to parse this
    assert parsed == {}
    assert "_unparsed_arguments" not in arguments

    assert out[1]["role"] == "tool"
    assert out[1]["tool_call_id"] == "call_7"


def test_a_tool_call_record_with_dict_arguments_is_serialised():
    """Arguments already parsed into a dict become a JSON string.

    Providers require function.arguments to be a string; some of them reject the
    whole request when it is an object.
    """
    messages = [
        {
            "role": "assistant",
            "type": "tool_call",
            "tool_call_id": "call_1",
            "name": "view_image",
            "arguments": {"path": "/tmp/a.png"},
        }
    ]

    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())

    assert out[0]["tool_calls"][0]["function"]["arguments"] == '{"path": "/tmp/a.png"}'


def test_a_legacy_view_image_call_still_converts():
    """Conversations saved before the tool_call rename are still convertible.

    "view_image_call" was this chunk's name until it was generalised to record
    every tool call. It is written into saved conversations forever; dropping
    the name would send an old conversation into the "Unable to convert this
    message type" raise at the end of the chain, breaking resume entirely.
    """
    messages = [{"role": "assistant", "type": "view_image_call", "tool_call_id": "call_2", "path": "/tmp/b.png"}]

    out = convert_to_openai_messages(messages, function_calling=True, vision=False, interpreter=_FakeInterpreter())

    assert out[0]["tool_calls"] == [
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "view_image", "arguments": '{"path": "/tmp/b.png"}'},
        }
    ]


def _make_image_bytes(image_format="PNG", color=(10, 20, 30)):
    """Return the raw bytes of a tiny image saved in the given PIL format."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format=image_format)
    return buffer.getvalue()


def _path_image_message(raw_bytes, extension):
    """Write raw_bytes to a temp file with the given extension and return its path."""
    import tempfile

    fd, path = tempfile.mkstemp(suffix=f".{extension}")
    with os.fdopen(fd, "wb") as file:
        file.write(raw_bytes)
    return path


def _image_url(out):
    """Extract the data URL from the first image_url content part in converted messages."""
    for message in out:
        for part in message.get("content", []):
            if isinstance(part, dict) and part.get("type") == "image_url":
                return part["image_url"]["url"]
    raise AssertionError("no image_url part found in converted messages")


def _convert_image_path(path, **kwargs):
    """Convert a single path-based image message, removing the temp file afterwards."""
    try:
        return convert_to_openai_messages(
            [{"role": "user", "type": "image", "format": "path", "content": path}],
            function_calling=True,
            vision=True,
            shrink_images=False,
            interpreter=_FakeInterpreter(),
            **kwargs,
        )
    finally:
        os.remove(path)


def test_bmp_path_is_retranscoded_to_png():
    """A correctly-labeled .bmp must be sent as a decodable PNG data URL.

    No major vision API (OpenAI, Claude, DeepSeek, Gemini) accepts BMP bytes;
    providers return a 400 "unsupported image" error. The converter sniffs the
    real format and re-encodes BMP losslessly to PNG so the request reaches the
    model instead of being rejected.
    """
    out = _convert_image_path(_path_image_message(_make_image_bytes("BMP"), "bmp"))
    url = _image_url(out)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split("base64,")[1]).startswith(b"\x89PNG")


def test_bmp_misnamed_png_is_sent_as_real_png():
    """A BMP carrying a .png extension must not be sent as image/png holding BMP bytes.

    Regression case behind a real provider 400: the file was a BMP renamed to
    .png, so the old code built ``data:image/png;base64,<BMP bytes>`` which the
    API rejected. The bytes are sniffed, the BMP re-encoded to PNG, and the data
    URL actually decodes as a PNG.
    """
    raw = _make_image_bytes("BMP")
    out = _convert_image_path(_path_image_message(raw, "png"))
    url = _image_url(out)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split("base64,")[1]).startswith(b"\x89PNG")
    assert base64.b64decode(url.split("base64,")[1]) != raw


def test_base64_bmp_message_is_retranscoded_to_png():
    """Inline base64.bmp images get the same normalization as path-based ones.

    base64 image messages (e.g. from the computer/display toolboxes) share the
    same converter branch, so a BMP payload must also be re-encoded to PNG rather
    than sent as an unsupported data:image/bmp URL.
    """
    out = convert_to_openai_messages(
        [
            {
                "role": "computer",
                "type": "image",
                "format": "base64.bmp",
                "content": base64.b64encode(_make_image_bytes("BMP")).decode(),
            }
        ],
        function_calling=True,
        vision=True,
        shrink_images=False,
        interpreter=_FakeInterpreter(),
    )
    url = _image_url(out)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split("base64,")[1]).startswith(b"\x89PNG")


def test_supported_format_paths_pass_through_unchanged():
    """PNG/JPEG/WebP/GIF bytes must reach the API byte-for-byte unchanged.

    These are the formats every major vision API accepts; re-encoding them would
    waste tokens and could alter fidelity. The data URL must carry the *real*
    format in its MIME type, correcting a misleading extension (e.g. a JPEG saved
    as .png is labeled image/jpeg) while keeping the original bytes.
    """
    from PIL import features

    webp_supported = features.check("webp")
    cases = [
        ("PNG", "png", "image/png"),
        ("JPEG", "jpg", "image/jpeg"),
        ("JPEG", "png", "image/jpeg"),
        ("GIF", "gif", "image/gif"),
    ]
    if webp_supported:
        cases.append(("WEBP", "webp", "image/webp"))
    for image_format, extension, mime in cases:
        raw = _make_image_bytes(image_format)
        out = _convert_image_path(_path_image_message(raw, extension))
        url = _image_url(out)
        assert url.startswith(f"data:{mime};base64,"), (image_format, url[:40])
        assert url.split("base64,")[1] == base64.b64encode(raw).decode()


def test_undecodable_bytes_fall_back_to_declared_format():
    """Corrupt/non-image data is passed through with its declared format, not crashed.

    Pillow cannot inspect garbage bytes; the converter must not raise. The
    request then fails at the provider with a clear 400 instead of an opaque
    local error, and the surrounding path handling can surface the filename for
    diagnosis.
    """
    out = _convert_image_path(_path_image_message(b"this is not an image at all", "png"))
    url = _image_url(out)
    assert url.startswith("data:image/png;base64,")
    assert url.split("base64,")[1] == base64.b64encode(b"this is not an image at all").decode()


# ── Messages missing the keys the converter indexes ──────────────────────────
# Ported from endolith/open-interpreter 1639dd16 ("guard missing content and
# format keys in convert_to_openai_messages"), which rework had not picked up.


def test_a_console_message_without_content_does_not_raise():
    """An output chunk with no content key must convert, not KeyError.

    The converter indexed message["content"] one line after noticing the key
    was absent and printing "What is this??", so the diagnostic only ever
    preceded the crash it described. An execution that produced nothing should
    read as "No output", the same as an empty string.
    """
    fake = _FakeInterpreter()
    fake.code_output_sender = "user"   # the documented default
    converted = convert_to_openai_messages(
        [{"role": "computer", "type": "console", "format": "output"}],
        function_calling=False,
        interpreter=fake,
    )

    assert converted, "the message should survive conversion"


def test_a_console_message_without_content_converts_in_function_calling_mode():
    """Same message, the other branch: function_calling has its own content read."""
    converted = convert_to_openai_messages(
        [{"role": "computer", "type": "console", "format": "output"}],
        function_calling=True,
        interpreter=_FakeInterpreter(),
    )

    assert converted


def test_an_image_without_a_format_reports_that_rather_than_keyerror():
    """A format-less image must reach the explicit error, not an index crash.

    The branch tested `"base64" in message["format"]` before the code that
    raises "Format of the image is not specified", so a message with no format
    died on the lookup and the helpful error was unreachable.
    """
    with pytest.raises(Exception, match="Format of the image is not specified"):
        convert_to_openai_messages(
            [{"role": "user", "type": "image", "content": "whatever"}],
            vision=True,
            interpreter=_FakeInterpreter(),
        )


# ── The merge pass after an image ────────────────────────────────────────────
# Ported from endolith/open-interpreter 827fa18e ("stop the merge pass
# fabricating an empty message after an image").


def _fake_for_merge():
    fake = _FakeInterpreter()
    fake.code_output_sender = "user"
    return fake


def test_no_empty_message_is_fabricated_after_an_image():
    """An image between two differently-roled messages must not produce an empty turn.

    The merge loop tracked the current role across string messages only. A
    list-content message (an image) flushed the pending text but left the role
    behind, so the next message of a different role hit the role-changed branch
    and flushed an empty group under the stale role first. With the default
    code_output_sender="user" that is one empty message per screenshot cycle,
    and some providers reject an empty assistant turn outright.
    """
    merged = convert_to_openai_messages(
        [
            {"role": "assistant", "type": "message", "content": "Looking."},
            {"role": "computer", "type": "image", "format": "base64.png", "content": "iVBORw0KGgo="},
            {"role": "user", "type": "message", "content": "What do you see?"},
        ],
        function_calling=False,
        vision=True,
        interpreter=_fake_for_merge(),
    )

    empties = [m for m in merged if m.get("content") == ""]
    assert not empties, f"merge fabricated empty message(s): {empties}"


def test_the_final_group_joins_like_every_other_group():
    """The last run of same-role messages uses the same separator as the rest.

    It used to join with a space while every earlier group joined with a
    newline, so identical content rendered differently depending only on
    whether it happened to fall last.
    """
    merged = convert_to_openai_messages(
        [
            {"role": "user", "type": "message", "content": "first"},
            {"role": "user", "type": "message", "content": "second"},
        ],
        function_calling=False,
        interpreter=_fake_for_merge(),
    )

    # Assert the separator, not the whole string: a user message may carry a
    # "[YYYY-MM-DD HH:MM]" prefix, which is not what this test is about.
    content = merged[-1]["content"]
    assert content.startswith("first\n"), content
    assert "second" in content
    assert "first second" not in content, "the final group still joins with a space"
