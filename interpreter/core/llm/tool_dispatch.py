"""Turning a completed tool call into LMC chunks.

Once the stream is done, exactly one function call may be pending: execute
(run code), edit (apply a file edit), read (show a file's numbered lines) or
view_image (show the model a file).
Anything else, or bad arguments, comes back as a tool response the model can
read and correct, rather than an exception that ends the turn.
"""

import json
import os

from ..tools.file_edit import EDIT_LANGUAGES
from .read_call import read_call_message
from .tool_messages import generate_tool_id
from .tool_schema import VIEW_IMAGE_ALLOWED_EXTENSIONS
from .utils.parse_partial_json import parse_partial_json


def _error_chunk(tool_call_id_for_error, error_msg):
    """Build the tool-response chunk every malformed-call branch below yields.

    dispatch_function_call mints a tool_call_id before any of these branches
    run (see the block right after id normalisation), so there is no longer a
    "no id" case to fall back from here — every call into this function has
    one. That matters because respond() only gives the model another turn
    when the last message has role == "tool"; a role: assistant message would
    end the turn with the user seeing the error and the model never reading
    it, which is the failure this whole function exists to avoid.

    ``format: "error"`` is what tells that same re-prompt in respond() apart
    from a benign tool response (a view_image approval, say). It is how the
    retry cap counts consecutive failures; without it the loop cannot see the
    difference between a model correcting itself and a model thrashing.
    """
    return {
        "role": "tool",
        "tool_call_id": tool_call_id_for_error,
        "type": "message",
        "format": "error",
        "content": error_msg,
    }


def _tool_call_chunk(tool_call_id, function_call):
    """Record the tool call the model actually made, ahead of the response to it.

    Without this, ``interpreter.messages`` holds a ``role: tool`` response with
    no assistant tool call before it, and process_messages has to invent one to
    satisfy the provider's pairing rule. What it invents is
    ``execute(code="pass  # (synthetic; do not run)")``, so the model reads its
    own history as "I called execute with `pass`" immediately followed by "that
    call was invalid" — two statements that contradict each other about a call
    it never made. In the nameless-function case it was worse still: the model
    was shown a call *named* execute and then told its function name was
    missing. Recording the real call is what makes the corrective turn readable.

    ``arguments`` is kept exactly as the model sent it, unparseable JSON
    included. It is paired with an error that says the JSON was bad, so
    "repairing" it here would put a call the model never made in front of that
    error and reintroduce the contradiction. What goes *out* to the provider is
    a separate question: convert_to_openai_messages sends "{}" in this slot,
    because the assistant slot is the one the model imitates. The text itself
    reaches the model through the paired error (see _sent_text).
    """
    arguments = function_call.get("arguments")
    if not isinstance(arguments, (str, dict, list, int, float, bool, type(None))):
        # Conversations are saved as JSON; an exotic provider object here would
        # make the whole history unsaveable. str() is the closest honest thing.
        arguments = str(arguments)
    return {
        "role": "assistant",
        "type": "tool_call",
        "tool_call_id": tool_call_id,
        # Empty when the provider sent no function name. That is the honest
        # record: the paired error says the name was missing, and naming a tool
        # here would be the fabrication described above.
        "name": function_call.get("name") or "",
        "arguments": arguments,
    }


def _notice_chunk(error_msg):
    """One display-only line telling the user the model sent a bad tool call.

    The ``role: tool`` error is deliberately never displayed (message_stream
    keeps API-internal messages out of the terminal), and the assistant-text
    fallback that used to surface these was removed once every malformed call
    was routed through the tool-response path. That left the user with nothing
    at all: a model stuck in a malformed-call loop produced a silent pause and
    another turn with no signal.

    This chunk is never stored in ``interpreter.messages`` — the model must read
    exactly one account of the failure (the tool response), not two.
    """
    return {
        "role": "computer",
        "type": "notice",
        "format": "error",
        "content": f"The model sent a malformed tool call: {error_msg}",
    }


def _malformed_call(tool_call_id_for_error, function_call, error_msg):
    """Every chunk a malformed tool call produces, in the order history needs.

    Three chunks, three audiences: the call the model really made (so the
    provider sees a real assistant/tool pair), the error the model reads and
    corrects from, and one line for the user. Branches must yield all three
    together — a branch that yields only the error reintroduces the fabricated
    pairing, and one that yields only the tool response goes unseen.
    """
    yield _tool_call_chunk(tool_call_id_for_error, function_call)
    yield _error_chunk(tool_call_id_for_error, error_msg)
    yield _notice_chunk(error_msg)


def _split_concatenated_calls(raw):
    """Number of extra JSON values crammed after the first one, and the first.

    Models that want to run several things at once sometimes express that by
    concatenating one arguments object after another into a single `arguments`
    string: `{"language": "bash", ...}{"language": "python", ...}`. json.loads
    rejects the whole thing with "Extra data", and the repair pass gives up, so
    the model was told only that its JSON was invalid. It could not see what was
    actually wrong and tried the same shape several more times.

    Returns (first_object, extra_count), or (None, 0) when the text is not that
    shape at all.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None, 0
    decoder = json.JSONDecoder()
    try:
        first, index = decoder.raw_decode(raw.lstrip())
    except ValueError:
        return None, 0

    extra = 0
    rest = raw.lstrip()[index:].lstrip()
    while rest:
        try:
            _, index = decoder.raw_decode(rest)
        except ValueError:
            break
        extra += 1
        rest = rest[index:].lstrip()
    return first, extra


_RECORDED_WRAPPER_KEY = "_unparsed_arguments"

_SENT_TEXT_LIMIT = 500


def _sent_text(raw):
    """"You sent: ..." for an error message, capped so one bad call cannot flood the turn.

    The model's malformed text no longer goes into its own assistant slot —
    convert_to_openai_messages records "{}" there, because whatever sits in that
    slot is what the model imitates next turn. The error is where the text
    belongs instead: this is the message the model reads to correct itself, and
    it cannot correct something it is never shown.
    """
    if not isinstance(raw, str):
        raw = json.dumps(raw, default=str)
    if len(raw) > _SENT_TEXT_LIMIT:
        raw = raw[:_SENT_TEXT_LIMIT] + f"... ({len(raw)} characters in total)"
    return f"You sent: {raw}"


def _recorded_wrapper_text(arguments):
    """The text inside a recorded-arguments wrapper, or None if this is a real call.

    Malformed arguments used to be recorded into the assistant slot as
    {"_unparsed_arguments": "<what was sent>"} so the outgoing request still
    parsed. Models copy what they find in that slot, so it came back as a real
    call — and when what it held happened to be valid, it was unwrapped and run,
    which taught the model the wrapper works. Conversations saved back then still
    carry it, so it is still recognised here; it is answered with a correction
    now rather than executed.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if isinstance(arguments, dict) and set(arguments) == {_RECORDED_WRAPPER_KEY}:
        text = arguments[_RECORDED_WRAPPER_KEY]
        return text if isinstance(text, str) else json.dumps(text, default=str)
    return None


def _mint_tool_call_id(request_params, model):
    """Mint a tool_call_id for a call the provider didn't attach one to.

    Delegates the format to generate_tool_id (tool_messages.py owns the
    Mistral 9-char-alphanumeric rule; hand-rolling a second format here would
    just be a new place for that rule to drift out of sync). The candidate is
    checked against every id already present in request_params["messages"] —
    both on an assistant's tool_calls and on any tool response — and bumped
    until it is unique, so this never hands out an id that collides with one
    already in flight for this request.
    """
    existing_ids = set()
    for message in request_params.get("messages") or []:
        for tool_call in message.get("tool_calls") or []:
            call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
            if call_id:
                existing_ids.add(call_id)
        call_id = message.get("tool_call_id")
        if call_id:
            existing_ids.add(call_id)

    n = 1
    candidate = generate_tool_id(n, model)
    while candidate in existing_ids:
        n += 1
        candidate = generate_tool_id(n, model)
    return candidate


def unrun_tool_calls(extra_calls, request_params, model):
    """Chunks answering the tool calls this turn cannot run.

    A turn runs exactly one block — respond() executes
    ``interpreter.messages[-1]`` and message_stream concatenates consecutive code
    chunks into one message, so a second call has nowhere to go. It used to be
    discarded silently where the stream was converted: the model asked for two
    things, one happened, and the history it read next turn contained no trace of
    the other. It either assumed the second had run or sent it again — and on a
    provider that streams calls without an index, re-sending it was what produced
    the concatenated arguments string in the first place.

    Each unrun call is recorded (so the provider sees a real assistant/tool pair)
    and answered with a response saying plainly that nothing in it happened and
    when to send it. One notice goes to the user, who would otherwise see one of
    two requested actions quietly not occur.
    """
    for call in extra_calls:
        function_call = call.get("function")
        if not isinstance(function_call, dict):
            function_call = {}
        call_id = call.get("id") or _mint_tool_call_id(request_params, model)
        yield _tool_call_chunk(call_id, function_call)
        yield _error_chunk(
            call_id,
            "Not run: one tool call runs per turn and this was not the first, so nothing "
            "in it happened. Send it again on your next turn, after reading the first "
            "call's output.",
        )
    yield {
        "role": "computer",
        "type": "notice",
        "format": "error",
        "content": (
            f"The model sent {len(extra_calls) + 1} tool calls in one turn; only the first ran. "
            "The rest were returned to the model unrun."
        ),
    }


def dispatch_function_call(llm, accumulated_deltas, request_params, tool_call_id_for_error, verbose, language):
    """Yield the chunks for the pending function call, if there is one."""
    # Process the converted function_call (if any) to yield code
    if accumulated_deltas.get("function_call"):
        function_call = accumulated_deltas["function_call"]
        function_name = function_call.get("name", "")

        # If we don't have tool_call_id yet, try to extract it from the last assistant message
        if not tool_call_id_for_error:
            # Look at the last message in the conversation to find tool_call_id
            messages = request_params.get("messages", [])
            for message in reversed(messages):
                if message.get("role") == "assistant" and "tool_calls" in message:
                    tool_calls = message["tool_calls"]
                    if isinstance(tool_calls, list) and len(tool_calls) > 0:
                        tool_call = tool_calls[0]
                        if isinstance(tool_call, dict) and "id" in tool_call:
                            tool_call_id_for_error = tool_call["id"]
                            break
                        elif hasattr(tool_call, "id"):
                            tool_call_id_for_error = tool_call.id
                            break

        # Ensure tool_call_id is a real, non-blank string, or None. Whitespace-only
        # ids are treated as absent too: a bare truthiness check would let "   "
        # through as if it were usable, and a blank id in a tool response is the
        # exact pairing failure this normalisation exists to prevent.
        if tool_call_id_for_error is not None and not isinstance(tool_call_id_for_error, str):
            tool_call_id_for_error = str(tool_call_id_for_error)
        if isinstance(tool_call_id_for_error, str) and not tool_call_id_for_error.strip():
            tool_call_id_for_error = None

        # The provider gave us no usable id. Mint one rather than leaving this
        # call id-less: every branch below needs a real tool_call_id to answer
        # with a properly paired role:tool message, which is what lets respond()
        # give the model a corrective turn instead of ending in silence.
        if tool_call_id_for_error is None:
            tool_call_id_for_error = _mint_tool_call_id(request_params, getattr(llm, "model", None))

        # A call whose arguments are a recorded-arguments wrapper is answered
        # before the per-tool branches, whatever tool it names: running it (which
        # is what happened when the text inside was valid) is what taught the
        # model the wrapper works, and every tool wants the same correction.
        wrapper_text = _recorded_wrapper_text(function_call.get("arguments"))
        if wrapper_text is not None:
            error_msg = (
                "Invalid tool call: the arguments were nested inside another object "
                "instead of being sent directly. Send the tool's own arguments as the "
                'arguments object, e.g. {"language": "python", "code": "print(1)"} for '
                f"execute. {_sent_text(wrapper_text)}"
            )
            yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
            if verbose:
                print(f"[ERROR] {error_msg}", flush=True)
            return

        # Only "execute" is supported as a direct tool call
        # Other functions (like toolbox.web.search) must be called from within Python code
        if function_name == "execute":
            raw_arguments = function_call.get("arguments")
            arguments = raw_arguments
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)

            # Validate arguments and yield code, or yield error as tool response
            if isinstance(arguments, dict):
                if language is None and "language" in arguments and "code" in arguments and arguments["language"]:
                    language = arguments["language"]

                if language is not None and "code" in arguments:
                    code_value = arguments["code"]
                    if isinstance(code_value, str):
                        # Yield the full code (since we converted after stream, code variable is empty)
                        if code_value:
                            yield {
                                "role": "assistant",
                                "type": "code",
                                "format": language,
                                "content": code_value,
                            }
                        else:
                            # Empty code - yield error as tool response
                            error_msg = (
                                "Invalid execute call: code is empty. "
                                "execute requires a non-empty 'code' string."
                            )
                            yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
                            if verbose:
                                print(
                                    f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True
                                )
                    else:
                        # Code is not a string - yield error as tool response
                        error_msg = (
                            f"Invalid execute call: code must be a string, got {type(code_value).__name__}. "
                            "execute requires 'code' as a string."
                        )
                        yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
                        if verbose:
                            print(f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True)
                else:
                    # Missing language or code - yield error as tool response
                    error_msg = (
                        f"Invalid execute call: missing required fields. "
                        f"execute requires 'language' and 'code'. Got: {list(arguments.keys())}. "
                        'Resend as e.g. {"language": "python", "code": "print(1)"}.'
                    )
                    if verbose:
                        print(f"[ERROR] {error_msg}. Arguments: {json.dumps(arguments, default=str)}", flush=True)
                        print(
                            f"[ERROR] tool_call_id_for_error: {repr(tool_call_id_for_error)}, type: {type(tool_call_id_for_error)}",
                            flush=True,
                        )
                    yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
            else:
                # Arguments is not a dict. Distinguish a syntax problem (the JSON
                # could not be parsed or repaired, so parse_partial_json handed
                # back its None sentinel) from a shape problem (it parsed fine but
                # to something other than an object) — a model told "got NoneType"
                # for a syntax error has no way to know it sent bad JSON at all,
                # and will likely resend the same broken payload.
                first, extra = _split_concatenated_calls(raw_arguments)
                if extra:
                    # The commonest way this fails in practice: the model wanted to
                    # run several things at once and expressed it by concatenating
                    # one arguments object after another. Saying only "invalid JSON"
                    # sent it round the same mistake several times, because nothing
                    # in that message points at the thing it actually did.
                    error_msg = (
                        f"Invalid execute call: {extra + 1} argument objects were concatenated into one "
                        "'arguments' string. execute takes exactly one call per turn. "
                        f"Resend just the first one: {json.dumps(first)}"
                    )
                elif isinstance(raw_arguments, str) and arguments is None:
                    # Quoting the text back matters more since it stopped being
                    # recorded in the assistant slot: this error is now the only
                    # place the model can see what it actually sent.
                    error_msg = (
                        "Invalid execute call: arguments were not valid JSON and could not be repaired. "
                        "execute requires a JSON object with 'language' and 'code', "
                        'e.g. {"language": "python", "code": "print(1)"}. '
                        f"{_sent_text(raw_arguments)}"
                    )
                else:
                    error_msg = (
                        f"Invalid execute call: arguments must be a dict, got {type(arguments).__name__}. "
                        "execute requires a JSON object with 'language' and 'code'. "
                        f"{_sent_text(raw_arguments)}"
                    )
                yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
                if verbose:
                    print(f"[ERROR] {error_msg}. Function call: {json.dumps(function_call, default=str)}", flush=True)
        elif function_name == "view_image":
            arguments = function_call.get("arguments")
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)
            path = isinstance(arguments, dict) and arguments.get("path")
            if not path or not isinstance(path, str):
                yield from _malformed_call(
                    tool_call_id_for_error, function_call, "view_image: path is required and must be a string."
                )
            elif not os.path.isabs(path):
                yield from _malformed_call(
                    tool_call_id_for_error,
                    function_call,
                    "view_image: path must be absolute (e.g. C:\\Users\\... on Windows, /home/... on Linux/Mac).",
                )
            elif not os.path.exists(path):
                yield from _malformed_call(
                    tool_call_id_for_error, function_call, f"view_image: file not found: {path}"
                )
            else:
                ext = os.path.splitext(path)[1].lstrip(".").lower()
                if ext not in VIEW_IMAGE_ALLOWED_EXTENSIONS:
                    yield from _malformed_call(
                        tool_call_id_for_error,
                        function_call,
                        f"view_image: unsupported file format '.{ext}'. "
                        f"Supported formats: {', '.join(sorted(VIEW_IMAGE_ALLOWED_EXTENSIONS))}. "
                        "PDF and other document formats are not supported.",
                    )
                else:
                    # Store the assistant's view_image call before the approval prompt,
                    # for the same reason every malformed branch records its call: an
                    # orphaned role:tool response makes process_messages invent an
                    # assistant message, and what it invents is an execute() call the
                    # model never made. This used to be its own "view_image_call" chunk
                    # type; it is the general tool_call record now, because one mechanism
                    # covering both is what stops the two drifting apart.
                    yield _tool_call_chunk(tool_call_id_for_error, function_call)
                    yield {
                        "type": "view_image_approval",
                        "paths": [path],
                    }
                    # f/r/n from terminal (single prompt): full res / resize / decline. "y" = legacy full res.
                    approval = getattr(llm.interpreter, "_view_image_approval", "n")
                    if approval in ("f", "r", "y"):
                        llm.interpreter._pending_view_image_path = path
                        llm.interpreter._pending_view_image_shrink = approval == "r"
                        content = "Image added; you will see it when you continue."
                    else:
                        content = "User declined to show image."
                    # Not an error — approval outcomes go straight out as role:tool,
                    # unlike the branches above which route through _malformed_call
                    # (no user-facing notice: the user just answered the prompt).
                    yield {
                        "role": "tool",
                        "tool_call_id": tool_call_id_for_error,
                        "type": "message",
                        "content": content,
                    }
        elif function_name == "edit":
            arguments = function_call.get("arguments")
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)

            if isinstance(arguments, dict):
                edit_language = arguments.get("language")
                edit_code = arguments.get("code")
                edit_target = arguments.get("target")

                valid_edit_languages = EDIT_LANGUAGES
                if not edit_language or edit_language not in valid_edit_languages:
                    error_msg = (
                        f"edit: invalid language {edit_language!r}. "
                        f"Must be one of: {', '.join(sorted(valid_edit_languages))}"
                    )
                elif edit_code is None:
                    error_msg = "edit: 'code' is required."
                elif not isinstance(edit_code, str):
                    error_msg = f"edit: 'code' must be a string, got {type(edit_code).__name__}"
                elif not edit_code.strip() and edit_language != "write":
                    error_msg = f"edit: 'code' cannot be empty for language {edit_language!r}."
                elif not edit_target:
                    error_msg = "edit: 'target' is required."
                elif not os.path.isabs(edit_target):
                    error_msg = f"edit: 'target' must be an absolute path, got: {edit_target!r}"
                else:
                    error_msg = None

                if error_msg:
                    yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
                else:
                    yield {
                        "role": "assistant",
                        "type": "edit",
                        "format": edit_language,
                        "content": edit_code,
                        "target": edit_target,
                    }
            else:
                error_msg = f"edit: arguments must be a JSON object, got: {type(arguments).__name__}"
                yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)

        elif function_name == "read":
            arguments = function_call.get("arguments")
            if isinstance(arguments, str):
                arguments = parse_partial_json(arguments)
            message, error_msg = read_call_message(arguments)
            if error_msg:
                yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
            else:
                yield message

        elif function_name:
            # Unsupported function call - yield error as tool response to maintain proper message ordering
            # The API expects: assistant (with tool_call) → tool (response) → user
            error_msg = (
                f"Unsupported function call: '{function_name}'. "
                f"Only 'execute', 'edit', 'read', and 'view_image' (vision models only) are supported as direct tool calls. "
                f"To use '{function_name}', call it from within Python code using the execute function. "
                f"For example: `toolbox.web.search('your query')`"
            )

            # Yield error as tool response so the model sees it and message ordering stays correct (assistant → tool → …).
            # Any assistant message content the model sent before this tool call is already yielded above with role "assistant".
            yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)

            if verbose:
                print(f"[ERROR] {error_msg}", flush=True)
                print(f"[ERROR] Function call details: {json.dumps(function_call, default=str)}", flush=True)
                # No `if tool_call_id_for_error:` guard here: an id is always minted
                # above, so the condition was dead and read as if it could be absent.
                print(
                    f"[ERROR] Yielding error as tool response with tool_call_id: {tool_call_id_for_error}",
                    flush=True,
                )
        else:
            # function_call present but its name is missing or empty. Every branch
            # above is keyed on function_name, so without this arm the call falls
            # off the end of the chain silently: nothing yielded, nothing logged,
            # and the model never learns its call was dropped.
            error_msg = (
                "Malformed tool call: function name is missing. "
                "Call one of 'execute', 'edit', 'read', or 'view_image' (vision models only)."
            )
            yield from _malformed_call(tool_call_id_for_error, function_call, error_msg)
            if verbose:
                print(f"[ERROR] {error_msg}. Function call: {json.dumps(function_call, default=str)}", flush=True)


# A malformed tool call is answered with a role:tool error, and respond() gives
# the model another turn to correct it — with no ceiling, so a model that could
# not correct itself billed a request per attempt until it happened to reply
# with text instead. Eight bad calls produced nine requests in testing. Three
# attempts is about what a person watching would tolerate before intervening.
MAX_CONSECUTIVE_TOOL_ERRORS = 3


def give_up_notice(attempts):
    """The chunk shown when a model cannot stop sending malformed tool calls.

    Ending the turn silently would look like a hang, so this says what
    happened and what the user can do about it.
    """
    return {
        "role": "computer",
        "type": "notice",
        "format": "error",
        "content": (
            f"The model sent {attempts} malformed tool calls in a row "
            "and is not recovering. Stopping here rather than retrying again — "
            "try rephrasing, or a different model."
        ),
    }
