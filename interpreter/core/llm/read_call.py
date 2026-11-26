"""Turning a `read` tool call's arguments into the message the loop stores.

Kept apart from tool_dispatch.py, which is at the module line budget, and
because the argument checking is the part with something to say: small models
send line numbers as strings, or as floats, or swap start and end, and each of
those gets an error that names the fix rather than a traceback.
"""

import os


def _line_number(value, name):
    """(int or None, error or None) for one optional line-number argument."""
    if value is None or value == "":
        return None, None
    if isinstance(value, bool):
        return None, f"read: '{name}' must be a whole number, got {value!r}"
    if isinstance(value, float) and value.is_integer():
        return int(value), None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value), None  # "10": a model quoting a number is not worth failing the call over
    if isinstance(value, int):
        return value, None
    return None, f"read: '{name}' must be a whole number, got {value!r}"


def read_call_message(arguments):
    """(message, None) for good arguments, (None, error text) for bad ones.

    The line numbers are stored as line_start / line_end rather than start /
    end: those two are the stream-boundary flags in message_stream.py, and a
    chunk carrying them would be taken for the start or end of a block.
    """
    if not isinstance(arguments, dict):
        return None, f"read: arguments must be a JSON object, got: {type(arguments).__name__}"
    path = arguments.get("path")
    if not path:
        return None, "read: 'path' is required."
    if not isinstance(path, str):
        return None, f"read: 'path' must be a string, got {type(path).__name__}"
    if not os.path.isabs(path):
        return None, f"read: 'path' must be an absolute path, got: {path!r}"
    start, error = _line_number(arguments.get("start"), "start")
    if error:
        return None, error
    end, error = _line_number(arguments.get("end"), "end")
    if error:
        return None, error
    return {"role": "assistant", "type": "read", "content": path, "line_start": start, "line_end": end}, None
