"""Running a pending `read`: confirm if the policy asks, then show the file.

Mirrors run_pending_code in run_code.py. Approval goes through the same
policy as `execute`, keyed on language "read" with the path as the text, so
the allowlist and denylist rules a user already has for `cat` behave the same
for this tool: reading a file is not made easier to do silently by being a
different tool.
"""

import traceback

from .tools.read_file import run_read


def run_pending_read(interpreter, state):
    """Generator: yields the confirmation and the result; returns "break" or "continue"."""
    message = interpreter.messages[-1]
    path = message["content"]
    first, last = message.get("line_start"), message.get("line_end")

    try:
        yield {
            "role": "computer",
            "type": "confirmation",
            "format": "read",
            "content": {"format": "read", "content": path, "line_start": first, "line_end": last},
        }
    except GeneratorExit:
        return "break"

    try:
        output = run_read(path, first, last)
    except KeyboardInterrupt:
        return "break"
    except Exception as error:
        output = traceback.format_exc() if interpreter.debug else str(error)

    # Same two chunks an edit ends with: the result, then the end-of-execution
    # signal that closes the output block (see the edit branch in respond.py).
    yield {"role": "computer", "type": "console", "format": "output", "content": output}
    yield {"role": "computer", "type": "console", "format": "active_line", "content": None}
    return "continue"
