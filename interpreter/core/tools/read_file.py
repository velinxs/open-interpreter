"""read: show a text file's lines with their numbers.

The model used to read files through `execute` (`cat`, `sed -n '1,40p'`), which
gives no line numbers, so it could not say where a problem was, could not ask
for the next piece, and had to guess which of several matching lines an edit
meant. Here each line carries its number in the same format `replace` quotes
in its errors, and a long file comes in pieces with an instruction for fetching
the next one.
"""

import os
from pathlib import Path

from .line_numbers import format_numbered

# A screenful or two. A small model's context is the scarce thing, and the
# reply says how to continue, so the default errs short.
DEFAULT_LINES = 250
MAX_LINES = 1000
# A minified bundle is one line of megabytes; showing it whole would drown the
# context in a single "line".
MAX_LINE_CHARS = 2000
BINARY_SNIFF_BYTES = 8192


def _clip(line):
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} ...[{len(line) - MAX_LINE_CHARS} more characters]"


def run_read(path, start=None, end=None):
    """Numbered lines `start`..`end` (1-based, inclusive) of the file at `path`."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("read: 'path' is required and must be a non-empty string")
    if not os.path.isabs(path):
        raise ValueError(f"read: 'path' must be an absolute path, got: {path!r}")
    target = Path(path)
    if target.is_dir():
        raise ValueError(f"read: {path} is a directory. List it with `execute` (`ls`).")
    if not target.is_file():
        raise FileNotFoundError(f"read: file not found: {path}")

    start = 1 if start is None else start
    if start < 1:
        raise ValueError(f"read: 'start' counts from 1, got {start}")
    if end is not None and end < start:
        raise ValueError(f"read: 'end' ({end}) is before 'start' ({start})")

    raw = target.read_bytes()
    if b"\0" in raw[:BINARY_SNIFF_BYTES]:
        raise ValueError(f"read: {path} looks like a binary file. Inspect it with `execute` (`file`, `xxd`).")
    if not raw:
        return "(empty file)"

    # \n only: `replace` counts lines by "\n", and splitlines() would also break
    # on form feeds and Unicode separators, so the two tools would disagree on
    # which line is which.
    lines = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the final newline ends the last line; it does not start another
    total = len(lines)

    if start > total:
        raise ValueError(f"read: {path} has {total} lines, so there is nothing at line {start}.")
    last = min(total, end if end is not None else start + DEFAULT_LINES - 1, start + MAX_LINES - 1)

    shown = format_numbered([_clip(line) for line in lines[start - 1 : last]], start)
    if last < total:
        shown += f"\n[lines {start}-{last} of {total}. For more, read again with start={last + 1}.]"
    return shown
