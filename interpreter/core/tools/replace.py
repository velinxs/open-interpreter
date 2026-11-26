"""replace: exact-text search and replace for the `edit` tool.

The other `edit` languages hand the model a program (sed, jq, gawk) or a diff
(patch) to write, and each can fail for reasons the model cannot see: a binary
that is not installed, `patch` refusing a context line containing a non-ASCII
character, sed quoting. This one needs no binary and has one rule: the SEARCH
text must occur exactly once in the file, character for character. If it does
not, nothing is written and the error says where the text actually is, with
line numbers, so the next attempt can be right.

The model writes one or more blocks in `code`:

    <<<<<<< SEARCH
    text that is in the file now
    =======
    text to put there instead
    >>>>>>> REPLACE

Several blocks are one atomic edit: each is located in the original file, and
if any fails, none is applied. An empty REPLACE section deletes the matched
lines. A line that is exactly `=======` cannot appear inside a SEARCH section,
because the first one ends it.
"""

import difflib
import os
import shutil
import tempfile
from pathlib import Path

from .line_numbers import format_numbered

SEARCH_MARK = "<<<<<<< SEARCH"
DIVIDER = "======="
REPLACE_MARK = ">>>>>>> REPLACE"

# Lines of the edited file echoed back around each change. Enough to confirm
# the edit landed where intended without pasting the file into the context.
CONTEXT_LINES = 2
MAX_SHOWN_LINES = 20

# "Closest text" is a hint, not a guarantee: below this ratio it is more
# likely to mislead than to help, so say nothing instead.
FUZZY_MIN_RATIO = 0.6
FUZZY_MAX_LINES = 20000
MAX_HINT_LINES = 8


class ReplaceError(ValueError):
    """The edit cannot be applied; the file was not touched."""


class Plan:
    """The result of applying every block in memory, before anything is written."""

    def __init__(self, real_path, old, new, crlf, windows):
        self.real_path = real_path
        self.old = old
        self.new = new  # LF text; the writer restores CRLF
        self.crlf = crlf
        self.windows = windows  # per block: (first, last) line numbers in `new`


def parse_blocks(code):
    """[(search, replace)] from the SEARCH/REPLACE blocks in `code`."""
    lines = code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks = []
    state = "between"
    search, replace = [], []
    for number, line in enumerate(lines, 1):
        marker = line.rstrip()
        if state == "between":
            if marker == SEARCH_MARK:
                state, search = "search", []
            elif line.strip():
                raise ReplaceError(
                    f"replace: line {number} of code is {line[:60]!r}, outside a block. "
                    f"Each block is a line `{SEARCH_MARK}`, the text to find, a line `{DIVIDER}`, "
                    f"the new text, then a line `{REPLACE_MARK}`."
                )
        elif state == "search":
            if marker == DIVIDER:
                state, replace = "replace", []
            elif marker in (SEARCH_MARK, REPLACE_MARK):
                raise ReplaceError(f"replace: line {number} of code has `{marker}` before the `{DIVIDER}` line.")
            else:
                search.append(line)
        else:
            if marker == REPLACE_MARK:
                blocks.append(("\n".join(search), "\n".join(replace)))
                state = "between"
            elif marker in (SEARCH_MARK, DIVIDER):
                raise ReplaceError(
                    f"replace: line {number} of code has `{marker}` where `{REPLACE_MARK}` should end the block."
                )
            else:
                replace.append(line)
    if state != "between":
        want = DIVIDER if state == "search" else REPLACE_MARK
        raise ReplaceError(f"replace: the last block is not closed; it needs a line `{want}`.")
    if not blocks:
        raise ReplaceError(
            f"replace: no block found in code. Write `{SEARCH_MARK}`, the text to find, `{DIVIDER}`, "
            f"the new text, `{REPLACE_MARK}`."
        )
    return blocks


def _find_all(text, needle):
    """Start offset of every occurrence, overlapping ones included.

    Overlaps count because "aa" in "aaa" is two candidate edits, and an edit
    the model cannot place unambiguously should be refused, not guessed.
    """
    found = []
    at = text.find(needle)
    while at != -1:
        found.append(at)
        at = text.find(needle, at + 1)
    return found


def _line_of(text, offset):
    return text.count("\n", 0, offset) + 1


def _shown(lines, first):
    """Numbered lines, cut short if a very long span would flood the context."""
    if len(lines) > MAX_SHOWN_LINES:
        kept = lines[:MAX_SHOWN_LINES]
        return format_numbered(kept, first) + f"\n{'':>6}\t... ({len(lines) - MAX_SHOWN_LINES} more lines)"
    return format_numbered(lines, first)


def _where_it_is_instead(text, search):
    """A hint for a SEARCH that is not in the file: where the nearest text is."""
    file_lines = text.split("\n")
    wanted = search.split("\n")
    count = len(wanted)
    if count > len(file_lines):
        return ""

    # Same words, different whitespace: the commonest miss, and the one where
    # saying "indentation or tabs" saves the model several guesses.
    stripped_wanted = [line.strip() for line in wanted]
    stripped_file = [line.strip() for line in file_lines]
    for start in range(len(file_lines) - count + 1):
        if stripped_file[start : start + count] == stripped_wanted:
            window = file_lines[start : start + count]
            return (
                f"\nThat text is at line {start + 1}, but its spaces or tabs differ. Copy it exactly:\n"
                f"{_shown(window[:MAX_HINT_LINES], start + 1)}"
            )

    if len(file_lines) > FUZZY_MAX_LINES:
        return ""
    joined = "\n".join(wanted)
    best, best_start = 0.0, None
    for start in range(len(file_lines) - count + 1):
        candidate = "\n".join(file_lines[start : start + count])
        matcher = difflib.SequenceMatcher(None, candidate, joined)
        if matcher.quick_ratio() <= best:
            continue
        ratio = matcher.ratio()
        if ratio > best:
            best, best_start = ratio, start
    if best_start is None or best < FUZZY_MIN_RATIO:
        return ""
    window = file_lines[best_start : best_start + count]
    return f"\nThe closest text is at line {best_start + 1}:\n{_shown(window[:MAX_HINT_LINES], best_start + 1)}"


def _span_for_deletion(text, start, end):
    """Widen a whole-line span to take one newline with it.

    Deleting "b" from "a\\nb\\nc" with a plain replace leaves "a\\n\\nc": the
    line is empty, not gone. When an empty REPLACE removes whole lines, the
    newline after them goes too (the one before, if they were the last lines).
    """
    at_line_start = start == 0 or text[start - 1] == "\n"
    at_line_end = end == len(text) or text[end] == "\n"
    if not (at_line_start and at_line_end):
        return start, end
    if end < len(text):
        return start, end + 1
    if start > 0:
        return start - 1, end
    return start, end


def plan_blocks(target, blocks):
    """Apply [(search, replace)] to the file in memory. Raises ReplaceError, touching nothing."""
    real_path = os.path.realpath(target)
    try:
        text = Path(real_path).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ReplaceError(
            f"replace: {target} is not UTF-8 text, so it cannot be edited by text. Use `poke` for a binary file."
        ) from None

    crlf = "\r\n" in text
    if crlf:
        if "\n" in text.replace("\r\n", ""):
            raise ReplaceError(
                f"replace: {target} mixes CRLF and LF line endings, so a multi-line match could silently "
                "miss. Make the endings consistent first."
            )
        text = text.replace("\r\n", "\n")

    spans = []
    for index, (search, replacement) in enumerate(blocks, 1):
        label = f"block {index}" if len(blocks) > 1 else "the block"
        if not search.strip("\n"):
            raise ReplaceError(
                f"replace: {label} has an empty SEARCH section. Say which text to replace; "
                "to create a new file use `write`."
            )
        if search == replacement:
            raise ReplaceError(f"replace: {label} has the same text in SEARCH and REPLACE, so nothing would change.")
        offsets = _find_all(text, search)
        if not offsets:
            raise ReplaceError(
                f"replace: {label} was not found in {target}. Nothing was changed.{_where_it_is_instead(text, search)}"
            )
        if len(offsets) > 1:
            lines = ", ".join(str(_line_of(text, offset)) for offset in offsets[:8])
            more = f" and {len(offsets) - 8} more" if len(offsets) > 8 else ""
            raise ReplaceError(
                f"replace: {label} matches {len(offsets)} places in {target} (lines {lines}{more}). "
                "Nothing was changed. Add the lines around the one you mean so it matches exactly once."
            )
        start, end = offsets[0], offsets[0] + len(search)
        if replacement == "":
            start, end = _span_for_deletion(text, start, end)
        spans.append((start, end, replacement, index))

    spans.sort()
    for (_, previous_end, _, previous), (start, _, _, current) in zip(spans, spans[1:]):
        if start < previous_end:
            raise ReplaceError(
                f"replace: blocks {previous} and {current} overlap in {target}. Nothing was changed. "
                "Merge them into one block."
            )

    pieces, cursor, new_length = [], 0, 0
    windows = []
    for start, end, replacement, _ in spans:
        kept = text[cursor:start]
        pieces.append(kept)
        new_length += len(kept)
        pieces.append(replacement)
        # Offsets in the new text, so the confirmation quotes the lines as
        # they will be, not as they were.
        windows.append((new_length, new_length + len(replacement), replacement))
        new_length += len(replacement)
        cursor = end
    pieces.append(text[cursor:])
    new = "".join(pieces)

    ranges = []
    for begin, finish, replacement in windows:
        first_line = _line_of(new, begin)
        last_line = first_line + replacement.count("\n") if replacement else first_line
        ranges.append((first_line, last_line, bool(replacement)))
    return Plan(real_path, text, new, crlf, ranges)


def plan_replace(target, code):
    """plan_blocks for SEARCH/REPLACE text, as the model writes it."""
    return plan_blocks(target, parse_blocks(code))


def _confirmation(plan, target):
    new_lines = plan.new.split("\n")
    total = len(new_lines)
    parts = []
    for first, last, kept in plan.windows:
        low = max(1, first - CONTEXT_LINES)
        high = min(total, (last if kept else first) + CONTEXT_LINES)
        span = f"{first}-{last}" if kept and last > first else str(first)
        heading = f"lines {span} now" if kept else f"deleted at line {first}; lines {low}-{high} now"
        parts.append(f"{heading}:\n{_shown(new_lines[low - 1 : high], low)}")
    blocks = len(plan.windows)
    noun = "block" if blocks == 1 else "blocks"
    return f"Replaced {blocks} {noun} in {target}.\n" + "\n".join(parts)


def run_blocks(target, blocks):
    """Apply [(search, replace)] and write the file atomically. Returns what changed."""
    plan = plan_blocks(target, blocks)
    data = plan.new.replace("\n", "\r\n") if plan.crlf else plan.new
    directory = os.path.dirname(plan.real_path)
    # The temp file lives next to the real file so os.replace never crosses a
    # filesystem, and the write goes to the symlink's target so the link
    # itself survives the edit.
    fd, temp = tempfile.mkstemp(prefix=os.path.basename(plan.real_path) + ".", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data.encode("utf-8"))
        # mkstemp creates 0600; without this an edit to a 0644 file would
        # quietly make it private.
        shutil.copymode(plan.real_path, temp)
        os.replace(temp, plan.real_path)
        temp = None
    finally:
        if temp and os.path.exists(temp):
            os.remove(temp)
    return _confirmation(plan, target)


def run_replace(target, code):
    """Apply SEARCH/REPLACE text and write the file atomically. Returns what changed."""
    return run_blocks(target, parse_blocks(code))


def replace_text(target, old, new):
    """Replace `old`, which must occur exactly once, with `new`; the same engine without the block syntax.

    For code calling it directly (`toolbox.files.edit`). The block format
    cannot carry text that has a `=======` line in it, and a program has no
    reason to go through it.
    """
    return run_blocks(target, [(old.replace("\r\n", "\n"), new.replace("\r\n", "\n"))])


def dry_run_replace(target, code):
    """The preview shown before approval: a unified diff, and nothing written."""
    try:
        plan = plan_replace(target, code)
    except ReplaceError as error:
        return {"output": str(error), "ok": False}
    diff = difflib.unified_diff(
        plan.old.splitlines(keepends=True),
        plan.new.splitlines(keepends=True),
        fromfile=target,
        tofile=target,
    )
    return {"output": "".join(diff), "ok": True}
