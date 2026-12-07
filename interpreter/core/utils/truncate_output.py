"""Cutting console output down to its head and tail, with one line saying so."""

# Every notice starts with this, which is how the previous one is recognised
# and replaced when more output arrives.
NOTICE_PREFIX = "[Output truncated: "


def truncate_output(data, max_output_chars=2800, spill_note=None, total=None):
    """Keep the first and last halves of `max_output_chars`, under a one-line notice.

    Called again each time a chunk is appended to output that is already
    truncated, so it must recognise its own notice and replace it. The notice
    used to be found by comparing against a freshly built copy, which embedded
    the length of the data; the length had changed, the comparison failed, and
    a second notice was stacked on the first while the real head of the output
    was pushed out. Matching the fixed prefix cannot drift.

    The notice is one line. It used to be six, about 190 tokens with the
    archive note, repeating advice the system prompt already gives, and it is
    kept in history and re-sent with every later request.

    `total` is the real length of the output when the caller knows it (the
    archive counts every chunk); otherwise the length seen here is used, which
    undercounts once truncation has started.
    """
    had_notice = data.startswith(NOTICE_PREFIX)
    if had_notice:
        end = data.find("]\n")
        data = data[end + 2 :] if end != -1 else data

    if len(data) <= max_output_chars and not had_notice:
        return data

    shown = max_output_chars // 2
    size = total if total is not None else len(data)
    where = f" {spill_note}" if spill_note else " Re-run it shaped to the answer (grep, head, tail, wc -l)."
    notice = f"{NOTICE_PREFIX}{size:,} characters, first and last {shown:,} shown.{where}]\n"
    return notice + data[:shown] + "\n[...]\n" + data[-shown:]
