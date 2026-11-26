"""One line-numbering format for everything the model reads back.

The `read` tool and the `replace` engine both show file lines with their
numbers, and the model copies text out of one and into the other. They must
agree on the format or the model learns to strip a prefix in one place and
not the other, so both call this function.
"""

# Wide enough for a 6-digit line number, so columns stay aligned in any file a
# model would plausibly open; the tab keeps the number unambiguous from the
# line's own leading spaces, which matter for Python and YAML.
NUMBER_WIDTH = 6


def format_numbered(lines, first_number=1):
    """Lines as `<number><TAB><text>`, one per line, joined by newlines."""
    return "\n".join(f"{number:>{NUMBER_WIDTH}}\t{line}" for number, line in enumerate(lines, first_number))
