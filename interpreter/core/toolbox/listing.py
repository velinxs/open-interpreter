"""How the toolbox is described to the model: one sentence per module, then its calls.

The listing used to be 61 lines of `toolbox.mouse.click(*args, ...)` and
nothing else. It said what could be called and never what anything was for or
when to reach for it, and it opened with thirty mouse, keyboard and display
calls in sessions that were editing code. A model shown that did not use the
toolbox: nothing told it that `toolbox.files` is how to read a file, or that
`toolbox.web` exists when it needs a page.

Here each module gets a sentence saying what it is for, and its calls sit
under it without the `toolbox.<module>.` prefix repeated on every line, which
is what pays for the sentences.
"""

# What each module is for, and when to use it. Read by the model on every
# request, so each one is a single clause, and each says something the call
# names below it do not already say.
MODULE_SUMMARIES = {
    "files": "read and change files. Use these, not `cat`, `sed -i` or heredocs.",
    "web": "search the web and read a page as markdown; no browser needed.",
    "browser": "one web page kept open across steps: log in, click, fill forms.",
    "ai": "ask this model a side question; `query` and `summarize` take text too long to read at once.",
    "ai2": "answers with a fixed shape: yes/no, or one choice from a list.",
    "actions": "Python routines saved from earlier sessions. `list()` before writing one again.",
    "vision": "describe or OCR an image file when you cannot view images yourself.",
    "display": "see the screen: `view()` shows it to you, `find()` locates things on it.",
    "mouse": "move and click, by on-screen text or by description.",
    "keyboard": "type text and press keys.",
    "clipboard": "read and set the clipboard.",
    "os": "desktop notifications, and the text the user has selected.",
}

# Desktop control. Listed call by call only in a desktop session (`--os`): a
# coding or systems session otherwise paid for thirty call names it would not
# use, ahead of the ones it would.
DESKTOP_MODULES = ("display", "mouse", "keyboard", "clipboard", "os")

# Most useful first, because models weight what they read first.
MODULE_ORDER = ("files", "web", "browser", "ai", "ai2", "actions", "vision") + DESKTOP_MODULES


def module_of(brief):
    """`web` from `toolbox.web.search(query, ...)`."""
    return brief.split(".")[1].split("(")[0]


def grouped_listing(toolbox):
    """The default listing: `toolbox.<module>: <what it is for>` then that module's calls."""
    desktop = bool(getattr(toolbox.interpreter, "os", False))
    by_module = {}
    for tool in toolbox._get_all_toolbox_tools_list():
        for method in toolbox._extract_tool_info(tool)["methods"]:
            module = module_of(method["brief"])
            by_module.setdefault(module, []).append(method["brief"][len(f"toolbox.{module}.") :])

    ordered = [name for name in MODULE_ORDER if name in by_module]
    ordered += [name for name in by_module if name not in ordered]  # a new module still appears

    lines, collapsed = [], []
    for module in ordered:
        if module in DESKTOP_MODULES and not desktop:
            collapsed.append(module)
            continue
        summary = MODULE_SUMMARIES.get(module, "")
        lines.append(f"toolbox.{module}: {summary}".rstrip(": ").rstrip())
        lines.append("  " + ", ".join(by_module[module]))
    if collapsed:
        lines.append(
            f"toolbox.{', .'.join(collapsed)}: desktop control (see the screen, click, type). "
            f"`help(toolbox.{collapsed[0]})` lists the calls."
        )
    return "\n".join(lines)
