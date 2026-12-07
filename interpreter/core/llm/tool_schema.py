"""The tool definitions sent to function-calling models.

execute runs code, edit applies a file edit, read shows a file's numbered
lines, view_image shows the model an image. build_request_tools() picks which of them a given turn offers.
"""

import copy

from ..terminal.base_language import format_execute_language_description
from .tool_messages import _inline_user_image_in_turn_after_last_assistant_text

tool_schema = {
    "type": "function",
    "function": {
        "name": "execute",
        "description": (
            "Executes code on the user's machine **in the user's local environment** and returns the output. "
            "Runs programs and inspects the system. To look at a file use `read`; "
            "not for changing a file's contents: use `edit`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "The programming language (required parameter to the `execute` function)",
                    "enum": [
                        # This will be filled dynamically with the languages OI has access to.
                    ],
                },
                "code": {
                    "type": "string",
                    "description": "The code to execute (required)",
                },
            },
            "required": ["language", "code"],
        },
    },
}

from ..tools.file_edit import EDIT_LANGUAGES, available_edit_languages

# Raster image formats supported by view_image (vision APIs and Pillow). PDF and other documents are not supported.
VIEW_IMAGE_ALLOWED_EXTENSIONS = frozenset({"png", "jpg", "jpeg", "gif", "webp", "bmp"})

view_image_tool_schema = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": "Load an image from disk so you can see it. Only for files that actually exist on the user's machine at an absolute path they gave you or that code wrote. Do not invent paths (e.g. /mnt/data/, /tmp/placeholder). If the user already attached an image in this chat (inline / base64), describe that attachment directly—do not call view_image. Supported formats: PNG, JPEG, GIF, WebP, BMP. PDF is not supported. Path must be absolute (Windows: r'C:\\Users\\...', Mac/Linux: '/home/...').",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to an image file. Supported: PNG, JPEG, GIF, WebP, BMP. Must be an absolute path.",
                },
            },
            "required": ["path"],
        },
    },
}


# One line per edit language. Only the ones that can run here are sent (see
# available_edit_languages): describing gawk, yq, poke and comby to a model on
# a machine with none of them installed was most of this schema.
EDIT_LANGUAGE_NOTES = {
    "replace": (
        "change text already in the file. code: a `<<<<<<< SEARCH` line, the exact old lines, "
        "a `=======` line, the new lines, a `>>>>>>> REPLACE` line. The old text must occur exactly once "
        "(add neighbouring lines to make it unique); empty new text deletes the lines. Prefer this."
    ),
    "write": "create a NEW file; code is the whole file. Errors if the file exists.",
    "sed": "sed script, applied in place. For regex edits.",
    "jq": "jq filter for a JSON file, applied in place.",
    "patch": "unified diff body, applied to the file.",
    "gawk": "GNU awk program, applied in place.",
    "yq": "yq (mikefarah) expression for YAML, TOML or XML, applied in place.",
    "comby": "structural match template, a `---` line, then the rewrite template.",
    "poke": "GNU poke statements for a binary file; do not use .file.",
}


def build_edit_tool_schema(languages=None):
    """The `edit` tool, describing only the given languages (default: those installed)."""
    languages = list(languages if languages is not None else available_edit_languages())
    notes = "\n".join(f"  {name}: {EDIT_LANGUAGE_NOTES[name]}" for name in languages)
    return {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Edit or create a file at an absolute path. Languages:\n"
                f"{notes}\n"
                "target must be absolute. Never wrap these in bash."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": languages},
                    "code": {"type": "string", "description": "The edit, in that language"},
                    "target": {"type": "string", "description": "Absolute path to the file"},
                },
                "required": ["language", "code", "target"],
            },
        },
    }


# Every language, for callers that want the complete description (tests, docs).
edit_tool_schema = build_edit_tool_schema(sorted(EDIT_LANGUAGE_NOTES, key=list(EDIT_LANGUAGE_NOTES).index))


read_tool_schema = {
    "type": "function",
    "function": {
        "name": "read",
        "description": (
            "Show lines of a text file, each as `number<TAB>text`. The number is not part of the file: "
            "never put it in an edit. Shows 250 lines unless you pass start and end; "
            "a longer file says how to read on."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the file"},
                "start": {"type": "integer", "description": "First line to show (default 1)"},
                "end": {"type": "integer", "description": "Last line to show"},
            },
            "required": ["path"],
        },
    },
}


def build_request_tools(interpreter, messages=None):
    """Build the ``tools`` array sent on the chat completions API request (deep copy)."""
    import copy

    languages = interpreter.terminal.languages
    execute_tool = copy.deepcopy(tool_schema)
    execute_tool["function"]["parameters"]["properties"]["language"]["enum"] = [lang.name.lower() for lang in languages]
    execute_tool["function"]["parameters"]["properties"]["language"]["description"] = (
        format_execute_language_description(languages)
    )
    tools = [execute_tool, build_edit_tool_schema(), copy.deepcopy(read_tool_schema)]
    if getattr(interpreter.llm, "supports_vision", None) is True:
        if messages is None or not _inline_user_image_in_turn_after_last_assistant_text(messages):
            tools.append(copy.deepcopy(view_image_tool_schema))
    return tools
