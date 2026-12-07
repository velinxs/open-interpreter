from ..default_system_message import system_information


def assemble_system_message(interpreter):
    """Build the rendered system prompt before tool/text-mode appendices (matches respond.py)."""
    system_message = interpreter.system_message

    for language in interpreter.terminal.languages:
        if hasattr(language, "system_message"):
            system_message += "\n\n" + language.system_message

    if interpreter.custom_instructions:
        system_message += "\n\n## User's Custom Instructions\n\n" + interpreter.custom_instructions

    server_request_system = getattr(interpreter, "_server_request_system", None)
    if server_request_system:
        system_message += "\n\n## Client system prompt\n\n" + server_request_system

    if interpreter.toolbox.import_toolbox_api:
        if interpreter.toolbox.system_message not in system_message:
            system_message = system_message + "\n\n" + interpreter.toolbox.system_message

    # Last, after the language notes and the toolbox listing, so a change of
    # working directory costs the cache only these few lines.
    system_message += "\n\n" + system_information(interpreter)

    # Returned as written. This text used to be passed through a templater that
    # executed anything between `{{` and `}}` as Python in the kernel, with no
    # approval. The system message, the custom instructions and (in server mode)
    # the client's own system prompt all flow in here, so a client could run
    # code just by sending a system message.
    return system_message.strip()
