"""
Desktop control: the model looks at a screen and drives the mouse and keyboard.

    interpreter --os                     # with the default model
    interpreter --os --model <a vision model>

Works with any model that can see images (remote, or local through ollama). It
uses the ordinary session loop and the toolbox's `mouse`, `keyboard` and
`display`; clicking by description (`mouse.click("Save")`) asks the session's
own model where things are, so nothing extra has to be installed for it.

Which screen: an X11 session is driven directly. A Wayland session cannot be
(pyautogui is an X11 client), and a server has no screen at all, so in both
cases the agent gets a private Xvfb screen with a window manager. Applications
it launches open there, where it can see and click them, and it cannot touch
your real windows. Force either with OI_DESKTOP=real or OI_DESKTOP=virtual;
OI_XVFB_DISPLAY / OI_XVFB_GEOMETRY change the screen. See
`interpreter/core/toolbox/display/virtual.py`.

Each step asks for approval. That is deliberate: the tools being approved move
a mouse and type into whatever window has focus. Add `-y` for an unattended run.

This docstring is free: a .py profile is executed and discarded, so nothing
here is sent to the model. Only `custom_instructions` below is.
"""

from interpreter import interpreter
from interpreter.core.toolbox.display.virtual import DesktopUnavailable, attach_desktop

# Before anything imports pyautogui: it reads DISPLAY, and its screenshot
# backend is chosen from XDG_SESSION_TYPE, at import time. Profiles are applied
# before the toolbox touches either.
try:
    _screen = attach_desktop()
except DesktopUnavailable as _error:
    _screen = None
    interpreter.display_message(f"> **Desktop control is not available:** {_error}\n")

# os=True keeps only the last two screenshots in the request (a stale screenshot
# is worse than none, because the model acts on it) and adds "take a screenshot
# to verify" to the loop message.
interpreter.os = True
# The verify loop: without it the model announces success after the action
# rather than after confirming the action worked.
interpreter.loop = True
# Lists the mouse/keyboard/display callables in the system message; it is what
# makes them discoverable at all.
interpreter.toolbox.import_toolbox_api = True

# Short on purpose: this ships with every request. The toolbox listing already
# gives each callable and its required arguments, and `mouse.click(x, y)`
# corrects coordinate misuse in its own error, so neither is repeated here.
# What is left is what neither can supply: the verify loop, description over
# pixels, and that a wrong click is not harmless.
interpreter.custom_instructions = """
## Screen work

Look, act, look again: `toolbox.display.view()` shows you the screen. Never
report a GUI task done without a screenshot, taken after the action, that
shows it done. Expected something and it is not there? Scroll before
concluding it is absent.

Say what to click rather than guessing pixels: `toolbox.mouse.click("Save")`,
`toolbox.mouse.click(icon="gear icon")`. Use coordinates only when a
description cannot name the target, or a find just handed them to you. A wrong
click is not a no-op; it lands on whatever is actually there.

Check the Desktop line below. A black screenshot, or a click that lands
nowhere, means this screen cannot be driven: say so, do not retry.

Do not close, minimise or type into a window you were not asked to touch; you
cannot see what is unsaved in it.
""".strip()

if _screen:
    interpreter.display_message(
        f"> **Desktop control** on {_screen}.\n\n"
        "Each step asks for approval; add `-y` to skip. The model must be able to see images.\n"
    )
