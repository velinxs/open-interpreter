"""A private X screen for desktop control, and the choice of which screen to drive.

Desktop control here is pyautogui: an X11 client that reads the screen and
sends synthetic input. That cannot work against a Wayland session (capture
through XWayland returns nothing usable, GNOME refuses its D-Bus screenshot to
anything but the shell, and input does not reach native Wayland windows), and
it cannot work on a server with no display at all. In both cases the agent
gets its own screen instead: an Xvfb server with a window manager, which it
can see and drive completely, and which also keeps it off the user's real
windows.

This started as a shell script outside the repository (`oi-xvfb`), called from
one user's profile, which is why desktop control worked on exactly one machine.
"""

import os
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

# 1280x800 keeps a screenshot cheap in image tokens while leaving room for real
# application windows.
DEFAULT_DISPLAY = ":99"
DEFAULT_GEOMETRY = "1280x800x24"
DEFAULT_WINDOW_MANAGER = "openbox"
START_TIMEOUT_SECONDS = 10.0


class DesktopUnavailable(RuntimeError):
    """No screen can be driven, and the message says what to install or set."""


@dataclass
class VirtualDisplay:
    """A running Xvfb screen and the environment that points a process at it."""

    display: str
    auth: str
    started: bool  # False when one was already running and has been reused
    process: subprocess.Popen | None = None
    window_manager: subprocess.Popen | None = None

    @property
    def env(self):
        """Variables to set (a value) or remove (None) so X clients use this screen.

        pyscreeze chooses its screenshot backend from XDG_SESSION_TYPE and
        WAYLAND_DISPLAY alone and never looks at DISPLAY, so a process that
        inherited a Wayland login refuses the X11 path even with DISPLAY
        pointing at a working X server. Both are corrected here.
        """
        return {
            "DISPLAY": self.display,
            "XAUTHORITY": self.auth,
            "XDG_SESSION_TYPE": "x11",
            "WAYLAND_DISPLAY": None,
        }

    def apply(self, environ=None):
        """Point `environ` (this process by default) at the screen."""
        environ = os.environ if environ is None else environ
        for key, value in self.env.items():
            if value is None:
                environ.pop(key, None)
            else:
                environ[key] = value
        return environ

    def stop(self):
        """Stop what this object started. A reused screen is left running."""
        for process in (self.window_manager, self.process):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def _is_up(display, auth):
    """Whether an X server answers on `display` with this auth cookie."""
    try:
        result = subprocess.run(
            ["xdpyinfo"],
            env={**os.environ, "DISPLAY": display, "XAUTHORITY": auth},
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _ensure_cookie(display, auth):
    """Give the screen an auth cookie, private to this user.

    Without `-auth` the X socket accepts any local user, who could then watch
    the agent's screen or type into it. On a shared machine that is a real
    exposure, and it costs one file to avoid.
    """
    if not os.path.exists(auth):
        os.close(os.open(auth, os.O_CREAT | os.O_WRONLY, 0o600))
    listed = subprocess.run(["xauth", "-f", auth, "list", display], capture_output=True, text=True)
    if not listed.stdout.strip():
        subprocess.run(["xauth", "-f", auth, "add", display, ".", secrets.token_hex(16)], check=True)


def start_virtual_display(
    display=None,
    geometry=None,
    auth=None,
    window_manager=None,
):
    """Start (or reuse) a private X screen. Returns a VirtualDisplay.

    Reuses a screen that is already up on `display`, so several sessions share
    one and the applications left open on it survive between runs.
    """
    display = display or os.environ.get("OI_XVFB_DISPLAY", DEFAULT_DISPLAY)
    geometry = geometry or os.environ.get("OI_XVFB_GEOMETRY", DEFAULT_GEOMETRY)
    auth = auth or os.environ.get("OI_XVFB_AUTH", os.path.expanduser("~/.oi-xvfb.auth"))
    window_manager = window_manager or os.environ.get("OI_XVFB_WM", DEFAULT_WINDOW_MANAGER)

    missing = [name for name in ("Xvfb", "xdpyinfo", "xauth") if shutil.which(name) is None]
    if missing:
        raise DesktopUnavailable(
            f"A virtual screen needs {', '.join(missing)}, which {'is' if len(missing) == 1 else 'are'} not "
            "installed. On Debian/Ubuntu: `sudo apt install xvfb x11-utils xauth openbox scrot`."
        )

    if _is_up(display, auth):
        return VirtualDisplay(display=display, auth=auth, started=False)

    _ensure_cookie(display, auth)
    log = open(os.path.join(tempfile.gettempdir(), "oi-xvfb.log"), "ab")
    # start_new_session: the screen outlives this session on purpose, and must
    # not die with a Ctrl-C aimed at the interpreter.
    server = subprocess.Popen(
        ["Xvfb", display, "-screen", "0", geometry, "-auth", auth, "-nolisten", "tcp"],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while not _is_up(display, auth):
        if server.poll() is not None or time.monotonic() > deadline:
            raise DesktopUnavailable(
                f"The virtual screen {display} did not come up; see {log.name}. "
                "Another X server may be using that display number (set OI_XVFB_DISPLAY)."
            )
        time.sleep(0.2)

    screen = VirtualDisplay(display=display, auth=auth, started=True, process=server)
    # A window manager is not optional for GUI automation: without one, windows
    # are never mapped where the app asks, nothing takes focus, and keyboard
    # input goes nowhere.
    if shutil.which(window_manager):
        screen.window_manager = subprocess.Popen(
            [window_manager],
            env=screen.apply(dict(os.environ)),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        time.sleep(0.5)
    return screen


def _session_kind(environ):
    """ "x11", "wayland" or "none" for the session this process inherited."""
    session = environ.get("XDG_SESSION_TYPE", "").strip().lower()
    if session in ("x11", "wayland"):
        return session
    if environ.get("WAYLAND_DISPLAY", "").strip():
        return "wayland"
    return "x11" if environ.get("DISPLAY", "").strip() else "none"


def attach_desktop(mode=None, environ=None):
    """Choose the screen desktop control will drive, and point this process at it.

    `mode` (or OI_DESKTOP): "real" uses the session as it is, "virtual" always
    uses a private screen, and "auto" (the default) uses the real one only when
    it is an X11 session, because that is the only kind that can be driven.

    Must run before pyautogui is first imported: it reads DISPLAY, and pyscreeze
    fixes its screenshot backend, at import. A profile is the right place.

    Returns a one-line description of the screen for the session banner.
    """
    environ = os.environ if environ is None else environ
    mode = (mode or environ.get("OI_DESKTOP", "auto")).strip().lower()
    if mode not in ("auto", "real", "virtual"):
        raise DesktopUnavailable(f"OI_DESKTOP must be auto, real or virtual, not {mode!r}.")

    kind = _session_kind(environ)
    if mode == "real" or (mode == "auto" and kind == "x11"):
        if kind == "none":
            raise DesktopUnavailable("OI_DESKTOP=real, but this session has no DISPLAY.")
        return f"your {kind} session ({environ.get('DISPLAY') or environ.get('WAYLAND_DISPLAY')})"

    screen = start_virtual_display()
    screen.apply(environ)
    size = (os.environ.get("OI_XVFB_GEOMETRY", DEFAULT_GEOMETRY)).rsplit("x", 1)[0]
    why = {"wayland": "a Wayland session cannot be driven", "none": "there is no display here"}.get(kind, "requested")
    return f"a private {size} X screen on {screen.display}, not your desktop ({why})"
