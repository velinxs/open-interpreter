"""Desktop control needs a screen it can actually drive; this is the code that finds one.

pyautogui is an X11 client. On Wayland, and on a server with no display, it
has nothing to drive, so the agent is given a private Xvfb screen. The unit
tests pin the decisions (which screen, with what environment, started how);
one integration test, skipped where Xvfb is absent, proves the point of the
whole thing: a pointer moved on that screen really moves, and a screenshot of
it really has pixels.
"""

import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from interpreter.core.toolbox.display import virtual
from interpreter.core.toolbox.display.virtual import (
    DesktopUnavailable,
    VirtualDisplay,
    attach_desktop,
    start_virtual_display,
)


class _Popen:
    """Records what would have been launched."""

    launched = []

    def __init__(self, argv, **kwargs):
        self.argv, self.kwargs = argv, kwargs
        _Popen.launched.append(self)

    def poll(self):
        return None


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """No real X server: binaries 'exist', launches are recorded, the cookie step is a no-op."""
    _Popen.launched = []
    state = SimpleNamespace(up=[False, True], auth=str(tmp_path / "auth"))
    monkeypatch.setattr(virtual.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(virtual.subprocess, "Popen", _Popen)
    monkeypatch.setattr(virtual, "_ensure_cookie", lambda display, auth: None)
    monkeypatch.setattr(virtual, "_is_up", lambda display, auth: state.up.pop(0) if len(state.up) > 1 else state.up[0])
    monkeypatch.setattr(virtual.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(virtual.tempfile, "gettempdir", lambda: str(tmp_path))
    return state


# --- the screen's environment -----------------------------------------------


def test_applying_a_screen_corrects_the_variables_pyscreeze_reads():
    """Pointing at the screen sets DISPLAY and also fixes the session type.

    pyscreeze picks its screenshot backend from XDG_SESSION_TYPE and
    WAYLAND_DISPLAY and never looks at DISPLAY. Inherited from a Wayland login
    they make it refuse the X11 path against a working X server, so a correct
    DISPLAY alone produces black or failed screenshots.
    """
    environ = {"WAYLAND_DISPLAY": "wayland-0", "XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0", "HOME": "/h"}

    VirtualDisplay(display=":99", auth="/a/auth", started=True).apply(environ)

    assert environ == {"DISPLAY": ":99", "XAUTHORITY": "/a/auth", "XDG_SESSION_TYPE": "x11", "HOME": "/h"}


# --- starting one -----------------------------------------------------------


def test_missing_programs_are_named_with_the_install_command(monkeypatch):
    """Without Xvfb the error says which programs are missing and how to get them.

    The alternative is a FileNotFoundError from deep inside subprocess, which
    tells a user nothing about what desktop control needs.
    """
    monkeypatch.setattr(virtual.shutil, "which", lambda name: None if name in ("Xvfb", "xauth") else "/usr/bin/x")

    with pytest.raises(DesktopUnavailable) as caught:
        start_virtual_display()

    message = str(caught.value)
    assert "Xvfb, xauth" in message and "apt install xvfb" in message


def test_a_screen_that_is_already_up_is_reused_not_started_again(fakes):
    """A second session shares the running screen instead of failing on a busy display number.

    It also means the applications the agent left open are still there.
    """
    fakes.up = [True]

    screen = start_virtual_display(display=":99", auth=fakes.auth)

    assert screen.started is False
    assert _Popen.launched == []


def test_the_server_is_started_private_and_detached(fakes):
    """Xvfb gets an auth cookie, no TCP listener, and its own session.

    Without -auth any local user can watch or type into the agent's screen.
    Its own session keeps a Ctrl-C aimed at the interpreter from killing the
    screen and every application on it.
    """
    screen = start_virtual_display(display=":97", geometry="800x600x24", auth=fakes.auth, window_manager="openbox")

    server, manager = _Popen.launched
    assert server.argv == ["Xvfb", ":97", "-screen", "0", "800x600x24", "-auth", fakes.auth, "-nolisten", "tcp"]
    assert server.kwargs["start_new_session"] is True
    assert screen.started is True and screen.process is server


def test_a_window_manager_is_started_on_the_new_screen(fakes):
    """openbox runs against the virtual display, not the user's.

    Without a window manager nothing takes focus and keyboard input goes
    nowhere, so typing silently fails.
    """
    start_virtual_display(display=":97", auth=fakes.auth, window_manager="openbox")

    manager = _Popen.launched[1]
    assert manager.argv == ["openbox"]
    assert manager.kwargs["env"]["DISPLAY"] == ":97"
    assert "WAYLAND_DISPLAY" not in manager.kwargs["env"]


def test_a_server_that_exits_at_once_is_reported(fakes, monkeypatch):
    """If Xvfb dies on start the error points at its log and the usual cause."""
    fakes.up = [False]
    monkeypatch.setattr(_Popen, "poll", lambda self: 1)

    with pytest.raises(DesktopUnavailable, match="did not come up"):
        start_virtual_display(display=":97", auth=fakes.auth)


# --- choosing which screen to drive -----------------------------------------


def test_an_x11_session_is_driven_directly(fakes):
    """On X11 the real desktop works, so nothing is started and nothing is changed."""
    environ = {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}

    described = attach_desktop(environ=environ)

    assert "your x11 session" in described
    assert environ == {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}
    assert _Popen.launched == []


@pytest.mark.parametrize(
    "environ, reason",
    [
        ({"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, "Wayland"),
        ({}, "no display"),
    ],
)
def test_wayland_and_headless_get_a_private_screen(fakes, environ, reason):
    """Where the real screen cannot be driven, the process is pointed at a virtual one.

    On Wayland, DISPLAY is set (XWayland), which is exactly why checking
    DISPLAY alone picks the wrong screen.
    """
    described = attach_desktop(environ=environ)

    assert "private" in described and reason in described
    assert environ["DISPLAY"] == virtual.DEFAULT_DISPLAY
    assert environ["XDG_SESSION_TYPE"] == "x11" and "WAYLAND_DISPLAY" not in environ


def test_the_choice_can_be_forced(fakes):
    """OI_DESKTOP=virtual gives a private screen even on X11; =real refuses when there is none."""
    x11 = {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0", "OI_DESKTOP": "virtual"}
    assert "private" in attach_desktop(environ=x11)

    with pytest.raises(DesktopUnavailable, match="no DISPLAY"):
        attach_desktop(environ={"OI_DESKTOP": "real"})
    with pytest.raises(DesktopUnavailable, match="auto, real or virtual"):
        attach_desktop(environ={"OI_DESKTOP": "sideways"})


# --- the real thing ---------------------------------------------------------

_HAVE_X = all(shutil.which(name) for name in ("Xvfb", "xdpyinfo", "xauth", "scrot"))

_DRIVE = """
import pyautogui
pyautogui.FAILSAFE = False
pyautogui.moveTo(123, 77)
x, y = pyautogui.position()
shot = pyautogui.screenshot()
print(x, y, shot.size[0], shot.size[1])
"""


@pytest.mark.skipif(not _HAVE_X, reason="needs Xvfb, xdpyinfo, xauth and scrot")
@pytest.mark.timeout(90)
def test_a_pointer_moves_and_a_screenshot_has_pixels_on_a_real_virtual_screen(tmp_path):
    """On a screen this module started, pyautogui can move the pointer and capture the display.

    This is the claim "desktop control works here" reduced to something a
    machine can check: the move lands where it was sent and the capture has the
    geometry that was asked for. Run in a child process because pyautogui binds
    to DISPLAY at import.
    """
    screen = start_virtual_display(
        display=":93", geometry="640x480x24", auth=str(tmp_path / "auth"), window_manager="openbox"
    )
    try:
        assert screen.started is True
        result = subprocess.run(
            [sys.executable, "-c", _DRIVE],
            env=screen.apply(dict(os.environ)),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr[-800:]
        assert result.stdout.split() == ["123", "77", "640", "480"]
    finally:
        screen.stop()

    assert virtual._is_up(":93", str(tmp_path / "auth")) is False
