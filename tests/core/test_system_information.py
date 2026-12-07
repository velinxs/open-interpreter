"""The System Information block: what it says, and where it sits.

It answers the questions the model could not answer before — what am I, what
machine is this, and where will my code run — and it sits at the very end of
the prompt because the working directory is the one line that can change
mid-session.
"""

import os
import platform

from interpreter.core.default_system_message import desktop_environment, operating_system
from interpreter.core.utils.assemble_system_message import assemble_system_message


def test_the_prompt_names_the_model_and_the_working_directory(offline_interpreter):
    """Asked what it runs on, the model should not have to invent an answer."""
    offline_interpreter.llm.model = "ollama_chat/qwen-thinking:latest"

    prompt = assemble_system_message(offline_interpreter)

    assert "- You are: ollama_chat/qwen-thinking:latest" in prompt
    assert f"- $PWD: {os.getcwd()}" in prompt


def test_system_information_is_last(offline_interpreter):
    """Everything stable sits in front of the one volatile line."""
    offline_interpreter.toolbox.import_toolbox_api = True

    prompt = assemble_system_message(offline_interpreter)
    after = prompt.rsplit("## System Information", 1)[1]

    assert "toolbox" not in after, "the toolbox listing must come before the volatile block"
    assert after.strip().endswith(os.getcwd())


def test_changing_directory_only_changes_the_tail(offline_interpreter, tmp_path):
    """A cd must not invalidate the cached prefix of the prompt.

    Providers cache a prefix, so a working directory named early would throw
    away the instructions, the language notes and the toolbox listing on every
    cd. Named last, it costs only its own line.
    """
    offline_interpreter.toolbox.import_toolbox_api = True
    before = assemble_system_message(offline_interpreter)

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        after = assemble_system_message(offline_interpreter)
    finally:
        os.chdir(cwd)

    shared = len(os.path.commonprefix([before, after]))
    assert shared > len(before) - 200, f"a cd invalidated {len(before) - shared} characters of prompt"


def test_the_operating_system_is_named_not_just_the_kernel():
    """"Linux" does not tell the model which package manager to use.

    platform.system() was the whole answer, so the model could not choose
    between apt, dnf and pacman, or know which config paths exist, and either
    guessed from the shell prompt or spent a turn asking. The distribution and
    its version come from /etc/os-release.
    """
    named = operating_system()

    assert named, "the OS line must never be empty"
    if platform.system() == "Linux":
        try:
            expected = platform.freedesktop_os_release()
        except OSError:
            return  # a container without /etc/os-release; the fallback is tested below
        pretty = expected.get("PRETTY_NAME") or expected.get("NAME")
        if pretty:
            assert pretty in named, f"the distribution is missing from {named!r}"
            # The kernel release is deliberately absent: it cost ~11 tokens on
            # every request (version strings tokenize badly) and is decisive
            # far less often than the distribution, which picks the package
            # manager. `uname -r` answers it on demand.
            assert platform.release() not in named, f"the kernel release should not be here: {named!r}"


def test_an_os_without_os_release_falls_back_to_the_kernel(monkeypatch):
    """A container with no /etc/os-release must not break the prompt.

    freedesktop_os_release() raises OSError when the file is absent, which
    would otherwise propagate out of every system message on a distroless or
    scratch image.
    """
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "release", lambda: "6.1.0-test")

    def no_file():
        raise OSError("No such file or directory: /etc/os-release")

    monkeypatch.setattr(platform, "freedesktop_os_release", no_file)

    assert operating_system() == "Linux 6.1.0-test"


def test_the_desktop_session_is_named_so_gui_work_can_be_judged(offline_interpreter, monkeypatch):
    """The model must be told which window server it is dealing with.

    Screen capture and synthetic input go through X11 tooling, the clipboard is
    wl-copy on Wayland and xclip on X11, and nothing in the prompt said which
    applied — so the choice was a guess that half worked.
    """
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    assert desktop_environment() == "KDE/X11 (:0)"
    assert "- Desktop: KDE/X11" in assemble_system_message(offline_interpreter)


def test_a_wayland_session_with_xwayland_is_not_reported_as_x11(monkeypatch):
    """DISPLAY being set does not make a Wayland session an X11 one.

    This is the distinction that decides whether GUI automation can work at
    all: under Wayland, X11 tooling reaches XWayland clients only, so a capture
    can come back blank and synthetic clicks can land nowhere. Calling such a
    session "X11" because DISPLAY exists would tell the model the opposite of
    the truth.
    """
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("XDG_CURRENT_DESKTOP", raising=False)

    described = desktop_environment()

    assert described.startswith("Wayland"), described
    assert "XWayland :0" in described, described


def test_a_headless_host_says_so_instead_of_staying_silent(monkeypatch):
    """Omitting the line would read as "unknown"; it should read as "no screen".

    Over SSH with no display, the model attempted screenshots and reported the
    resulting X error as a bug to debug. Stating the absence is what stops that.
    """
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)

    assert "headless" in desktop_environment()


def test_the_vendor_prefix_is_stripped_from_the_desktop_name(monkeypatch):
    """`ubuntu:GNOME` means GNOME; the prefix is noise the model would echo."""
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")
    monkeypatch.delenv("DISPLAY", raising=False)

    assert desktop_environment() == "GNOME/Wayland"


def test_mac_and_windows_are_not_called_headless(monkeypatch):
    """They always have a window server, and never set the XDG variables.

    Reporting "no graphical session" there would be false on every working
    laptop, so those platforms report nothing and leave the OS line to say it.
    """
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    for system in ("Darwin", "Windows"):
        monkeypatch.setattr(platform, "system", lambda system=system: system)
        assert desktop_environment() is None, f"{system} must not be described as headless"


def test_the_desktop_line_stays_inside_the_cached_prefix(offline_interpreter):
    """It is stable for the session, so it must sit before the volatile $PWD.

    Anything added after $PWD would be re-sent on every cd; anything stable
    placed after it also pushes the cache boundary later than it needs to be.
    """
    prompt = assemble_system_message(offline_interpreter)
    if "- Desktop:" not in prompt:
        return  # macOS/Windows, where the line is deliberately absent

    assert prompt.index("- Desktop:") < prompt.index("- $PWD:")


def test_a_deleted_working_directory_does_not_crash_the_prompt(offline_interpreter, tmp_path):
    """os.getcwd() raises if the directory was removed under us; say so instead."""
    from interpreter.core.default_system_message import working_directory

    cwd = os.getcwd()
    doomed = str(tmp_path / "doomed")
    os.mkdir(doomed)
    os.chdir(doomed)
    try:
        os.rmdir(doomed)
        assert "unknown" in working_directory()
    except OSError:
        pass  # some platforms refuse to remove the directory you are standing in
    finally:
        os.chdir(cwd)


def test_text_in_the_system_prompt_is_never_executed(offline_interpreter, tmp_path):
    """`{{ ... }}` in the prompt is text, not Python to run.

    The assembled prompt used to be passed through a templater that executed
    anything between double braces in the kernel, unapproved. Custom
    instructions and a server client's own system prompt both flow into that
    text, so sending a system message was enough to run code on the host.
    """
    marker = tmp_path / "ran"
    payload = "{{open(" + repr(str(marker)) + ", 'w').write('x')}}"
    offline_interpreter.custom_instructions = "Be brief. " + payload
    offline_interpreter._server_request_system = "client says " + payload

    prompt = assemble_system_message(offline_interpreter)

    assert not marker.exists()
    assert prompt.count(payload) == 2
