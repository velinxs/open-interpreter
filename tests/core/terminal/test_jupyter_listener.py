"""The thread that reads a kernel's output must never share its channel, or outlive it.

One listener thread per execute request reads the kernel's iopub socket. Three
things went wrong when that was loose, and each cost real sessions:

- two listeners alive at once, so the old one took and discarded the new run's
  first messages and the command looked like it never ran;
- a listener still polling the socket when `terminate()` closed it, which makes
  libzmq call abort() and kills the whole process ("Fatal Python error:
  Aborted", seen twice in full-suite runs on 2026-11-25);
- a listener filtering on an id that a later request had overwritten.

These tests use a fake kernel client so none of it depends on timing against a
real kernel, which is what made the failure intermittent in the first place.
"""

import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from interpreter.core.terminal.languages import jupyter_language
from interpreter.core.terminal.languages.jupyter_language import JupyterLanguage


def _language():
    """A JupyterLanguage wired to fakes: no kernel process, no sockets."""
    lang = JupyterLanguage.__new__(JupyterLanguage)
    lang.interpreter = SimpleNamespace(llm=SimpleNamespace(supports_vision=False))
    lang.finish_flag = False
    lang.listener_thread = None
    lang._execution_id = None
    lang._restarting = False
    lang.km = mock.Mock()
    lang.km.is_alive.return_value = True
    lang.kc = mock.Mock()
    return lang


def _idle_forever(timeout=None):
    """An iopub read that never has a message, like a kernel busy computing."""
    time.sleep(0.01)
    raise queue.Empty


def _stream(parent_id, text):
    return {
        "parent_header": {"msg_id": parent_id},
        "header": {"msg_type": "stream"},
        "msg_type": "stream",
        "content": {"text": text},
    }


def _idle(parent_id):
    return {
        "parent_header": {"msg_id": parent_id},
        "header": {"msg_type": "status"},
        "msg_type": "status",
        "content": {"execution_state": "idle"},
    }


class _Deferred:
    """Stands in for threading.Thread: records the target instead of running it."""

    targets = []

    def __init__(self, target, daemon=None):
        _Deferred.targets.append(target)

    def start(self):
        pass

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


@pytest.fixture
def deferred(monkeypatch):
    _Deferred.targets = []
    monkeypatch.setattr(jupyter_language.threading, "Thread", _Deferred)
    return _Deferred.targets


def test_a_superseded_listener_returns_without_reading_the_channel(deferred):
    """Once a newer request starts, the older listener stops before its next read.

    A join cannot always stop a listener in time, so each one also checks its
    generation. If the stale one read even once, the message it took would be
    one the new run was waiting for.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(side_effect=["id-1", "id-2"])
    lang._execute_code("print(1)", queue.Queue())
    lang._execute_code("print(2)", queue.Queue())
    lang.kc.iopub_channel.get_msg = mock.Mock(side_effect=AssertionError("a stale listener read the channel"))

    deferred[0]()

    lang.kc.iopub_channel.get_msg.assert_not_called()
    assert lang.finish_flag is False, "a stale listener must not end the new run"


def test_a_listener_keeps_filtering_on_its_own_request_id(deferred):
    """Output is matched to the request that caused it, not to whatever `self` says now.

    `self._execution_id` is overwritten by the next request. A listener that
    read it live would start discarding its own run's output the moment that
    happened.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(return_value="id-1")
    out = queue.Queue()
    lang._execute_code("print('hi')", out)
    lang._execution_id = "some-later-request"
    lang.kc.iopub_channel.get_msg = mock.Mock(side_effect=[_stream("id-1", "hi\n"), _idle("id-1")])

    deferred[0]()

    assert out.get_nowait() == {"type": "console", "format": "output", "content": "hi\n"}
    assert lang.finish_flag is True


def test_another_requests_messages_are_ignored_not_delivered(deferred):
    """The tail of an interrupted block does not appear as the next block's output."""
    lang = _language()
    lang.kc.execute = mock.Mock(return_value="id-2")
    out = queue.Queue()
    lang._execute_code("print('new')", out)
    lang.kc.iopub_channel.get_msg = mock.Mock(
        side_effect=[_stream("id-1", "old tail\n"), _idle("id-1"), _stream("id-2", "new\n"), _idle("id-2")]
    )

    deferred[0]()

    assert out.get_nowait()["content"] == "new\n"
    assert out.empty()


def test_the_previous_listener_is_gone_before_the_next_request_is_sent():
    """A new request is not sent while an older listener can still read the channel.

    After an interrupt the old listener lives for a moment. Sending the next
    request in that window lets it consume the reply.
    """
    lang = _language()
    lang.kc.iopub_channel.get_msg = _idle_forever
    alive_when_sent = []

    def _execute(code):
        previous = lang.listener_thread
        alive_when_sent.append(previous is not None and previous.is_alive())
        return f"id-{len(alive_when_sent)}"

    lang.kc.execute = _execute
    try:
        lang._execute_code("first", queue.Queue())
        first = lang.listener_thread
        assert first.is_alive()

        lang._execute_code("second", queue.Queue())

        assert alive_when_sent == [False, False]
        assert not first.is_alive()
    finally:
        lang._retire_listener()


def test_terminate_stops_the_listener_before_closing_the_channels():
    """The socket is closed only after the thread polling it has exited.

    Closing it under a thread inside zmq's poll makes libzmq abort() the
    process. The order is the whole fix, so the fake records it.
    """
    lang = _language()
    lang.kc.iopub_channel.get_msg = _idle_forever
    lang.kc.execute = mock.Mock(return_value="id-1")
    lang._execute_code("while True: pass", queue.Queue())
    listener = lang.listener_thread
    assert listener.is_alive()
    alive_at_close = []
    lang.kc.stop_channels = lambda: alive_at_close.append(listener.is_alive())

    lang.terminate()

    assert alive_at_close == [False]
    lang.km.shutdown_kernel.assert_called_once()


def test_a_restart_stops_the_listener_before_closing_the_channels(monkeypatch):
    """Replacing a dead kernel follows the same order as shutting one down."""
    lang = _language()
    lang.kc.iopub_channel.get_msg = _idle_forever
    lang.kc.execute = mock.Mock(return_value="id-1")
    lang._execute_code("import os; os._exit(1)", queue.Queue())
    listener = lang.listener_thread
    alive_at_close = []
    lang.kc.stop_channels = lambda: alive_at_close.append(listener.is_alive())
    monkeypatch.setattr(JupyterLanguage, "_configure_kernel", lambda self: None)

    lang._restart_kernel()

    assert alive_at_close == [False]


def test_the_listener_cannot_keep_the_process_alive():
    """Listener threads are daemons, so one that is stuck cannot block interpreter exit."""
    lang = _language()
    lang.kc.iopub_channel.get_msg = _idle_forever
    lang.kc.execute = mock.Mock(return_value="id-1")
    try:
        lang._execute_code("pass", queue.Queue())
        assert lang.listener_thread.daemon is True
    finally:
        lang._retire_listener()


def test_a_broken_channel_does_not_burn_its_retries_instantly(deferred, monkeypatch):
    """Read errors are retried with a pause, and stop at once if the listener was retired.

    The loop allowed 100 retries with no delay, so a closed channel produced a
    hundred "Jupyter error" lines in a few milliseconds and then a traceback.
    """
    lang = _language()
    lang.kc.execute = mock.Mock(return_value="id-1")
    lang._execute_code("pass", queue.Queue())
    sleeps = []
    monkeypatch.setattr(jupyter_language.time, "sleep", sleeps.append)
    calls = []

    def _broken(timeout=None):
        calls.append(1)
        if len(calls) == 3:
            lang._listener_generation += 1  # retired mid-failure, as terminate() does
        raise RuntimeError("channel closed")

    lang.kc.iopub_channel.get_msg = _broken

    deferred[0]()

    assert len(calls) == 3, "it kept reading a channel that had been closed on purpose"
    assert sleeps == [0.05, 0.05]


def test_retiring_from_the_listener_thread_itself_does_not_deadlock():
    """A listener that triggers a restart must not try to join itself."""
    lang = _language()
    lang.listener_thread = threading.current_thread()

    lang._retire_listener(timeout=0.01)

    assert lang._listener_generation == 1


def test_a_new_kernel_is_confirmed_ready_before_anything_is_sent(monkeypatch):
    """Construction waits for the kernel's own ready handshake, then runs setup code.

    The old wait was "the heartbeat answers, then half a second". That does not
    mean the shell socket is bound or that our iopub subscription has joined,
    so under load the first request was dropped or its reply was published
    before we were listening, and the session sat until the idle timeout.
    """
    order = []
    client = mock.Mock()
    client.wait_for_ready.side_effect = lambda timeout=None: order.append("ready")
    manager = mock.Mock()
    manager.client.return_value = client
    monkeypatch.setattr(jupyter_language, "KernelManager", lambda **kwargs: manager)
    monkeypatch.setattr(JupyterLanguage, "_configure_kernel", lambda self: order.append("setup"))

    JupyterLanguage(SimpleNamespace(llm=SimpleNamespace(supports_vision=False)))

    assert order == ["ready", "setup"]
    client.is_alive.assert_not_called()


@pytest.mark.timeout(150)
def test_kernels_started_side_by_side_all_answer_promptly():
    """Six real kernels started at once each run their first block within seconds.

    This is the reproduction of the multi-minute stalls: with the heartbeat
    wait, three parallel starts were fine and six hung for over two minutes.
    Sub-agents start kernels in parallel, and so does a test suite.
    """
    count = 6
    results = [None] * count
    languages = [None] * count

    def start(index):
        began = time.monotonic()
        interp = SimpleNamespace(
            llm=SimpleNamespace(supports_vision=False),
            verbose=False,
            debug=False,
            toolbox=SimpleNamespace(_has_imported_toolbox_api=False, import_toolbox_api=False),
        )
        languages[index] = JupyterLanguage(interp)
        output = "".join(
            str(chunk.get("content", ""))
            for chunk in languages[index].run("print(6 * 7)")
            if chunk.get("format") == "output"
        )
        results[index] = (time.monotonic() - began, "42" in output)

    threads = [threading.Thread(target=start, args=(index,)) for index in range(count)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
    finally:
        for language in languages:
            if language is not None:
                language.terminate()

    assert all(result is not None and result[1] for result in results), results
    assert max(result[0] for result in results) < 60, results


def test_a_test_timeout_or_exit_is_not_turned_into_console_output(monkeypatch):
    """Only ordinary errors become output; a BaseException leaves run() as itself.

    run() ended in a bare `except:`, which also caught SystemExit and the
    exception pytest-timeout raises. A hung kernel therefore never failed a
    test: the timeout fired, became a traceback in the "output", and the test
    carried on and passed several minutes late.
    """

    class Stop(BaseException):
        pass

    lang = _language()
    lang.imported_modules = set()
    monkeypatch.setattr(JupyterLanguage, "preprocess_code", lambda self, code: code)

    def _boom(self, code, message_queue):
        raise Stop()

    monkeypatch.setattr(JupyterLanguage, "_execute_code", _boom)

    with pytest.raises(Stop):
        list(lang.run("print(1)"))


def test_an_ordinary_error_while_running_is_still_reported_as_output(monkeypatch):
    """The narrowing did not change the normal case: a failure inside run() is shown."""
    lang = _language()
    lang.imported_modules = set()
    monkeypatch.setattr(JupyterLanguage, "preprocess_code", lambda self, code: code)

    def _boom(self, code, message_queue):
        raise RuntimeError("kernel went away")

    monkeypatch.setattr(JupyterLanguage, "_execute_code", _boom)

    chunks = list(lang.run("print(1)"))

    assert any("kernel went away" in str(chunk.get("content")) for chunk in chunks)
