"""A forked child must not inherit responsibility for the parent's terminals.

Terminal registers every live instance in a module-level WeakSet so an atexit
hook can shut their Jupyter kernels and shells down. A fork copies that set into
the child, where the objects refer to runtimes the child does not own — so the
child's ordinary exit ran the hook and terminated the *parent's* kernels. The
parent then looked like it had crashed for no reason, which is the hardest kind
of failure to attribute, because the thing that killed it had already exited.

Ported from endolith/open-interpreter f2f2d7a7.
"""

import os

import pytest

from interpreter.core.terminal import terminal as terminal_module


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="no os.register_at_fork on this platform")
def test_a_forked_child_sees_no_inherited_terminals():
    """The child's registry is empty while the parent keeps its own entries.

    Uses a sentinel object rather than a real Terminal: the question is whether
    the registry is cleared in the child, and booting a kernel to ask it would
    make the test slow and flaky for no extra coverage.
    """

    class _Sentinel:
        """Weak-referenceable stand-in for a live Terminal."""

    sentinel = _Sentinel()
    terminal_module._LIVE_TERMINALS.add(sentinel)
    try:
        assert len(terminal_module._LIVE_TERMINALS) >= 1

        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:  # child
            try:
                os.close(read_fd)
                count = len(terminal_module._LIVE_TERMINALS)
                os.write(write_fd, str(count).encode())
                os.close(write_fd)
            finally:
                # _exit, not sys.exit: a normal exit would run the atexit hook,
                # which is the very thing being guarded against.
                os._exit(0)

        os.close(write_fd)
        child_count = int(os.read(read_fd, 16) or b"-1")
        os.close(read_fd)
        os.waitpid(pid, 0)

        assert child_count == 0, "the child inherited the parent's terminal registry"
        assert sentinel in terminal_module._LIVE_TERMINALS, "the parent must keep its own"
    finally:
        terminal_module._LIVE_TERMINALS.discard(sentinel)
