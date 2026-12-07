import os
import stat
import subprocess

import pytest

from interpreter.core.core import OpenInterpreter
from interpreter.core.utils.truncate_output import truncate_output


class FakeInterpreter:
    """The spill bookkeeping on its own, without building a whole interpreter."""

    _spill_file_path = OpenInterpreter._spill_file_path
    _open_spill = OpenInterpreter._open_spill
    _record_full_output = OpenInterpreter._record_full_output

    def __init__(self, path, max_output=100):
        self.max_output = max_output
        self._spill_path = str(path)
        self._spill_message = None
        self._spill_index = 0
        self._spill_pending = ""
        self._spill_size = 0
        self._spill_body_end = None


def feed(oi, message, text, chunk_size=10):
    """Stream `text` into the archive the way console chunks arrive."""
    note = None
    for i in range(0, len(text), chunk_size):
        note = oi._record_full_output(message, text[i : i + chunk_size])
    return note


def test_nothing_is_written_while_the_output_fits(tmp_path):
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)
    note = feed(oi, {}, "x" * 50)
    assert note is None
    assert not path.exists()


def test_full_output_is_recoverable_after_truncation(tmp_path):
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)
    payload = "".join(f"line {i}\n" for i in range(500))
    note = feed(oi, {}, payload)

    assert note is not None
    assert payload in path.read_text()


def test_each_block_is_appended_not_overwritten(tmp_path):
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)
    first = "A" * 400
    second = "B" * 400
    feed(oi, {"m": 1}, first)
    feed(oi, {"m": 2}, second)

    contents = path.read_text()
    assert first in contents
    assert second in contents
    assert contents.index(first) < contents.index(second)
    assert "OI OUTPUT BLOCK 1" in contents
    assert "OI OUTPUT BLOCK 2" in contents


def test_one_commands_block_can_be_cut_out_of_the_archive_by_its_markers(tmp_path):
    """Each command's output sits between its own BLOCK n / END BLOCK n lines.

    The notice names a block number; this is what makes that number usable,
    with awk here and equally with grep or sed.
    """
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)
    feed(oi, {"m": 1}, "AAAA\n" * 100)
    feed(oi, {"m": 2}, "BBBB\n" * 100)

    extracted = subprocess.run(
        ["awk", "/^===== OI OUTPUT BLOCK 2 =/,/^===== END BLOCK 2 /", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    assert "BBBB" in extracted
    assert "AAAA" not in extracted


def test_archive_is_not_world_readable(tmp_path):
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)
    feed(oi, {}, "x" * 400)

    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert not mode & stat.S_IRGRP
    assert not mode & stat.S_IROTH


def test_writes_stay_linear_in_the_size_of_the_output(tmp_path):
    """Each chunk must append only what is new.

    Rewriting the whole block per chunk is O(n^2): output arrives per line, so a
    few hundred KB over a few thousand lines turns into hundreds of MB written.
    """
    path = tmp_path / "outputs.log"
    oi = FakeInterpreter(path, max_output=100)

    written = 0
    real_open_spill = oi._open_spill

    class CountingFile:
        def __init__(self, f):
            self._f = f

        def write(self, data):
            nonlocal written
            written += len(data)
            return self._f.write(data)

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            self._f.__enter__()
            return self

        def __exit__(self, *exc):
            return self._f.__exit__(*exc)

    oi._open_spill = lambda p: CountingFile(real_open_spill(p))

    payload = "y" * 20_000
    feed(oi, {}, payload, chunk_size=20)  # 1000 chunks

    # Body written once, plus one small footer rewrite per chunk.
    assert written < 4 * len(payload)


def test_the_truncation_notice_is_one_short_line():
    """The notice is a single line of a few dozen tokens, naming the archive.

    It stays in history with the output and is re-sent with every later
    request. The old one was six lines, about 190 tokens with its archive
    note, repeating advice the system prompt already gives.
    """
    import tiktoken

    out = truncate_output("z" * 5000, max_output_chars=100, spill_note="Full text: /tmp/o.log, block 3; grep that file.")

    notice, rest = out.split("\n", 1)
    assert notice.startswith("[Output truncated: 5,000 characters, first and last 50 shown.")
    assert "Full text: /tmp/o.log, block 3" in notice and notice.endswith("]")
    assert len(tiktoken.get_encoding("cl100k_base").encode(notice)) <= 45
    assert rest == "z" * 50 + "\n[...]\n" + "z" * 50


def test_without_an_archive_the_notice_says_how_to_ask_for_less():
    """With nowhere to point, the notice suggests shaping the command instead."""
    out = truncate_output("z" * 5000, max_output_chars=100)

    assert "grep" in out.split("\n", 1)[0]
    assert "Full text" not in out


def test_streamed_output_keeps_one_notice_and_its_real_beginning():
    """Truncating again as each chunk arrives never stacks notices or loses the head.

    This is how output really arrives: a chunk is appended to text that was
    already truncated, and the result is truncated again. The old notice
    embedded the data's length, so its own "remove the previous notice" check
    stopped matching once more output came in: notices piled up at the top and
    pushed the first lines of the real output out of the kept head.
    """
    lines = [f"line {n:04d} " + "x" * (n % 7) + "\n" for n in range(400)]
    content, total = "", 0
    for line in lines:
        total += len(line)
        content = truncate_output(content + line, max_output_chars=600, total=total)

    assert content.count("[Output truncated: ") == 1
    notice, body = content.split("\n", 1)
    assert f"{total:,} characters" in notice, "the notice should report the real size, not the truncated one"
    assert body.startswith("line 0000 "), body[:60]
    assert body.rstrip().endswith(lines[-1].rstrip())


@pytest.mark.parametrize("max_output", [50, 100, 1000])
def test_short_output_is_left_alone(max_output):
    data = "small"
    assert truncate_output(data, max_output_chars=max_output) == data
