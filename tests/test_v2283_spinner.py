"""Tests for V2.28.3: the braille spinner shown during long steps."""
import io
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from squarepak import spinner
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best

try:
    import pty
except ImportError:  # Windows has no pseudo-terminals
    pty = None

ROOT = Path(__file__).resolve().parents[1]
BRAILLE = re.compile('[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]')


class FakeTerminal(io.StringIO):
    """A text stream that says it is a terminal, with a chosen encoding."""

    def __init__(self, encoding='utf-8'):
        """Make the stream.

        Args:
            encoding (str): the encoding it reports. Defaults to 'utf-8'.
        """
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self):
        """The reported encoding.

        Returns:
            str: the encoding.
        """
        return self._encoding

    def isatty(self):
        """Report a terminal.

        Returns:
            bool: True.
        """
        return True


def screen(text):
    """What a terminal shows after carriage returns overwrite each line.

    Args:
        text (str): raw output.

    Returns:
        list[str]: the visible lines, trailing spaces removed.
    """
    lines = []
    for line in text.replace('\r\n', '\n').split('\n'):
        cur = ''
        for part in line.split('\r'):
            cur = part + cur[len(part):]
        lines.append(cur.rstrip())
    return lines


def test_spinner_draws_and_keeps_printed_lines_whole(monkeypatch):
    """On a terminal the spinner cycles braille frames with the label, and printed lines stay whole.

    Args:
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    monkeypatch.delenv('SQUAREPAK_NO_SPINNER', raising=False)
    term = FakeTerminal()
    monkeypatch.setattr(sys, 'stdout', term)
    monkeypatch.setattr(sys, 'stderr', term)
    with spinner.Spinner('search-ga', stream=term, interval=0.02):
        spinner.status('search-ga n=491 (puzzle 1/3)')
        spinner.detail('GPU relax: step 50/1500')
        time.sleep(0.2)
        print('n=491: current side 22.676803228')
        time.sleep(0.2)
    raw = term.getvalue()
    assert len(set(BRAILLE.findall(raw))) >= 3
    assert 'search-ga n=491 (puzzle 1/3) · GPU relax: step 50/1500' in raw
    visible = [ln for ln in screen(raw) if ln]
    assert visible == ['n=491: current side 22.676803228'], visible
    assert sys.stdout is term


def test_spinner_off_when_not_a_terminal_or_switched_off(monkeypatch):
    """No spinner when output goes to a file or pipe, or with SQUAREPAK_NO_SPINNER set.

    Args:
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    pipe = io.StringIO()
    with spinner.Spinner('gate', stream=pipe, interval=0.02) as sp:
        time.sleep(0.1)
    assert not sp.enabled and pipe.getvalue() == ''
    monkeypatch.setenv('SQUAREPAK_NO_SPINNER', '1')
    term = FakeTerminal()
    with spinner.Spinner('gate', stream=term, interval=0.02) as sp:
        time.sleep(0.1)
    assert not sp.enabled and term.getvalue() == ''


def test_ascii_frames_when_braille_cannot_be_shown(monkeypatch):
    """A console whose encoding has no braille gets | / - \\ instead.

    Args:
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    monkeypatch.delenv('SQUAREPAK_NO_SPINNER', raising=False)
    term = FakeTerminal(encoding='cp1252')
    monkeypatch.setattr(sys, 'stdout', term)
    monkeypatch.setattr(sys, 'stderr', term)
    with spinner.Spinner('certify', stream=term, interval=0.02):
        time.sleep(0.15)
    raw = term.getvalue()
    assert not BRAILLE.search(raw) and re.search(r'[|/\\-] certify', raw)


def test_status_without_a_spinner_does_nothing():
    """status and detail are safe to call when no spinner runs (library use, tests)."""
    spinner.status('anything')
    spinner.detail('anything')


@pytest.mark.skipif(pty is None or os.name == 'nt', reason='uses a POSIX pseudo-terminal')
def test_polish_angles_shows_the_spinner_on_a_terminal(tmp_path):
    """polish-angles run on a pseudo-terminal shows the spinner and leaves a clean screen.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    port = tmp_path / 'port'
    for n in (2, 3, 5, 6):
        save_best(grid(n), str(port))
    env = dict(os.environ)
    env.pop('SQUAREPAK_NO_SPINNER', None)
    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, '-m', 'squarepak', 'polish-angles', '--n', '2,3,5,6', '--minutes', '0.05',
                             '--workers', '2', '--portfolio', str(port), '--output', str(tmp_path / 'p.csv')],
                            stdout=slave, stderr=slave, stdin=slave, cwd=ROOT, env=env)
    os.close(slave)
    buf = b''
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    proc.wait(timeout=120)
    raw = buf.decode('utf-8', 'replace')
    assert proc.returncode == 0
    assert re.search('[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] polish-angles: \\d+/4 puzzles done', raw), raw[-500:]
    visible = [ln for ln in screen(raw) if ln]
    assert visible[-1].startswith('polish-angles done') and not any(BRAILLE.search(ln) for ln in visible), visible
