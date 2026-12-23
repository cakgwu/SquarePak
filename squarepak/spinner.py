"""A braille spinner that shows a run is still working during long steps (V2.28.3).

Every command runs under one Spinner (cli.main). A background thread redraws the last line of
the terminal ten times a second: a braille frame, what the run is waiting on, and the time since
the run started, e.g.

    ⠹ polish-angles: 412/969 puzzles done, 14 running  12:34

Long steps say what they wait on with status("..."): the LP jobs, polish-angles' puzzles, GPU
relaxing, Kaggle downloads, certify and gate. While the spinner runs, sys.stdout and sys.stderr
are wrapped: before the program prints, the spinner line is wiped, so log lines come out whole
and the spinner is redrawn under them. It draws only after a complete line (never in the middle
of one).

It is off when standard error is not a terminal (output to a file or a pipe, tests) or when the
environment variable SQUAREPAK_NO_SPINNER is set. A console that cannot show braille gets
| / - \\ instead.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
ASCII_FRAMES = '|/-\\'
INTERVAL = 0.1
_active: Spinner | None = None


def status(text: str) -> None:
    """Say what the run is waiting on; shown by the active spinner, ignored when there is none.

    Args:
        text (str): a short description, e.g. "certify: 412/1000 puzzles".

    Returns:
        None.
    """
    if _active is not None:
        _active.label = text
        _active.detail = ''


def detail(text: str) -> None:
    """Add fast-changing detail after the label (e.g. the GPU step), without replacing the label.

    Args:
        text (str): a short detail, e.g. "GPU step 600/1500".

    Returns:
        None.
    """
    if _active is not None:
        _active.detail = text


def _usable(stream) -> bool:
    """True if the spinner can be shown on this stream.

    Args:
        stream (TextIO): the stream the spinner would draw on.

    Returns:
        bool: whether it is a terminal and the spinner is not switched off.
    """
    if os.environ.get('SQUAREPAK_NO_SPINNER'):
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _frames_for(stream) -> str:
    """The frames to draw: braille if the stream can encode it, else ASCII.

    Args:
        stream (TextIO): the stream the spinner draws on.

    Returns:
        str: the frames.
    """
    try:
        FRAMES.encode(getattr(stream, 'encoding', None) or 'utf-8')
        return FRAMES
    except (UnicodeEncodeError, LookupError):
        return ASCII_FRAMES


class _Wrapped:
    """A stdout or stderr stand-in that wipes the spinner line before the program writes."""

    def __init__(self, spinner: Spinner, stream):
        """Wrap one stream.

        Args:
            spinner (Spinner): the spinner that owns the line.
            stream (TextIO): the real stream.
        """
        self._spinner = spinner
        self._stream = stream

    def write(self, text: str) -> int:
        """Wipe the spinner line, then write.

        Args:
            text (str): the text.

        Returns:
            int: number of characters written.
        """
        with self._spinner.lock:
            self._spinner.wipe()
            n = self._stream.write(text)
            if text:
                self._spinner.at_line_start = text.endswith('\n')
            return n

    def flush(self) -> None:
        """Flush the real stream.

        Returns:
            None.
        """
        with self._spinner.lock:
            self._stream.flush()

    def __getattr__(self, name):
        """Everything else (encoding, isatty, fileno ...) comes from the real stream.

        Args:
            name (str): the attribute.

        Returns:
            Any: the real stream's attribute.
        """
        return getattr(self._stream, name)


class Spinner:
    """The spinner of one run; use as a context manager: ``with Spinner('search-ga'): ...``.

    Attributes:
        label (str): what the run is waiting on (status() changes it).
        detail (str): fast-changing detail shown after the label (detail() changes it).
        enabled (bool): whether it draws at all.
        lock (threading.Lock): serializes drawing and the program's own writes.
        at_line_start (bool): True when the last thing written ended a line.
    """

    def __init__(self, label: str, stream=None, interval: float = INTERVAL, enabled: bool | None = None):
        """Prepare the spinner.

        Args:
            label (str): the first label, usually the command's name.
            stream (TextIO | None): where to draw. Defaults to None (standard error).
            interval (float): seconds between frames. Defaults to INTERVAL (0.1).
            enabled (bool | None): force on or off; None decides by the stream. Defaults to None.
        """
        self.label = label
        self.detail = ''
        self.stream = stream if stream is not None else sys.stderr
        self.interval = interval
        self.enabled = _usable(self.stream) if enabled is None else enabled
        self.frames = _frames_for(self.stream)
        self.lock = threading.Lock()
        self.at_line_start = True
        self._shown = 0
        self._stop = threading.Event()
        self._thread = None
        self._saved = None
        self._t0 = time.monotonic()

    def wipe(self) -> None:
        """Clear the spinner line (call with the lock held).

        Returns:
            None.
        """
        if self._shown:
            self.stream.write('\r' + ' ' * self._shown + '\r')
            self.stream.flush()
            self._shown = 0

    def _line(self, k: int) -> str:
        """The text of one frame, cut to the terminal width.

        Args:
            k (int): frame number.

        Returns:
            str: the line.
        """
        secs = int(time.monotonic() - self._t0)
        clock = f'{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}' if secs >= 3600 else f'{secs // 60}:{secs % 60:02d}'
        extra = f' · {self.detail}' if self.detail else ''
        text = f'{self.frames[k % len(self.frames)]} {self.label}{extra}  {clock}'
        width = max(10, shutil.get_terminal_size((100, 20)).columns - 1)
        return text[:width]

    def _run(self) -> None:
        """Thread body: draw a frame every interval until stopped.

        Returns:
            None.
        """
        k = 0
        while not self._stop.wait(self.interval):
            with self.lock:
                if not self.at_line_start:
                    continue
                line = self._line(k)
                pad = max(0, self._shown - len(line))
                self.stream.write('\r' + line + ' ' * pad)
                self.stream.flush()
                self._shown = len(line) + pad
            k += 1

    def __enter__(self) -> Spinner:
        """Start drawing and wrap stdout and stderr.

        Returns:
            Spinner: self.
        """
        global _active
        _active = self
        if self.enabled:
            self._saved = (sys.stdout, sys.stderr)
            sys.stdout = _Wrapped(self, sys.stdout)
            sys.stderr = _Wrapped(self, sys.stderr)
            self._thread = threading.Thread(target=self._run, name='squarepak-spinner', daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        """Stop drawing, clear the line and restore stdout and stderr.

        Args:
            *exc: exception details (not suppressed).

        Returns:
            bool: False.
        """
        global _active
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            with self.lock:
                self.wipe()
            sys.stdout, sys.stderr = self._saved
        _active = None
        return False
