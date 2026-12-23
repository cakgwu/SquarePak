"""Tests for V2.28.4: Ctrl+C stops runs that use worker processes (it did not on Windows)."""
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path

import pytest

from squarepak import interrupt
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best

try:
    import pty
except ImportError:  # Windows has no pseudo-terminals
    pty = None

ROOT = Path(__file__).resolve().parents[1]


def _sigint_handler():
    """Report the worker's Ctrl+C handling (run inside a worker).

    Returns:
        bool: True if the worker ignores Ctrl+C.
    """
    return signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def test_pool_workers_ignore_ctrl_c():
    """Workers from make_pool ignore Ctrl+C, so it no longer looks like a crash."""
    pool = interrupt.make_pool(2)
    try:
        assert pool.submit(_sigint_handler).result(timeout=60) is True
    finally:
        pool.shutdown(wait=True)


def test_wait_result_returns_and_times_out():
    """wait_result returns a finished job's result and gives up after its limit."""
    pool = interrupt.make_pool(1)
    try:
        assert interrupt.wait_result(pool.submit(abs, -4), 30) == 4
        t0 = time.monotonic()
        with pytest.raises(FuturesTimeout):
            interrupt.wait_result(pool.submit(time.sleep, 30), 1.5)
        assert time.monotonic() - t0 < 5
    finally:
        for proc in list(getattr(pool, '_processes', {}).values()):
            proc.kill()
        pool.shutdown(wait=False, cancel_futures=True)


def test_stop_on_ctrl_c_kills_workers_and_exits_130(capsys):
    """stop_on_ctrl_c kills the worker processes, says so and exits with 130.

    Args:
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    pool = interrupt.make_pool(2)
    pool.submit(time.sleep, 60)
    time.sleep(1)
    codes = []
    interrupt.stop_on_ctrl_c(exit_fn=codes.append)
    assert codes == [130] and 'Stopped by Ctrl+C' in capsys.readouterr().out
    time.sleep(0.5)
    assert all(not p.is_alive() for p in getattr(pool, '_processes', {}).values())
    pool.shutdown(wait=False, cancel_futures=True)


@pytest.mark.skipif(os.name == 'nt', reason='sends SIGINT to a process group, which is POSIX only')
def test_ctrl_c_stops_polish_angles_promptly(tmp_path):
    """Ctrl+C to the whole process group (as Windows sends it) stops polish-angles within seconds.

    Before V2.28.4 the workers died of it, the run restarted them and carried on.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    port = tmp_path / 'port'
    for n in (2, 3, 5, 6, 7, 8):
        save_best(grid(n), str(port))
    env = dict(os.environ, SQUAREPAK_TEST_WORKER_SLEEP='600', PYTHONUNBUFFERED='1')
    proc = subprocess.Popen([sys.executable, '-m', 'squarepak', 'polish-angles', '--n', '2,3,5,6,7,8',
                             '--minutes', '1', '--workers', '2', '--portfolio', str(port),
                             '--output', str(tmp_path / 'polish.csv')],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    time.sleep(5)                                   # the run has started and its workers are busy
    t0 = time.monotonic()
    os.killpg(proc.pid, signal.SIGINT)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 130, out
    assert 'Stopped by Ctrl+C' in out and 'worker process died' not in out, out
    assert time.monotonic() - t0 < 10


@pytest.mark.skipif(pty is None or os.name == 'nt', reason='uses a POSIX pseudo-terminal')
def test_ctrl_c_on_a_terminal_wipes_the_spinner_first(tmp_path):
    """On a terminal, where the spinner is drawn, Ctrl+C leaves "Stopped by Ctrl+C" on a clean line.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    port = tmp_path / 'port'
    for n in (2, 3, 5, 6):
        save_best(grid(n), str(port))
    env = dict(os.environ, SQUAREPAK_TEST_WORKER_SLEEP='600')
    env.pop('SQUAREPAK_NO_SPINNER', None)
    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, '-m', 'squarepak', 'polish-angles', '--n', '2,3,5,6', '--minutes', '1',
                             '--workers', '2', '--portfolio', str(port), '--output', str(tmp_path / 'p.csv')],
                            stdout=slave, stderr=slave, stdin=slave, cwd=ROOT, env=env, start_new_session=True)
    os.close(slave)
    time.sleep(5)
    os.killpg(proc.pid, signal.SIGINT)
    buf = b''
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    proc.wait(timeout=30)
    raw = buf.decode('utf-8', 'replace')
    assert proc.returncode == 130
    assert '\u280b polish-angles' in raw or '\u2819 polish-angles' in raw or 'polish-angles: 0/4' in raw, raw[-400:]
    lines = []
    for line in raw.replace('\r\n', '\n').split('\n'):
        cur = ''
        for part in line.split('\r'):
            cur = part + cur[len(part):]
        if cur.strip():
            lines.append(cur.strip())
    assert lines[-1].startswith('Stopped by Ctrl+C'), lines[-3:]
