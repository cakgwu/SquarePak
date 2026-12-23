"""Ctrl+C for runs that use worker processes (V2.28.4).

On Windows, Ctrl+C goes to every process in the console window, the worker processes included.
Before V2.28.4 the workers died of it, and polish-angles took that for a crash: it restarted
them and carried on. And a main process waiting on a worker cannot be interrupted on Windows
until the wait ends, which could be minutes.

So every worker pool is made by make_pool, whose workers ignore Ctrl+C; the main process waits
in steps of TICK seconds (wait_result), so it sees Ctrl+C within about a second; and cli.main
calls stop_on_ctrl_c, which kills the workers and exits. Puzzles already saved stay saved, since
every improvement is written to the portfolio as soon as it is found.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeout

TICK = 1.0
EXIT_CODE = 130          # the usual exit code for a run stopped by Ctrl+C


def ignore_ctrl_c() -> None:
    """Worker start-up: ignore Ctrl+C, which is the main process's to handle.

    Returns:
        None.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_pool(workers: int) -> ProcessPoolExecutor:
    """A process pool whose workers ignore Ctrl+C.

    Args:
        workers (int): number of worker processes (at least 1).

    Returns:
        ProcessPoolExecutor: the pool.
    """
    return ProcessPoolExecutor(max_workers=max(1, int(workers)), initializer=ignore_ctrl_c)


def wait_result(future, limit: float | None = None):
    """future.result(timeout=limit), waiting in steps of TICK seconds so that Ctrl+C is seen on Windows.

    Args:
        future (concurrent.futures.Future): the job.
        limit (float | None): seconds to wait in all, or None for no limit. Defaults to None.

    Returns:
        Any: the job's result.

    Raises:
        concurrent.futures.TimeoutError: if the job is not done after limit seconds.
        Exception: whatever the job raised (BrokenProcessPool if its worker died).
    """
    end = None if limit is None else time.monotonic() + limit
    while True:
        step = TICK if end is None else min(TICK, end - time.monotonic())
        if step <= 0:
            raise FuturesTimeout()
        try:
            return future.result(timeout=step)
        except FuturesTimeout:
            continue


def stop_on_ctrl_c(exit_fn=os._exit) -> None:
    """Kill this run's worker processes, say what happened and end the run (exit code 130).

    os._exit is used because the pools' own shutdown waits for the workers' current jobs,
    which can take minutes.

    Args:
        exit_fn (Callable[[int], None]): how to end the process. Defaults to os._exit.

    Returns:
        None (exit_fn does not return, except in tests).
    """
    children = multiprocessing.active_children()
    for proc in children:
        try:
            proc.kill()
        except Exception:
            pass
    print(f'\nStopped by Ctrl+C ({len(children)} worker process(es) stopped). Puzzles already saved are kept; '
          f'the report file has every puzzle finished before the stop.', flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    exit_fn(EXIT_CODE)
