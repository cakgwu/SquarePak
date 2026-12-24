"""Ctrl+C for runs that use worker processes (V2.28.4; V2.28.5).

On Windows, Ctrl+C goes to every process in the console window, the worker processes included.
Before V2.28.4 the workers died of it, and polish-angles took that for a crash: it restarted
them and carried on. And a main process waiting on a worker cannot be interrupted on Windows
until the wait ends, which could be minutes.

So every worker pool is made by make_pool, whose workers ignore Ctrl+C; the main process waits
in steps of TICK seconds (wait_result), so it sees Ctrl+C within about a second; and cli.main
calls stop_on_ctrl_c, which kills the workers and exits.

V2.28.5 extends the 1-second waits to every remaining wait: jobs taken as they finish
(completed), jobs taken in order (map_polled, in place of pool.map) and other programs, such as
the Kaggle CLI that pub-fetch runs (run_command; Ctrl+C kills that program too). Windows cannot
interrupt a wait with no time limit, so none is left. Puzzles already saved stay saved, since
every improvement is written to the portfolio as soon as it is found.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    TimeoutError as FuturesTimeout,
    wait,
)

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


def completed(futures):
    """Yield the jobs as they finish, like concurrent.futures.as_completed, waiting in steps of TICK seconds.

    Args:
        futures (Iterable[concurrent.futures.Future]): the jobs.

    Yields:
        concurrent.futures.Future: each job once it is done.
    """
    pending = set(futures)
    while pending:
        done, pending = wait(pending, timeout=TICK, return_when=FIRST_COMPLETED)
        yield from done


def map_polled(pool, fn, items):
    """Like pool.map(fn, items): the results in order, waiting in steps of TICK seconds.

    Args:
        pool (concurrent.futures.Executor): the worker pool (one with only a map method is used as is).
        fn (Callable): the job function (importable at module level).
        items (Iterable): one argument per job.

    Yields:
        Any: fn(item) for each item, in order.
    """
    if not hasattr(pool, 'submit'):          # a stand-in pool with only map (tests): nothing to wait on
        yield from pool.map(fn, items)
        return
    futures = [pool.submit(fn, item) for item in items]
    for fut in futures:
        yield wait_result(fut)


def run_command(cmd: list[str], env: dict | None = None, timeout: float | None = None):
    """Run a program and capture its output as UTF-8, waiting in steps of TICK seconds.

    On Ctrl+C (or past the timeout) the program is killed before the exception goes on.

    Args:
        cmd (list[str]): the program and its arguments.
        env (dict | None): its environment, or None for this one. Defaults to None.
        timeout (float | None): seconds before it is stopped, or None for no limit. Defaults to None.

    Returns:
        subprocess.CompletedProcess: return code, standard output and standard error (text).

    Raises:
        FileNotFoundError: if the program cannot be found.
        subprocess.TimeoutExpired: if it runs past the timeout.
        KeyboardInterrupt: on Ctrl+C.
    """
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
                            encoding='utf-8', errors='replace', env=env)
    end = None if timeout is None else time.monotonic() + timeout
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=TICK)
                return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
            except subprocess.TimeoutExpired:
                if end is not None and time.monotonic() > end:
                    raise subprocess.TimeoutExpired(cmd, timeout) from None
    except BaseException:
        proc.kill()
        proc.wait()
        raise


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
