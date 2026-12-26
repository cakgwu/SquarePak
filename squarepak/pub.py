"""V2.28 public-file workflow: fetch public notebook outputs, measure the gap, recombine, validate.

The same routine as ElfCalculator's, for Squares in Squares:

    python -m squarepak pub-fetch                                # download public notebook outputs into pub\\
    python -m squarepak gap                                      # your score, what pub\\ would add, the leader
    python -m squarepak recombine "pub/**/*.csv" --seconds 60 --apply
    python -m squarepak validate                                 # export, certify --fix, gate

or all four in one go: python -m squarepak pub-update.

* pub-fetch lists the competition's public notebooks with the Kaggle CLI (the --top of each
  ordering in --sort, by default both score directions and the newest runs, merged, plus any
  listed in pub\\follow.txt), skips --exclude owners, and downloads each
  one's latest output into pub\\<owner>__<notebook>\\. pub\\sources.csv records what came from where.
* gap and recombine read every CSV that matches the patterns. Each puzzle is dilated by --gap (1e-9),
  checked exactly for overlaps, and compared with your portfolio: only strictly better, valid
  packings count. recombine keeps the best one per puzzle (dry run unless --apply), polishes each
  improved puzzle with polish-angles for --seconds, and lists the sources to credit in README.md.
* validate runs export --all, certify --fix and gate against --best (or the score saved with
  --set-best), and says which file to upload.
"""
from __future__ import annotations

import csv
import glob
import math
import os
import shlex
import shutil
import stat
import subprocess
import time
from datetime import datetime
from pathlib import Path

from squarepak import certify, gate, numfmt
from squarepak.geometry.core import enclosing_side
from squarepak.importers.csv_import import read_rows
from squarepak.importers.txt_import import _to_packing
from squarepak.interrupt import run_command
from squarepak.models import Packing
from squarepak.optimizers.polish_run import run as run_polish
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.scoring import total_score
from squarepak.spinner import detail as spin_detail
from squarepak.submission import export_csv
from squarepak.validation.checks import validate as validate_packing

COMPETITION = 'squares-in-squares'
BEST_FILE = Path('outputs') / 'best_score.txt'
SORTS = ('scoreAscending', 'scoreDescending', 'dateRun', 'voteCount', 'hotness', 'dateCreated', 'commentCount')


def kaggle_cmd(text: str | None) -> list[str]:
    """Split the --kaggle command into program and arguments.

    Args:
        text (str | None): the Kaggle CLI command, e.g. "kaggle" or "python -m kaggle". None
            gives "kaggle".

    Returns:
        list[str]: the command as a list, ready for subprocess.
    """
    return shlex.split(text or 'kaggle', posix=os.name != 'nt')


def _kaggle(cmd: list[str], *args: str, timeout: float = 600) -> str:
    """Run one Kaggle CLI command and return what it printed.

    Args:
        cmd (list[str]): the Kaggle CLI command (kaggle_cmd).
        *args (str): its arguments.
        timeout (float): seconds before the command is stopped. Defaults to 600.

    Returns:
        str: the command's standard output.

    Raises:
        RuntimeError: if the command cannot be started or fails; the message says why.
    """
    # The Kaggle CLI prints notebook titles, some with emoji. On Windows a Python program writing to a
    # pipe uses the old code page and fails on them, so run it in UTF-8 mode and read UTF-8.
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    spin_detail(f'Kaggle: {" ".join(str(x) for x in args[:3])}')
    try:
        r = run_command([*cmd, *args], env=env, timeout=timeout)   # 1-second waits: Ctrl+C works on Windows
    except FileNotFoundError as e:
        raise RuntimeError(f'cannot run {" ".join(cmd)} ({e}); install the Kaggle CLI (pipx install kaggle) '
                           f'or give --kaggle "python -m kaggle"') from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f'{" ".join(cmd + list(args))} took more than {timeout:.0f} s') from e
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        raise RuntimeError(f'{" ".join(cmd + list(args))} failed: {msg[-1] if msg else "exit " + str(r.returncode)}')
    return r.stdout


def _csv_table(text: str) -> list[dict]:
    """Read the CSV table that a Kaggle CLI command printed with --csv.

    Lines before the header (warnings, such as a newer-version notice) are skipped.

    Args:
        text (str): the printed text.

    Returns:
        list[dict]: one dict per row, keyed by the header.
    """
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith('ref,') or ln.lower().startswith('teamid,')
                  or 'score' in ln.lower().split(',')), None)
    if start is None:
        return []
    return list(csv.DictReader(lines[start:]))


def folder_name(ref: str) -> str:
    """Folder name under pub\\ for a notebook: owner/slug becomes owner__slug.

    Args:
        ref (str): the notebook reference, owner/slug.

    Returns:
        str: the folder name.
    """
    return ref.strip().replace('/', '__')


def ref_of(path: str | Path, root: str | Path = 'pub') -> str:
    """The notebook a downloaded file came from, as owner/slug, else its path under root.

    Args:
        path (str | Path): a file under root.
        root (str | Path): the pub folder. Defaults to 'pub'.

    Returns:
        str: owner/slug for files under pub\\owner__slug\\, otherwise the relative path.
    """
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve())
    except ValueError:
        return str(path)
    top = rel.parts[0] if len(rel.parts) > 1 else ''
    return top.replace('__', '/', 1) if '__' in top else str(rel)


def remove_git_dirs(root: str | Path) -> list[Path]:
    """Delete every .git folder under root, so downloaded notebook outputs are never Git repositories.

    A notebook that ran `git clone` on Kaggle can leave the clone, with its .git folder, in its
    output. Downloaded into pub\\, PyCharm finds that folder and tracks it as a second repository,
    showing a stranger's commits in your Git log (V2.28.7). The files of the clone are kept.

    Args:
        root (str | Path): folder to clean, usually pub.

    Returns:
        list[Path]: the .git folders deleted (folders, and .git files left by submodules).
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found = sorted((p for p in root.rglob('.git')), key=lambda p: len(p.parts), reverse=True)
    removed = []
    for path in found:
        if not path.exists():                      # already gone with an outer one
            continue
        if path.is_dir():
            for sub in path.rglob('*'):            # Git marks its object files read-only, which
                try:                               # stops Windows from deleting them
                    sub.chmod(stat.S_IWRITE | stat.S_IREAD)
                except OSError:
                    pass
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
        if not path.exists():
            removed.append(path)
    return removed


def fetch(args) -> None:
    """Run pub-fetch: download the latest outputs of public notebooks into args.dest.

    Args:
        args (argparse.Namespace): top (notebooks per ordering), sort (comma-separated Kaggle
            orderings; the top notebooks of each are taken together, each notebook once), follow (file of owner/slug lines, always fetched), exclude
            (comma-separated owners to skip), dest (folder), kaggle (CLI command).

    Returns:
        None. Prints each download and writes <dest>/sources.csv.

    Raises:
        SystemExit: if the Kaggle CLI cannot list the notebooks.
    """
    cmd = kaggle_cmd(args.kaggle)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    skip = {o.strip().lower() for o in (args.exclude or '').split(',') if o.strip()}
    refs: list[tuple[str, str]] = []
    if args.top > 0:
        # Kaggle does not say whether its score orderings follow this competition's lower-is-better
        # scores, so the default takes both directions (and the newest runs) and merges them.
        sorts = [x.strip() for x in args.sort.split(',') if x.strip()]
        unknown = [x for x in sorts if x not in SORTS]
        if unknown:
            raise SystemExit(f'pub-fetch: unknown --sort {", ".join(unknown)}; choose from {", ".join(SORTS)}')
        listed = 0
        for order in sorts:
            try:
                table = _csv_table(_kaggle(cmd, 'kernels', 'list', '--competition', COMPETITION, '--sort-by', order,
                                           '--page-size', str(args.top), '--csv'))
            except RuntimeError as e:
                print(f'  list by {order}: FAILED ({e})', flush=True)
                continue
            listed += 1
            print(f'  list by {order}: {len(table)} notebook(s)', flush=True)
            refs += [(r['ref'], r.get('title', '')) for r in table
                     if r.get('ref') and r['ref'] not in [x for x, _ in refs]]
        if not listed:
            raise SystemExit('pub-fetch: the Kaggle CLI could not list the notebooks (see the lines above)')
    follow = Path(args.follow)
    if follow.exists():
        for line in follow.read_text(encoding='utf-8').splitlines():
            ref = line.split('#')[0].strip()
            if ref and ref not in [r for r, _ in refs]:
                refs.append((ref, '(follow.txt)'))
    print(f'pub-fetch: {len(refs)} notebook(s) to download into {dest}; skipping owners: '
          f'{", ".join(sorted(skip)) or "none"}', flush=True)
    rows, done = [], 0
    for ref, title in refs:
        owner = ref.split('/')[0].lower()
        if owner in skip:
            print(f'  {ref}: skipped (--exclude)', flush=True)
            continue
        out = dest / folder_name(ref)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            _kaggle(cmd, 'kernels', 'output', ref, '-p', str(out), '-o')
        except RuntimeError as e:
            print(f'  {ref}: FAILED ({e})', flush=True)
            rows.append([ref, title, datetime.now().isoformat(timespec='seconds'), 'failed', ''])
            continue
        for git_dir in remove_git_dirs(out):
            print(f'  {ref}: removed Git repository folder {git_dir}', flush=True)
        csvs = sorted(p.name for p in out.rglob('*.csv'))
        done += 1
        print(f'  {ref}: {len(csvs)} CSV file(s) in {out} ({time.time() - t0:.0f} s)', flush=True)
        rows.append([ref, title, datetime.now().isoformat(timespec='seconds'), 'ok', ';'.join(csvs)])
    for git_dir in remove_git_dirs(dest):           # also cleans downloads from before V2.28.7
        print(f'  removed Git repository folder {git_dir}', flush=True)
    with (dest / 'sources.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['ref', 'title', 'fetched', 'status', 'csv_files'])
        w.writerows(rows)
    print(f'pub-fetch done: {done} of {len(refs)} downloaded; list in {dest / "sources.csv"}. '
          f'Next: python -m squarepak gap', flush=True)


def files_from(patterns: list[str]) -> list[Path]:
    """The CSV files that match glob patterns or lie in given folders.

    Args:
        patterns (list[str]): glob patterns such as "pub/**/*.csv" (** searches subfolders),
            files or folders (searched recursively).

    Returns:
        list[Path]: the files, sorted, without duplicates.
    """
    out = set()
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            out.update(p.rglob('*.csv'))
        else:
            out.update(Path(f) for f in glob.glob(pat, recursive=True) if f.lower().endswith('.csv'))
    return sorted(out)


def best_from_files(files: list[Path], port: dict[int, Packing], gap: float = 1e-9, root: str = 'pub',
                    exclude: str = '', log=print) -> dict[int, tuple[float, Packing, str]]:
    """The best valid packing per puzzle across the files, where it beats the portfolio.

    Each puzzle is dilated by gap and its side measured; only one that beats both your side and
    the best found so far is checked exactly for overlaps (the slow step).

    Args:
        files (list[Path]): submission-format CSV files.
        port (dict[int, Packing]): your portfolio.
        gap (float): relative dilation applied before the check. Defaults to 1e-9.
        root (str): the pub folder, for naming sources. Defaults to 'pub'.
        exclude (str): comma-separated words; files whose path contains one are skipped.
            Defaults to ''.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        dict[int, tuple[float, Packing, str]]: for each improvable n, (side, packing, source),
            where source is the notebook (owner/slug) or the file's path.
    """
    skip = [w.strip().lower() for w in (exclude or '').split(',') if w.strip()]
    best: dict[int, tuple[float, Packing, str]] = {}
    for f in files:
        if any(w in str(f).lower() for w in skip):
            log(f'  {f}: skipped (--exclude)')
            continue
        try:
            groups = read_rows(f)
        except Exception as e:
            log(f'  {f}: not a submission file ({e})')
            continue
        src = ref_of(f, root)
        better = rejected = 0
        for n, rows in groups.items():
            if rows is None:
                rejected += 1
                continue
            try:
                pk = _to_packing(rows, gap, f'pub:{src}')
            except Exception:
                rejected += 1
                continue
            side = enclosing_side(pk)
            mine = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
            if side >= min(mine, best[n][0] if n in best else math.inf) - 1e-12:
                continue
            v = validate_packing(pk, tolerance=0.0)
            if not v.valid:
                rejected += 1
                continue
            best[n] = (v.side, pk, src)
            better += 1
        log(f'  {f}: {len(groups)} puzzles, {better} better than yours so far, {rejected} rejected')
    return best


def leader_score(cmd: list[str]) -> float | None:
    """The best (lowest) score on the public leaderboard, from the Kaggle CLI.

    Args:
        cmd (list[str]): the Kaggle CLI command.

    Returns:
        float | None: the leader's score, or None if it cannot be read.
    """
    try:
        table = _csv_table(_kaggle(cmd, 'competitions', 'leaderboard', COMPETITION, '--show', '--csv', timeout=120))
    except RuntimeError:
        return None
    scores = []
    for r in table:
        for k, v in r.items():
            if k and k.strip().lower() == 'score':
                try:
                    scores.append(float(v))
                except (TypeError, ValueError):
                    pass
    return min(scores) if scores else None


def gap(args) -> None:
    """Run gap: your score, what the public files would add, the leader, and the biggest gains.

    Args:
        args (argparse.Namespace): patterns (CSV globs), portfolio, gap (dilation), exclude,
            leader (float or None: read from Kaggle when None), kaggle (CLI command),
            no_leaderboard (bool), top (rows to print) and output (per-puzzle CSV).

    Returns:
        None. Prints the summary and writes the per-puzzle CSV.
    """
    port = load_portfolio(args.portfolio)
    mine = total_score(port)
    files = files_from(args.patterns)
    print(f'gap: your portfolio scores {mine:.10f} (local float64 estimate); reading {len(files)} CSV file(s)',
          flush=True)
    best = best_from_files(files, port, args.gap, exclude=args.exclude, log=lambda s: print(s, flush=True))
    rows = []
    for n, (side, _pk, src) in best.items():
        old = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        rows.append(((old - side) / math.sqrt(n), n, old, side, src))
    rows.sort(reverse=True)
    avail = sum(r[0] for r in rows)
    print(f'\nPublic files beat you on {len(rows)} puzzle(s): taking them all gains {avail:.10f} '
          f'-> {mine - avail:.10f}', flush=True)
    for g, n, old, side, src in rows[:args.top]:
        print(f'  n={n:4d}: {numfmt.side(old)} -> {numfmt.side(side)}  (side {numfmt.change(side, old)}, '
              f'score {numfmt.score_gain(side, old, n)})  {src}', flush=True)
    by_src: dict[str, list[float]] = {}
    for g, *_rest, src in rows:
        by_src.setdefault(src, []).append(g)
    if by_src:
        print('By source (puzzles, gain):', flush=True)
        for src, gs in sorted(by_src.items(), key=lambda kv: -sum(kv[1])):
            print(f'  {src}: {len(gs)}, {numfmt.gain(sum(gs))}', flush=True)
    lead = args.leader
    if lead is None and not args.no_leaderboard:
        lead = leader_score(kaggle_cmd(args.kaggle))
    if lead is not None:
        print(f'\nLeader {lead:.10f}: you are {mine - lead:+.10f} behind now, {mine - avail - lead:+.10f} after '
              f'recombine', flush=True)
    else:
        print('\nLeader: not read (give --leader 22.04 or check the Kaggle CLI)', flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'your_side', 'public_side', 'score_gain', 'source'])
        for g, n, old, side, src in sorted(rows, key=lambda r: r[1]):
            w.writerow([n, f'{old:.12f}', f'{side:.12f}', f'{g:.6e}', src])
    print(f'Per-puzzle list: {out}. Next: python -m squarepak recombine "pub/**/*.csv" --seconds 60 --apply',
          flush=True)


def recombine(args, make_parser) -> None:
    """Run recombine: keep the best valid packing per puzzle across the files, then polish them.

    Dry run unless --apply. With --apply, each improved puzzle then gets polish-angles for
    --seconds (0: no polish).

    Args:
        args (argparse.Namespace): patterns, portfolio, gap, exclude, apply, seconds, workers
            and output (report CSV).
        make_parser (Callable[[], argparse.ArgumentParser]): cli.build_parser, used to run other
            commands with their usual options and defaults.

    Returns:
        None. Prints each change, saves with --apply, and writes the report.
    """
    port = load_portfolio(args.portfolio)
    files = files_from(args.patterns)
    before = total_score(port)
    print(f'recombine: {len(files)} CSV file(s); your score {before:.10f}; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    best = best_from_files(files, port, args.gap, exclude=args.exclude, log=lambda s: print(s, flush=True))
    changed, total, by_src = [], 0.0, {}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'source', 'saved'])
        for n in sorted(best):
            side, pk, src = best[n]
            old = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
            g = (old - side) / math.sqrt(n)
            saved = bool(save_best(pk, args.portfolio)) if args.apply else False
            changed.append(n)
            total += g
            by_src[src] = by_src.get(src, 0) + 1
            w.writerow([n, f'{old:.12f}', f'{side:.12f}', f'{g:.6e}', src, saved])
            print(f'  n={n}: {numfmt.side(old)} -> {numfmt.side(side)} (side {numfmt.change(side, old)}, '
                  f'score {numfmt.score_gain(side, old, n)}) from {src}{"; saved" if saved else ""}', flush=True)
    print(f'recombine: {len(changed)} puzzle(s) improved, total gain {total:.10f} -> {before - total:.10f}; '
          f'report {out}', flush=True)
    if not changed:
        return
    print('Sources used (credit them in README.md):', flush=True)
    for src, k in sorted(by_src.items(), key=lambda kv: -kv[1]):
        print(f'  {src}: {k} puzzle(s)', flush=True)
    if not args.apply:
        print('Dry run: nothing saved. Add --apply to save and polish.', flush=True)
        return
    if args.seconds > 0:
        print(f'Polishing the {len(changed)} improved puzzle(s) for {args.seconds:g} s each (polish-angles)', flush=True)
        run_polish(make_parser().parse_args(
            ['polish-angles', '--n', ','.join(map(str, changed)), '--minutes', f'{args.seconds / 60:.6f}',
             '--workers', str(args.workers), '--apply', '--portfolio', args.portfolio,
             '--output', str(out.with_name(out.stem + '_polish.csv'))]))
    after = total_score(load_portfolio(args.portfolio))
    print(f'recombine done: {before:.10f} -> {after:.10f} ({before - after:+.10f}). Next: python -m squarepak validate',
          flush=True)


def read_best() -> float | None:
    """Your best Kaggle score, as saved with validate --set-best.

    Returns:
        float | None: the score, or None if none is saved.
    """
    try:
        return float(BEST_FILE.read_text(encoding='utf-8').split()[0])
    except (OSError, ValueError, IndexError):
        return None


def validate(args, make_parser) -> None:
    """Run validate: export --all, certify --fix and gate, then say which file to upload.

    With --set-best SCORE it only saves your best Kaggle score (used as gate's --best from then on).

    Args:
        args (argparse.Namespace): set_best (float or None), best (float or None), portfolio,
            metric, workers, submission (exported CSV) and certified (certified CSV).
        make_parser (Callable[[], argparse.ArgumentParser]): cli.build_parser, used to run other
            commands with their usual options and defaults.

    Returns:
        None.

    Raises:
        SystemExit: with gate's code: 0 for GREEN, 1 for RED.
    """
    if args.set_best is not None:
        BEST_FILE.parent.mkdir(parents=True, exist_ok=True)
        BEST_FILE.write_text(f'{args.set_best:.10f}\n', encoding='utf-8')
        print(f'validate: best score {args.set_best:.10f} saved in {BEST_FILE}', flush=True)
        return
    best = args.best if args.best is not None else read_best()
    parser = make_parser()
    print(f'validate 1/3: export --all -> {args.submission}', flush=True)
    count = export_csv(load_portfolio(args.portfolio), args.submission, only_improved=False)
    print(f'  {count} rows', flush=True)
    print(f'validate 2/3: certify --fix -> {args.certified}', flush=True)
    certify.run(parser.parse_args(['certify', '--metric', args.metric, '--input', args.submission, '--workers',
                                   str(args.workers), '--fix', '--output', args.certified]))
    print(f'validate 3/3: gate {"--best " + format(best, ".10f") if best is not None else "(no --best saved)"}',
          flush=True)
    gargs = ['gate', '--input', args.certified, '--metric', args.metric, '--workers', str(args.workers)]
    if best is not None:
        gargs += ['--best', repr(best)]
    try:
        gate.run(parser.parse_args(gargs))
        code = 0
    except SystemExit as e:
        code = int(e.code or 0)
    if code == 0:
        print(f'\nGREEN: upload {args.certified}. After Kaggle scores it, if it is your new best, run: '
              f'python -m squarepak validate --set-best <score>', flush=True)
    else:
        print(f'\nRED: do not upload. See {Path("outputs") / "gate-out" / "gate-report.txt"}.', flush=True)
    raise SystemExit(code)


def update(args, make_parser) -> None:
    """Run pub-update: pub-fetch, gap, recombine --apply and validate, in that order.

    Args:
        args (argparse.Namespace): top, seconds, workers, kaggle, exclude, skip_fetch and
            no_leaderboard.
        make_parser (Callable[[], argparse.ArgumentParser]): cli.build_parser, used to run other
            commands with their usual options and defaults.

    Returns:
        None.

    Raises:
        SystemExit: with validate's code: 0 for GREEN, 1 for RED.
    """
    p = make_parser()
    kag = ['--kaggle', args.kaggle] if args.kaggle else []
    if not args.skip_fetch:
        fetch(p.parse_args(['pub-fetch', '--top', str(args.top), '--exclude', args.exclude, *kag]))
    gap(p.parse_args(['gap', 'pub/**/*.csv', *kag] + (['--no-leaderboard'] if args.no_leaderboard else [])))
    recombine(p.parse_args(['recombine', 'pub/**/*.csv', '--seconds', str(args.seconds), '--workers',
                            str(args.workers), '--apply']), make_parser)
    validate(p.parse_args(['validate', '--workers', str(args.workers)]), make_parser)
