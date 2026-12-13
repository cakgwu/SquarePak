"""Atomic persistence: only validated, strictly improved configurations are saved."""
import json
import os
from pathlib import Path

from squarepak.geometry.core import normalize
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


def save_best(p: Packing, directory: str|Path) -> bool:
    """Save a packing to the portfolio only if it is valid and strictly smaller than the stored one.

    The packing is normalized, validated, and written atomically (temp file, then rename) to
    <directory>/n_<NNNN>.json.

    Args:
        p (Packing): the candidate packing.
        directory (str | Path): portfolio folder; created if missing.

    Returns:
        bool: True if it was saved, False if the stored packing is as good or better.

    Raises:
        ValueError: if the packing fails validation.
    """
    p=normalize(p)
    check=validate(p)
    if not check.valid: raise ValueError(f"Invalid packing: {check.issues}")
    d=Path(directory); d.mkdir(parents=True,exist_ok=True)
    path=d/f"n_{p.n:04d}.json"
    if path.exists():
        existing=load(path)
        if validate(existing).side <= check.side+1e-12:
            return False
    payload={"schema_version":1,"n":p.n,"source":p.source,"side":check.side,
             "squares":[{"x":s.x,"y":s.y,"angle":s.angle} for s in p.squares]}
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    os.replace(temp,path)
    return True

def load(path:str|Path)->Packing:
    """Read one portfolio JSON file.

    Args:
        path (str | Path): an n_<NNNN>.json file.

    Returns:
        Packing: the stored packing.

    Raises:
        ValueError: if the number of squares does not match the file's n.
    """
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    p=Packing.from_squares((Square(**s) for s in d['squares']),d.get('source','imported'))
    if p.n!=d['n']: raise ValueError(f"n mismatch in {path}")
    return p

def load_portfolio(directory:str|Path)->dict[int,Packing]:
    """Read every n_*.json file of a portfolio folder.

    Args:
        directory (str | Path): portfolio folder.

    Returns:
        dict[int, Packing]: packings keyed by n (empty if the folder has none).
    """
    return {p.n:p for f in sorted(Path(directory).glob('n_*.json')) for p in [load(f)]}
