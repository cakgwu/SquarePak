"""Tests that the version number agrees in the package, pyproject.toml and README.md."""
import re
from pathlib import Path

import squarepak

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_the_same_everywhere():
    """squarepak.__version__, pyproject.toml and the README title must name the same release."""
    py = re.search(r'^version = "([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.M).group(1)
    title = (ROOT / 'README.md').read_text(encoding='utf-8').split('\n', 1)[0]
    assert squarepak.__version__ == py
    assert title in (f'# SquarePak V{py}', f'# SquarePak V{py.removesuffix(".0")}')   # 2.26.0 may be written V2.26
