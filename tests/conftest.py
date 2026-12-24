"""Shared test setup: tests ignore the project's skip.txt (V2.28.5).

The tests run from the project folder, where skip.txt lists the small settled puzzles they use
(2, 3, 5, 6 ...). SQUAREPAK_NO_SKIP makes every command ignore it; tests of the skip list itself
remove the variable.
"""
import pytest


@pytest.fixture(autouse=True)
def _ignore_project_skip_file(monkeypatch):
    """Set SQUAREPAK_NO_SKIP for each test (and for the programs it starts).

    Args:
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    monkeypatch.setenv('SQUAREPAK_NO_SKIP', '1')
