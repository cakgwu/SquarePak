"""V2.28.7: pub-fetch deletes .git folders from downloaded notebook outputs."""
import os
import stat
from pathlib import Path

from squarepak.pub import remove_git_dirs


def make_repo(folder: Path) -> Path:
    """Make a fake clone: a .git folder with a read-only object file, plus a data file."""
    obj = folder / '.git' / 'objects' / 'ab'
    obj.mkdir(parents=True)
    f = obj / 'cdef'
    f.write_text('x')
    os.chmod(f, stat.S_IREAD)
    (folder / 'data.csv').write_text('id,x,y,deg\n')
    return folder / '.git'


def test_removes_git_folders_keeps_files(tmp_path):
    a = make_repo(tmp_path / 'owner__nb' / 'clone')
    b = make_repo(tmp_path / 'owner__nb' / 'clone' / 'nested')
    (tmp_path / 'other' / '.git').parent.mkdir()
    (tmp_path / 'other' / '.git').write_text('gitdir: ../x')      # submodule-style .git file
    removed = remove_git_dirs(tmp_path)
    assert not a.exists() and not b.exists() and not (tmp_path / 'other' / '.git').exists()
    assert len(removed) == 3
    assert (tmp_path / 'owner__nb' / 'clone' / 'data.csv').exists()
    assert (tmp_path / 'owner__nb' / 'clone' / 'nested' / 'data.csv').exists()


def test_nothing_to_remove(tmp_path):
    (tmp_path / 'a.csv').write_text('')
    assert remove_git_dirs(tmp_path) == []
    assert remove_git_dirs(tmp_path / 'missing') == []
