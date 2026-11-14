import csv
from squarepak.cli import main
from squarepak.analysis import write_report
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best


def test_portfolio_report(tmp_path):
    directory=tmp_path/'portfolio'
    save_best(grid(4),directory)
    output=tmp_path/'report.csv'
    score,rows=write_report({4:grid(4)},output,max_n=5)
    assert output.exists()
    assert len(rows)==5
    assert rows[3]['present'] is True
    assert rows[4]['present'] is False
    with output.open(newline='') as f:
        assert len(list(csv.DictReader(f)))==5


def test_v20_cli_help(monkeypatch, capsys):
    import sys
    monkeypatch.setattr(sys,'argv',['squarepak','search-portfolio','--help'])
    try:
        main()
    except SystemExit as e:
        assert e.code==0
    assert '--repair-restarts' in capsys.readouterr().out


def test_v20_report_cli(monkeypatch,tmp_path,capsys):
    import sys
    folder=tmp_path/'portfolio'
    save_best(grid(4),folder)
    out=tmp_path/'report.csv'
    monkeypatch.setattr(sys,'argv',['squarepak','portfolio-report','--portfolio',str(folder),'--max-n','5','--output',str(out)])
    main()
    assert out.exists()
    assert 'Portfolio report:' in capsys.readouterr().out
