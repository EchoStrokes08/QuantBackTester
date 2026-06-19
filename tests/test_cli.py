"""Smoke tests for the command-line interface.

These drive ``main()`` exactly as a shell invocation would, on the offline
synthetic source, and check the command completes and prints something sensible.
"""

from __future__ import annotations

import pytest

from quantbt.cli import main


def test_run_command(capsys):
    code = main(["run", "--strategy", "momentum", "--lookback", "60", "--end", "2021-12-31"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Backtest" in out
    assert "Sharpe" in out


def test_compare_command(capsys):
    code = main(["compare", "--end", "2021-12-31"])
    out = capsys.readouterr().out
    assert code == 0
    assert "league table" in out
    assert "sharpe" in out


def test_walkforward_command(capsys):
    code = main([
        "walkforward", "--strategy", "momentum",
        "--is-periods", "300", "--oos-periods", "120", "--end", "2023-12-31",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "overfit gap" in out.lower()
    assert "out-of-sample" in out.lower()


def test_ma_crossover_with_params(capsys):
    code = main(["run", "--strategy", "ma_crossover", "--fast", "10", "--slow", "50",
                 "--end", "2021-12-31"])
    assert code == 0
    assert "ma_crossover" in capsys.readouterr().out


def test_unknown_strategy_errors():
    with pytest.raises(SystemExit):
        main(["run", "--strategy", "does_not_exist"])
