"""Runs the shared harness end to end on synthetic prices. Skipped when
vectorbt is not installed (pip install -r requirements-lab.txt)."""

import pytest

pytest.importorskip('vectorbt')

from lab.harness import run_backtest  # noqa: E402
from strategies import sma_crossover  # noqa: E402


def test_harness_scores_a_strategy(prices, tmp_path):
    weights_csv = tmp_path / 'sma_weights.csv'
    sma_crossover.to_sparse(sma_crossover.weights(prices)).to_csv(weights_csv)
    result = run_backtest(str(weights_csv), prices, benchmark='SPY',
                          verbose=False)
    assert 'Strategy w/ Costs' in result.metrics.columns
    assert 'Sharpe Ratio' in result.metrics.index
