"""Every strategy in strategies/ gets the lookahead check. Copy this pattern."""

from lab.lookahead import assert_no_lookahead
from strategies import sma_crossover


def test_sma_crossover_signal_has_no_lookahead(prices):
    assert_no_lookahead(sma_crossover.signal, prices, min_history=250)


def test_sma_crossover_weights_have_no_lookahead(prices):
    assert_no_lookahead(sma_crossover.weights, prices, min_history=250)


def test_sma_crossover_weights_sum_to_one(prices):
    w = sma_crossover.weights(prices)
    assert ((w.sum(axis=1) - 1.0).abs() < 1e-12).all()


def test_sparse_weights_keep_only_changes(prices):
    w = sma_crossover.weights(prices)
    sparse = sma_crossover.to_sparse(w)
    assert sparse.index[0] == w.index[0]
    assert len(sparse) < len(w)
    assert (sparse.diff().abs().sum(axis=1).iloc[1:] > 0).all()
