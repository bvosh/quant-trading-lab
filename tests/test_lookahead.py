"""The lookahead check has to pass honest signals and catch leaky ones."""

import pandas as pd
import pytest

from lab.lookahead import assert_no_lookahead, check_no_lookahead


def returns_20d(prices):
    return prices['SPY'].pct_change(20)


# ---- Signals that only use the past: must pass ----

def expanding_zscore(prices):
    r = returns_20d(prices)
    return (r - r.expanding().mean()) / r.expanding().std()


def rolling_mean_signal(prices):
    return (prices['SPY'] > prices['SPY'].rolling(50).mean()).astype(float)


def lagged_return(prices):
    return prices['SPY'].pct_change().shift(1)


def expanding_rank(prices):
    return returns_20d(prices).expanding().rank(pct=True)


@pytest.mark.parametrize('fn', [expanding_zscore, rolling_mean_signal,
                                lagged_return, expanding_rank])
def test_honest_signals_pass(fn, prices):
    assert_no_lookahead(fn, prices)


# ---- Signals that peek at the future: must be caught ----

def full_sample_zscore(prices):
    r = returns_20d(prices)
    return (r - r.mean()) / r.std()


def full_sample_rank(prices):
    return returns_20d(prices).rank(pct=True)


def tomorrows_return(prices):
    return prices['SPY'].pct_change().shift(-1)


def centered_mean(prices):
    return prices['SPY'].rolling(21, center=True).mean()


def backfilled(prices):
    r = returns_20d(prices)
    return r.where(r.index.dayofweek == 4).bfill()


@pytest.mark.parametrize('fn', [full_sample_zscore, full_sample_rank,
                                tomorrows_return, centered_mean, backfilled])
def test_leaky_signals_are_caught(fn, prices):
    report = check_no_lookahead(fn, prices)
    assert not report.passed
    with pytest.raises(AssertionError, match='Lookahead found'):
        assert_no_lookahead(fn, prices)


def test_report_names_the_first_changed_date(prices):
    cutoff = prices.index[800]
    report = check_no_lookahead(tomorrows_return, prices, cutoffs=[cutoff])
    assert not report.passed
    # shift(-1) only changes the value on the cutoff day itself
    assert report.mismatches[0]['first_changed'] == cutoff
    assert report.mismatches[0]['n_changed'] == 1


def test_dataframe_output_reports_the_leaky_column(prices):
    def mixed(p):
        return pd.DataFrame({
            'honest': lagged_return(p),
            'leaky': tomorrows_return(p),
        })
    report = check_no_lookahead(mixed, prices)
    assert not report.passed
    assert all(m['columns'] == ['leaky'] for m in report.mismatches)


def test_rejects_unsorted_data(prices):
    with pytest.raises(ValueError, match='sorted'):
        check_no_lookahead(lagged_return, prices.iloc[::-1])
