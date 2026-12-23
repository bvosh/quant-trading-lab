import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def prices():
    """Synthetic daily closes for a risk asset and a cash asset.

    A seeded random walk, so the tests need no network and give the same
    answer every run. The drift changes halfway through, so full-sample
    statistics differ from expanding ones the way they do in real markets.
    """
    rng = np.random.default_rng(7)
    n = 1500
    idx = pd.bdate_range('2015-01-02', periods=n)
    drift = np.where(np.arange(n) < n // 2, 0.0002, 0.0008)
    spy = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.011, n)))
    bil = 100 * np.exp(np.cumsum(np.full(n, 0.00008)))
    return pd.DataFrame({'SPY': spy, 'BIL': bil}, index=idx)
