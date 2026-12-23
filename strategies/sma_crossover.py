"""
SMA crossover on one asset, with a cash sleeve.

An example of the lab's strategy shape: a signal function and a weights
function that each take prices and use only the past. tests/test_strategies.py
runs the lookahead check on both, so any strategy added here can copy that
test.

Hold the risk asset when the fast moving average is above the slow one, and
the cash asset otherwise. Weights are lagged one day, so a decision made from
today's close trades at tomorrow's close in the harness.
"""

import pandas as pd

RISK = 'SPY'
CASH = 'BIL'


def signal(prices, fast=50, slow=200, risk=RISK):
    """1.0 when the fast SMA is above the slow SMA, 0.0 when below, NaN in warmup."""
    px = prices[risk]
    fast_ma = px.rolling(fast).mean()
    slow_ma = px.rolling(slow).mean()
    out = (fast_ma > slow_ma).astype(float)
    out[slow_ma.isna()] = float('nan')
    return out.rename('signal')


def weights(prices, fast=50, slow=200, risk=RISK, cash=CASH):
    """Daily target weights for the risk and cash assets, lagged one day."""
    s = signal(prices, fast, slow, risk).shift(1)
    w = pd.DataFrame({risk: s, cash: 1.0 - s}, index=prices.index)
    return w.dropna()


def to_sparse(w):
    """Keep only the rows where the weights change, the harness's file format."""
    changed = w.diff().abs().sum(axis=1) > 0
    changed.iloc[0] = True
    return w[changed]
