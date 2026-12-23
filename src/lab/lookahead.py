"""
lookahead.py
------------
Catch lookahead bias in a signal or weights function before it reaches a
backtest.

The idea is simple. A function that only uses the past must give the same
answer for a past date whether or not the future is in the data. So we run the
function twice: once on the full price history, and once on the history cut
off at an earlier date. Every value up to the cutoff has to match. If it does
not, the function looked past the cutoff.

This one check catches the common leaks from Chapter 11 of the book, and more:

- full-sample normalization, such as (x - x.mean()) / x.std()
- full-sample percentile ranks, such as x.rank(pct=True)
- negative shifts, such as x.shift(-1)
- centered rolling windows, such as x.rolling(20, center=True)
- backward fills that pull a later value into an earlier row

It does not catch every kind of bias. Two to keep in mind:

- Execution timing. A signal built from today's close that also trades at
  today's close passes this check, because no future row is used. Whether that
  fill is realistic is a separate question. The harness in lab.harness executes
  weights at the close of the day they are dated, so lag your weights by a day
  if your signal needs the close to be known first.
- Data that was revised after the fact, such as adjusted prices or restated
  economic series. The check only sees the data you hand it.

Use it in a test:

    from lab.lookahead import assert_no_lookahead

    def test_my_strategy_has_no_lookahead(prices):
        assert_no_lookahead(my_strategy.signal, prices)
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lab.metrics import audit_normalization  # re-exported for convenience

__all__ = [
    'LookaheadReport',
    'check_no_lookahead',
    'assert_no_lookahead',
    'audit_normalization',
]


@dataclass
class LookaheadReport:
    """Result of check_no_lookahead.

    passed is True when every cutoff matched. mismatches lists one entry per
    failing cutoff: the cutoff date, the first date whose value changed, how
    many values changed, and which columns changed.
    """

    passed: bool
    cutoffs: list
    mismatches: list = field(default_factory=list)

    def __str__(self):
        if self.passed:
            return f'No lookahead found at {len(self.cutoffs)} cutoff(s).'
        lines = [f'Lookahead found at {len(self.mismatches)} of '
                 f'{len(self.cutoffs)} cutoff(s):']
        for m in self.mismatches:
            lines.append(
                f"  cutoff {m['cutoff'].date()}: first changed value on "
                f"{m['first_changed'].date()}, {m['n_changed']} value(s) "
                f"changed, columns {m['columns']}"
            )
        return '\n'.join(lines)


def _as_frame(obj):
    if isinstance(obj, pd.Series):
        return obj.to_frame(name=obj.name if obj.name is not None else 0)
    if isinstance(obj, pd.DataFrame):
        return obj
    raise TypeError(
        'The function under test must return a pandas Series or DataFrame '
        f'indexed by date, not {type(obj).__name__}.'
    )


def _default_cutoffs(index, n_cutoffs, min_history):
    """Spread cutoffs between min_history rows in and five rows from the end."""
    n = len(index)
    first = min(max(min_history, 1), n - 1)
    last = n - 6
    if last <= first:
        raise ValueError(
            f'Not enough rows ({n}) for min_history={min_history}. '
            'Pass more data or a smaller min_history.'
        )
    positions = np.unique(np.linspace(first, last, n_cutoffs).astype(int))
    return [index[p] for p in positions]


def check_no_lookahead(fn, data, cutoffs=None, n_cutoffs=5, min_history=60,
                       rtol=1e-9, atol=1e-12):
    """
    Run fn on the full data and on data cut off at earlier dates, and report
    any value up to a cutoff that changed when the future was added.

    Parameters
    ----------
    fn : callable
        Takes a DataFrame or Series indexed by date (usually prices) and
        returns a Series or DataFrame indexed by date (a signal or weights).
    data : pandas.DataFrame or pandas.Series
        The input fn normally receives, with a sorted DatetimeIndex.
    cutoffs : list of dates, optional
        Dates to cut the data at. If None, n_cutoffs dates are spread evenly
        through the data, starting min_history rows in.
    n_cutoffs : int, optional
        Number of cutoffs to pick when cutoffs is None (default 5).
    min_history : int, optional
        Rows to leave before the first automatic cutoff, so warmup periods do
        not dominate the test (default 60).
    rtol, atol : float, optional
        Tolerances for comparing floats (defaults allow only rounding noise).

    Returns
    -------
    LookaheadReport
    """
    if not data.index.is_monotonic_increasing:
        raise ValueError('data must be sorted by date, oldest first.')

    full = _as_frame(fn(data))

    if cutoffs is None:
        cutoffs = _default_cutoffs(data.index, n_cutoffs, min_history)
    cutoffs = [pd.Timestamp(c) for c in cutoffs]

    mismatches = []
    for cutoff in cutoffs:
        partial = _as_frame(fn(data.loc[:cutoff]))
        partial = partial.loc[:cutoff]
        reference = full.loc[:cutoff]

        rows = reference.index.intersection(partial.index)
        cols = reference.columns.intersection(partial.columns)
        missing_cols = reference.columns.difference(partial.columns)

        a = reference.loc[rows, cols].astype(float)
        b = partial.loc[rows, cols].astype(float)

        both_nan = a.isna() & b.isna()
        close = pd.DataFrame(
            np.isclose(a.to_numpy(), b.to_numpy(), rtol=rtol, atol=atol),
            index=a.index, columns=a.columns,
        )
        changed = ~(close | both_nan)

        # A row that exists in the full run but vanished from the cut run
        # also means the past depended on the future.
        dropped_rows = reference.index.difference(partial.index)

        if changed.to_numpy().any() or len(dropped_rows) or len(missing_cols):
            changed_rows = changed.index[changed.any(axis=1)]
            all_dates = changed_rows.union(dropped_rows)
            mismatches.append({
                'cutoff': cutoff,
                'first_changed': all_dates.min() if len(all_dates) else cutoff,
                'n_changed': int(changed.to_numpy().sum()) + len(dropped_rows),
                'columns': sorted(
                    [str(c) for c in changed.columns[changed.any(axis=0)]]
                    + [str(c) for c in missing_cols]
                ),
            })

    return LookaheadReport(passed=not mismatches, cutoffs=cutoffs,
                           mismatches=mismatches)


def assert_no_lookahead(fn, data, **kwargs):
    """
    Raise AssertionError if check_no_lookahead finds lookahead. Use this in
    tests. Keyword arguments are passed through to check_no_lookahead.
    """
    report = check_no_lookahead(fn, data, **kwargs)
    if not report.passed:
        raise AssertionError(str(report))
    return report
