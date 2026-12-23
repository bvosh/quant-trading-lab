# Quant trading lab

My research space, built on the code from *Hands-On Financial Trading with
Python, 2nd Edition*. The book's material stays untouched under `FINAL/`.

## Layout

| Folder | What goes there |
|---|---|
| `src/lab/` | Shared code every strategy uses |
| `strategies/` | One module per strategy, each with `signal(prices)` and `weights(prices)` |
| `tests/` | Tests, including a lookahead test for every strategy |
| `data/` | Saved price snapshots (not committed) |
| `research/`, `notes/` | Ideas, holdout dates, and a log of every parameter set tried |
| `reports/` | Scored results |

## Shared code

- `lab.harness`: the book's offline backtest harness (`vectorbt_harness_no_yf.py`).
  Every strategy writes a sparse weights file and is scored the same way, with
  costs, against prices you pass in. Passing saved prices keeps results
  reproducible, since yfinance revises adjusted history.
- `lab.metrics`: the book's Chapter 7 metrics toolkit.
- `lab.lookahead`: `assert_no_lookahead(fn, prices)` runs a signal on the full
  history and on history cut off at earlier dates. Any past value that changes
  when the future is added means the signal peeked. It catches full-sample
  z-scores and ranks, `shift(-1)`, centered windows and back-fills.

## Adding a strategy

1. Add `strategies/my_strategy.py` with `signal(prices)` and `weights(prices)`.
   Lag weights a day if the signal needs that day's close (the harness trades
   at the close of the date on each weights row).
2. Copy the lookahead tests in `tests/test_strategies.py` for it.
3. Write the weights file with `to_sparse` and score it with
   `lab.harness.run_backtest(weights_csv, prices)`.

## Running tests

```
pip install -r requirements-lab.txt
python -m pytest
```
