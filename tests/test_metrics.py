import numpy as np
import pandas as pd

from lab.metrics import audit_normalization, calculate_performance_metrics


def test_metrics_on_a_known_series():
    idx = pd.bdate_range('2020-01-01', periods=252)
    r = pd.Series(0.001, index=idx)
    r.iloc[100] = -0.10
    m = calculate_performance_metrics(r)
    assert m['Max Drawdown'] == '-10.00%'
    total = (1.001 ** 251) * 0.90 - 1
    assert m['Total Return'] == f'{total:.2%}'


def test_audit_flags_full_sample_zscore_and_is_quiet(capsys, prices):
    r = prices['SPY'].pct_change(20)
    df = pd.DataFrame({
        'full': (r - r.mean()) / r.std(),
        'expanding': (r - r.expanding().mean()) / r.expanding().std(),
    })
    assert audit_normalization(df, verbose=False) == ['full']
    assert capsys.readouterr().out == ''
