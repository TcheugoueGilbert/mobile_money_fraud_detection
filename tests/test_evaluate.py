import numpy as np

from momofraud.evaluate import alert_budget_table, at_threshold, choose_threshold


def _toy():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0, .4, 90), np.linspace(.6, 1, 10)])
    return y, p


def test_threshold_meets_precision_target():
    y, p = _toy()
    t = choose_threshold(y, p, 0.9)
    assert t["val_precision"] >= 0.9


def test_at_threshold_counts():
    y, p = _toy()
    r = at_threshold(y, p, 0.5, amount=np.ones(100))
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (10, 0, 0, 90)
    assert r["amount_protected_share"] == 1.0


def test_alert_budget_monotonic_recall():
    y, p = _toy()
    rows = alert_budget_table(y, p, np.ones(100), [0.05, 0.1])
    assert rows[0]["recall"] <= rows[1]["recall"] == 1.0
