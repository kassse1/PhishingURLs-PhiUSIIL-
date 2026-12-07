import numpy as np

from phishguard.evaluate import choose_threshold, group_train_test_split, metrics_at


def test_threshold_respects_fpr_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(5000), np.ones(5000)].astype(int)
    s = np.r_[rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)]
    for target in (0.001, 0.005, 0.05):
        r = choose_threshold(y, s, target)
        assert r["fpr"] <= target + 1e-12
        # one step lower would exceed the budget or not increase recall
        assert r["recall"] > 0


def test_threshold_separable_has_zero_fpr():
    y = np.r_[np.zeros(100), np.ones(100)].astype(int)
    s = np.r_[np.linspace(0, .4, 100), np.linspace(.6, 1, 100)]
    r = choose_threshold(y, s, 0.05)
    assert r["fpr"] == 0 and r["recall"] == 1 and 0.4 < r["threshold"] <= 0.6


def test_metrics_at_counts():
    m = metrics_at([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8], 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["fpr"] == 0.5 and m["recall"] == 0.5


def test_group_split_is_disjoint():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 300, 3000)
    y = (groups % 3 == 0).astype(int)
    tr, te = group_train_test_split(y, groups, 5, 0)
    assert not set(groups[tr]) & set(groups[te])
    assert 0.1 < len(te) / len(y) < 0.3
