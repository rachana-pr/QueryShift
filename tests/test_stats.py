import pytest

from queryshift.evaluation.stats import bootstrap_ci, holm_bonferroni, paired_randomization_test


def test_bootstrap_constant_has_zero_width():
    assert bootstrap_ci([0.5] * 20) == (0.5, 0.5, 0.5)


def test_bootstrap_contains_mean_and_is_seeded():
    vals = [0, 1] * 10
    m, lo, hi = bootstrap_ci(vals, seed=1)
    assert lo <= m <= hi and m == 0.5
    assert bootstrap_ci(vals, seed=1) == bootstrap_ci(vals, seed=1)
    assert 0.2 < lo < 0.5 < hi < 0.8


def test_bootstrap_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_identical_systems():
    r = paired_randomization_test([0.3, 0.7, 0.1], [0.3, 0.7, 0.1])
    assert r["mean_diff"] == 0.0 and r["p_value"] == pytest.approx(1.0)


def test_paired_clear_difference():
    a = [0.9 + 0.001 * i for i in range(20)]
    b = [0.1] * 20
    r = paired_randomization_test(a, b, n_samples=5000, seed=0)
    assert r["mean_diff"] > 0.79
    # with 20 consistent positive differences, only all-plus / all-minus flips are as extreme
    assert r["p_value"] < 0.01


def test_paired_is_symmetric_and_seeded():
    a, b = [0.2, 0.5, 0.9, 0.4], [0.1, 0.6, 0.3, 0.4]
    r1 = paired_randomization_test(a, b, seed=3)
    r2 = paired_randomization_test(b, a, seed=3)
    assert r1["p_value"] == r2["p_value"] and r1["mean_diff"] == -r2["mean_diff"]


def test_paired_length_mismatch():
    with pytest.raises(ValueError):
        paired_randomization_test([1, 2], [1])


def test_holm_hand():
    # sorted p: 0.01 (x3=0.03), 0.02 (x2=0.04), 0.04 (x1=0.04 -> max with prev 0.04)
    assert holm_bonferroni([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm_bonferroni([0.6, 0.9]) == pytest.approx([1.0, 1.0])
