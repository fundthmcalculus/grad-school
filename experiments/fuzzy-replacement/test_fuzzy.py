"""Sanity checks for TSKFuzzyFFN. Run: uv run --with pytest pytest -q test_fuzzy.py"""

import torch

from fuzzy import TSKFuzzyFFN


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_partition_sums_to_one():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(16, 16, n_rules=5)
    w = m.membership_weights(torch.randn(3, 7, 16))
    assert w.shape == (3, 7, 5)
    assert torch.allclose(w.sum(-1), torch.ones(3, 7), atol=1e-6)
    assert (w >= 0).all()


def test_single_rule_dense_is_affine():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(8, 4, n_rules=1)
    x = torch.randn(10, 8)
    expected = x @ m.A[0].T + m.b[0]
    assert torch.allclose(m(x), expected, atol=1e-6)


def test_single_rule_lowrank_is_affine():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(8, 8, n_rules=1, consequent="lowrank", rank=3)
    x = torch.randn(10, 8)
    expected = x @ (m.U[0] @ m.V[0]).T + m.b[0]
    assert torch.allclose(m(x), expected, atol=1e-5)


def test_single_rule_diag_is_affine():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(8, 8, n_rules=1, consequent="diag")
    x = torch.randn(10, 8)
    expected = x * m.a[0] + m.b[0]
    assert torch.allclose(m(x), expected, atol=1e-6)


def test_parameter_counts_match_formulas():
    d, K, r = 128, 8, 16
    assert n_params(TSKFuzzyFFN(d, d, K)) == K * (d * d + d + d + 1)
    assert n_params(TSKFuzzyFFN(d, d, K, consequent="lowrank", rank=r)) == K * (r * 2 * d + d + d + 1)
    assert n_params(TSKFuzzyFFN(d, d, K, consequent="diag")) == K * (2 * d + d + 1)


def test_partition_holds_for_each_membership():
    for kind in ["gaussian", "cauchy", "bell"]:
        torch.manual_seed(0)
        m = TSKFuzzyFFN(16, 16, n_rules=6, membership=kind)
        w = m.membership_weights(torch.randn(4, 9, 16) * 3)
        assert torch.allclose(w.sum(-1), torch.ones(4, 9), atol=1e-5), kind
        assert torch.isfinite(w).all(), kind


def test_shape_and_gradients_all_forms():
    for kind in ["dense", "lowrank", "diag"]:
        torch.manual_seed(0)
        m = TSKFuzzyFFN(12, 12, n_rules=3, consequent=kind, rank=4)
        x = torch.randn(2, 5, 12)
        y = m(x)
        assert y.shape == (2, 5, 12), kind
        y.square().mean().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (kind, name)
