"""Sanity checks for TSKFuzzyFFN. Run: uv run --with pytest pytest -q test_fuzzy.py"""

import torch

from fuzzy import TSKFuzzyFFN


def test_partition_sums_to_one():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(16, 16, n_rules=5)
    w = m.membership_weights(torch.randn(3, 7, 16))
    assert w.shape == (3, 7, 5)
    assert torch.allclose(w.sum(-1), torch.ones(3, 7), atol=1e-6)
    assert (w >= 0).all()


def test_single_rule_is_affine():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(8, 4, n_rules=1)
    x = torch.randn(10, 8)
    expected = x @ m.A[0].T + m.b[0]
    assert torch.allclose(m(x), expected, atol=1e-6)


def test_shape_and_gradients():
    torch.manual_seed(0)
    m = TSKFuzzyFFN(12, 12, n_rules=3)
    x = torch.randn(2, 5, 12)
    y = m(x)
    assert y.shape == (2, 5, 12)
    y.square().mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
