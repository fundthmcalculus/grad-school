"""Takagi-Sugeno-Kang (TSK) fuzzy block used as a drop-in replacement for a transformer MLP.

Inference (per token x in R^d):
    firing_k(x)  = exp(-||x - c_k||^2 / (2 sigma_k^2))      Gaussian membership, one rule k
    wbar_k(x)    = firing_k(x) / sum_j firing_j(x)            normalized (fuzzy partition, sums to 1)
    y(x)         = sum_k wbar_k(x) * (A_k x + b_k)            linear consequent per rule

The normalization is computed in log space with a softmax, so the partition is numerically stable.
With K = 1 the block is an affine map, which is the sanity check in test_fuzzy.py.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TSKFuzzyFFN(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_rules: int, init_scale: float = 0.02) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_rules = n_rules
        # Rule centers in input space. Hidden states from a LayerNorm have roughly unit scale per dim.
        self.centers = nn.Parameter(torch.randn(n_rules, d_in))
        # One width per rule, initialised so that a typical squared distance (~2 d) is inside the membership.
        self.log_sigma = nn.Parameter(torch.full((n_rules,), 0.5 * math.log(d_in)))
        # Linear consequents: A_k (d_out x d_in) and b_k (d_out).
        self.A = nn.Parameter(init_scale * torch.randn(n_rules, d_out, d_in))
        self.b = nn.Parameter(torch.zeros(n_rules, d_out))

    def membership_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized rule weights wbar, shape (..., K); they sum to 1 over the last axis."""
        flat = x.reshape(-1, self.d_in)
        # squared distances (N, K)
        d2 = torch.cdist(flat, self.centers).pow(2)
        log_fire = -d2 / (2.0 * torch.exp(2.0 * self.log_sigma))
        wbar = torch.softmax(log_fire, dim=-1)
        return wbar.reshape(*x.shape[:-1], self.n_rules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wbar = self.membership_weights(x)  # (..., K)
        flat = x.reshape(-1, self.d_in)  # (N, d_in)
        # per-rule consequent outputs (N, K, d_out)
        local = torch.einsum("koi,ni->nko", self.A, flat) + self.b.unsqueeze(0)
        wflat = wbar.reshape(-1, self.n_rules)
        y = torch.einsum("nk,nko->no", wflat, local)
        return y.reshape(*x.shape[:-1], self.d_out)
