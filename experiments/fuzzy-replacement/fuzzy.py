"""Takagi-Sugeno-Kang (TSK) fuzzy block used as a drop-in replacement for a transformer MLP.

Inference (per token x in R^d):
    firing_k(x)  = exp(-||x - c_k||^2 / (2 sigma_k^2))      Gaussian membership, one rule k
    wbar_k(x)    = firing_k(x) / sum_j firing_j(x)            normalized (fuzzy partition, sums to 1)
    y(x)         = sum_k wbar_k(x) * (A_k x + b_k)            linear consequent per rule

Consequent parameterizations (all share the Gaussian partition above):
    dense     A_k is a full d_out x d_in matrix.                    K * (d_out*d_in + d_out) params
    lowrank   A_k = U_k V_k^T with U_k in R^{d_out x r}, V_k in R^{r x d_in}.
                                                                    K * (r*(d_out+d_in) + d_out) params
    diag      A_k = diag(a_k), elementwise scaling (needs d_out == d_in).
                                                                    K * (2*d_out) params

Centers and widths cost K*(d_in + 1) in every case. The normalization is a softmax over log-firing values,
so the partition is numerically stable. With K = 1 and the dense consequent the block is an affine map.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TSKFuzzyFFN(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_rules: int,
        consequent: str = "dense",
        rank: int = 8,
        init_scale: float = 0.02,
        membership: str = "gaussian",
    ) -> None:
        super().__init__()
        if consequent not in {"dense", "lowrank", "diag"}:
            raise ValueError(f"unknown consequent {consequent!r}")
        if membership not in {"gaussian", "cauchy", "bell"}:
            raise ValueError(f"unknown membership {membership!r}")
        self.membership = membership
        if consequent == "diag" and d_in != d_out:
            raise ValueError("diagonal consequent needs d_in == d_out")
        self.d_in = d_in
        self.d_out = d_out
        self.n_rules = n_rules
        self.consequent = consequent
        self.rank = rank
        # Rule centers in input space. Hidden states from a LayerNorm have roughly unit scale per dim.
        self.centers = nn.Parameter(torch.randn(n_rules, d_in))
        # One width per rule, initialised so that a typical squared distance (~2 d) is inside the membership.
        self.log_sigma = nn.Parameter(torch.full((n_rules,), 0.5 * math.log(d_in)))
        if membership == "bell":
            # Generalized bell shape exponent per rule, kept positive through abs() + floor in the forward pass.
            self.bell_b = nn.Parameter(torch.ones(n_rules))
        # Consequent bias, one vector per rule.
        self.b = nn.Parameter(torch.zeros(n_rules, d_out))
        if consequent == "dense":
            self.A = nn.Parameter(init_scale * torch.randn(n_rules, d_out, d_in))
        elif consequent == "lowrank":
            # Product of two factors has entry std init_scale when each factor has std (init_scale^0.5) * r^-0.25.
            std = (init_scale ** 0.5) * rank ** -0.25
            self.U = nn.Parameter(std * torch.randn(n_rules, d_out, rank))
            self.V = nn.Parameter(std * torch.randn(n_rules, rank, d_in))
        else:  # diag
            self.a = nn.Parameter(init_scale * torch.randn(n_rules, d_out))

    def membership_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized rule weights wbar, shape (..., K); they sum to 1 over the last axis."""
        flat = x.reshape(-1, self.d_in)
        # squared distances (N, K)
        d2 = torch.cdist(flat, self.centers).pow(2)
        s2 = torch.exp(2.0 * self.log_sigma)
        u = d2 / s2  # scaled squared distance (N, K)
        if self.membership == "gaussian":
            log_fire = -u / 2.0
        elif self.membership == "cauchy":
            log_fire = -torch.log1p(u)
        else:  # generalized bell: 1 / (1 + u^b)
            b = self.bell_b.abs() + 0.1
            log_fire = -torch.log1p(torch.exp(b * torch.log(u.clamp_min(1e-12))))
        # Softmax over log-firing values is f_k / sum_j f_j for any membership f, so the partition holds.
        wbar = torch.softmax(log_fire, dim=-1)
        return wbar.reshape(*x.shape[:-1], self.n_rules)

    def _local(self, flat: torch.Tensor) -> torch.Tensor:
        """Per-rule consequent outputs, shape (N, K, d_out)."""
        if self.consequent == "dense":
            return torch.einsum("koi,ni->nko", self.A, flat) + self.b.unsqueeze(0)
        if self.consequent == "lowrank":
            proj = torch.einsum("kri,ni->nkr", self.V, flat)
            return torch.einsum("kor,nkr->nko", self.U, proj) + self.b.unsqueeze(0)
        return self.a.unsqueeze(0) * flat.unsqueeze(1) + self.b.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wbar = self.membership_weights(x)  # (..., K)
        flat = x.reshape(-1, self.d_in)  # (N, d_in)
        local = self._local(flat)
        wflat = wbar.reshape(-1, self.n_rules)
        y = torch.einsum("nk,nko->no", wflat, local)
        return y.reshape(*x.shape[:-1], self.d_out)
