"""
BSPN: Bit-Shifting PowerNorm — neuromorphic-compatible normalization.

Replaces LayerNorm with integer-only ops (L1 norm, power-of-2 rounding as a bit
shift, learnable gamma; no division/sqrt/running stats, bias-free) so it maps to
Loihi 2. Rounding is trained with a straight-through estimator; gamma is folded
into the preceding layer at Lava export. Reference: Sorbet (ICML 2025).
"""

import torch
import torch.nn as nn
import math


class BitShiftPowerNorm(nn.Module):
    """Bit-Shifting PowerNorm for neuromorphic-compatible normalization.

    Args:
        normalized_shape: size of the last dimension to normalize
        eps: small constant to avoid log2(0)
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        # Learnable scale; no bias for neuromorphic compatibility
        self.gamma = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x over its last dim; returns a tensor of the same shape."""
        l1_norm = x.abs().mean(dim=-1, keepdim=True)  # (..., 1)

        log2_norm = torch.log2(l1_norm + self.eps)
        rounded_log2 = _round_ste(log2_norm)
        power_of_2 = torch.pow(2.0, rounded_log2)

        # x / 2^n equals x >> n on integers (bit-shift in hardware)
        x_normalized = x / (power_of_2 + self.eps)

        # Clamp before gamma: when l1_norm → 0, power_of_2 ≈ 1e-6 and x/power_of_2 blows up.
        x_normalized = torch.clamp(x_normalized, -10.0, 10.0)

        return x_normalized * self.gamma

    def extra_repr(self) -> str:
        return f"normalized_shape={self.normalized_shape}"


class _RoundSTE(torch.autograd.Function):
    """Round with straight-through estimator for gradient."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # STE: pass gradient through unchanged


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer with straight-through estimator."""
    return _RoundSTE.apply(x)


def fold_bspn_into_weights(linear: nn.Linear, bspn: BitShiftPowerNorm) -> nn.Linear:
    """Fold BSPN gamma into the preceding bias-free Linear weights for Lava export.

    Only gamma is folded (exact), yielding Linear_new(x) ≈ BSPN(Linear_old(x)); the
    input-dependent bit-shift factor is instead absorbed by the LIF threshold. The
    Linear must have bias=False. Returns a new bias-free nn.Linear.
    """
    assert linear.bias is None, "Linear must have bias=False for BSPN folding"

    gamma = bspn.gamma.data  # (out_features,)
    new_linear = nn.Linear(linear.in_features, linear.out_features, bias=False)
    new_linear.weight.data = linear.weight.data * gamma.unsqueeze(1)
    return new_linear
